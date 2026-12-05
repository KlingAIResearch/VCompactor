"""CPU tests of the compactor modules, losses, schedules and the POPE parser (no VLM needed)."""
import math
import os
import sys

import pytest
import torch

from vcompactor.losses.alignment import block_readout
from vcompactor.losses.reconstruction import reconstruction_loss
from vcompactor.models.compactor import AlignmentModel, ReconstructionAutoencoder, VCompactor
from vcompactor.models.config import VCompactorConfig
from vcompactor.models.heads import KVHeadConfig
from vcompactor.models.rope import group_centres, stream_ropes
from vcompactor.train.alignment import expand_query_bank
from vcompactor.train.common import parse_args, warmup_cosine, warmup_stable_decay
from vcompactor.train.distribution_matching import build_parser as distribution_matching_parser

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vcompactor", "eval", "tasks", "pope_llava"))
from utils import parse_pope_answer  # noqa: E402


def small_config(**overrides):
    values = dict(vision_dim=32, grid=4, width=128, head_dim=64, encoder_depth=2, decoder_depth=2,
                  tokens_per_step=3, subtokens_per_token=2, rope_time=32, rope_space=16)
    values.update(overrides)
    return VCompactorConfig(**values)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def test_compact_tokens_shape_and_zero_init():
    cfg = small_config()
    model = VCompactor(cfg).eval()
    model.set_feature_stats(torch.randn(cfg.vision_dim), torch.rand(cfg.vision_dim) + 0.5)
    x = torch.randn(2, 5 * cfg.tokens_per_frame, cfg.vision_dim)
    tokens, queries = model(x, return_queries=True)
    assert tokens.shape == (2, 5 * cfg.tokens_per_step, cfg.vision_dim)
    assert queries.shape == (2, 5 * cfg.queries_per_step, cfg.width)
    # the zero-initialized projection starts every compact token at the mean vision token
    assert torch.allclose(tokens, model.feature_mean.expand_as(tokens))


def test_unbatched_input_and_trailing_tokens():
    cfg = small_config()
    model = VCompactor(cfg).eval()
    x = torch.randn(3 * cfg.tokens_per_frame + 1, cfg.vision_dim)  # a trailing token is ignored
    assert model(x).shape == (1, 3 * cfg.tokens_per_step, cfg.vision_dim)


def test_temporal_groups():
    cfg = small_config(temporal_groups=2)
    model = VCompactor(cfg).eval()
    x = torch.randn(1, 5 * cfg.tokens_per_frame, cfg.vision_dim)
    assert model(x).shape == (1, 2 * cfg.tokens_per_step, cfg.vision_dim)
    assert group_centres(cfg, 5, "cpu").tolist() == [1.0, 3.5]  # steps {0, 1, 2} and {3, 4}


def test_select_budget_keeps_leading_tokens_per_step():
    cfg = small_config()
    model = VCompactor(cfg)
    tokens = torch.arange(2 * 4 * cfg.tokens_per_step, dtype=torch.float32).view(2, 4 * cfg.tokens_per_step, 1)
    kept = model.select_budget(tokens, 1)
    assert kept[0, :, 0].tolist() == [0.0, 3.0, 6.0, 9.0]
    assert model.select_budget(tokens, None) is tokens
    with pytest.raises(ValueError):
        model.select_budget(tokens, cfg.tokens_per_step + 1)


def test_save_and_load_roundtrip(tmp_path):
    cfg = small_config()
    model = VCompactor(cfg).eval()
    with torch.no_grad():
        model.embedding_head.proj.weight.normal_()
    model.save_pretrained(str(tmp_path))
    loaded = VCompactor.from_pretrained(str(tmp_path))
    x = torch.randn(1, 2 * cfg.tokens_per_frame, cfg.vision_dim)
    assert loaded.cfg == cfg
    assert torch.equal(model(x), loaded(x))


def test_load_from_hub_repo_id(tmp_path, monkeypatch):
    import huggingface_hub

    cfg = small_config()
    VCompactor(cfg).save_pretrained(str(tmp_path))
    VCompactor(cfg).save_pretrained(str(tmp_path / "variant"))
    calls = []

    def fake_download(repo_id, revision=None, allow_patterns=None):
        calls.append((repo_id, revision, tuple(allow_patterns)))
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    assert VCompactor.from_pretrained("someone/vcompactor-test", revision="v1").cfg == cfg
    assert VCompactor.from_pretrained("someone/VCompactor/variant").cfg == cfg
    assert VCompactor.from_pretrained("someone/VCompactor", subfolder="variant").cfg == cfg
    assert VCompactor.from_pretrained(str(tmp_path), subfolder="variant").cfg == cfg
    assert calls == [("someone/vcompactor-test", "v1", ("config.json", "model.safetensors")),
                     ("someone/VCompactor", None, ("variant/config.json", "variant/model.safetensors")),
                     ("someone/VCompactor", None, ("variant/config.json", "variant/model.safetensors"))]


def test_space_scale_maps_a_finer_grid_into_the_trained_range():
    cfg = small_config()
    vision, _ = stream_ropes(cfg, 1, "cpu")
    fine = small_config(grid=7, space_scale=(cfg.grid - 1) / (7 - 1))
    fine_vision, _ = stream_ropes(fine, 1, "cpu")
    # corner tokens of the finer grid get the trained corner coordinates
    for trained, scaled in ((0, 0), (cfg.tokens_per_frame - 1, fine.tokens_per_frame - 1)):
        assert torch.allclose(vision[0][trained], fine_vision[0][scaled], atol=1e-6)


def test_reconstruction_autoencoder_shape():
    cfg = small_config()
    model = ReconstructionAutoencoder(cfg)
    x = torch.randn(2, 3 * cfg.tokens_per_frame, cfg.vision_dim)
    assert model(x).shape == x.shape


def test_alignment_model_kv_shapes_and_positions():
    cfg = small_config()
    kv = KVHeadConfig(target_layers=[1, 2], num_layers=4, num_kv_heads=2, kv_head_dim=8, step_span=20)
    model = AlignmentModel(cfg, kv)
    x = torch.randn(2, 3 * cfg.tokens_per_frame, cfg.vision_dim)
    codes, n_steps = model.kv_codes(x)
    assert codes.shape == (2, 3 * cfg.tokens_per_step, kv.code_dim) and n_steps == 3
    keys, values, beta = model.kv_head.kv(codes[0])
    assert keys.shape == values.shape == (2, 2, 3 * cfg.tokens_per_step, 8)
    assert beta.shape == (2, 2, 3 * cfg.tokens_per_step)
    assert model.kv_head.token_positions(3, 5).tolist() == [15] * 3 + [35] * 3 + [55] * 3
    assert model(x).shape == x.shape


def test_query_bank_expansion():
    old_cfg, cfg = small_config(tokens_per_step=2), small_config(tokens_per_step=5)
    bank = torch.randn(old_cfg.queries_per_step, old_cfg.width)
    expanded = expand_query_bank({"encoder.query_bank": bank}, old_cfg, cfg)["encoder.query_bank"]
    assert expanded.shape == (cfg.queries_per_step, cfg.width)
    blocks = expanded.view(5, cfg.subtokens_per_token, -1)
    reference = bank.view(2, cfg.subtokens_per_token, -1)
    for i in range(5):
        assert (blocks[i] - reference[i % 2]).abs().max() < 0.1 * bank.std()


def test_reconstruction_loss():
    x = torch.randn(10, 16)
    loss, mse, cos = reconstruction_loss(x, x)
    assert float(loss) < 1e-5 and float(mse) == 0.0 and float(cos) < 1e-5


def test_block_readout_matches_attention():
    q, k, v = torch.randn(4, 3, 8), torch.randn(2, 5, 8), torch.randn(2, 5, 8)
    out, log_mass = block_readout(q, k, v, scaling=8 ** -0.5)
    logits = q @ k.repeat_interleave(2, 0).transpose(-1, -2) * 8 ** -0.5
    assert torch.allclose(out, logits.softmax(-1) @ v.repeat_interleave(2, 0), atol=1e-5)
    assert torch.allclose(log_mass, torch.logsumexp(logits, -1), atol=1e-5)


def test_schedules():
    assert warmup_stable_decay(0, 10, 50, 10, 0.1) == pytest.approx(0.1)
    assert warmup_stable_decay(30, 10, 50, 10, 0.1) == 1.0
    assert warmup_stable_decay(60, 10, 50, 10, 0.1) == pytest.approx(0.1)
    assert warmup_cosine(50, 10, 100) == pytest.approx(0.5)
    assert math.isclose(warmup_cosine(100, 10, 100), 0.0, abs_tol=1e-12)


def test_yaml_defaults_and_overrides(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("steps: 7\nmatryoshka_budgets: \"1,2\"\n")
    args = parse_args(distribution_matching_parser(), ["--config", str(config), "--lr", "0.5"])
    assert args.steps == 7 and args.matryoshka_budgets == "1,2" and args.lr == 0.5
    config.write_text("unknown_key: 1\n")
    with pytest.raises(ValueError):
        parse_args(distribution_matching_parser(), ["--config", str(config)])


def test_qwen_placeholder_rewrite():
    from vcompactor.vlm.qwen import rewrite_video_runs

    v = 9  # video placeholder id; two temporal patches of 4 placeholders, each behind a timestamp / delimiter
    ids = torch.tensor([1, 7, v, v, v, v, 8, 7, v, v, v, v, 8, 2])
    types = torch.tensor([0, 0, 2, 2, 2, 2, 0, 0, 2, 2, 2, 2, 0, 0])
    new_ids, new_types = rewrite_video_runs(ids, types, v, 4, 2)
    assert new_ids.tolist() == [1, 7, v, v, 8, 7, v, v, 8, 2]
    assert new_types.tolist() == [0, 0, 2, 2, 0, 0, 2, 2, 0, 0]
    with pytest.raises(ValueError):
        rewrite_video_runs(torch.tensor([v, v, v]), torch.tensor([2, 2, 2]), v, 4, 2)


@pytest.mark.parametrize("answer, parsed", [("Yes", "yes"), ("Yes.", "yes"), ("No", "no"), ("no.", "no"),
                                            ("There is not a dog.", "no"), ("Yes, there is.", "yes")])
def test_pope_parsing(answer, parsed):
    assert parse_pope_answer(answer) == parsed
