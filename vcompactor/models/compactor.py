"""VCompactor modules.

- VCompactor: the inference module C_theta (double-stream encoder + embedding head), mapping vision tokens X to
  compact tokens Z_m that replace X in the frozen VLM's input.
- ReconstructionAutoencoder: encoder + training-only decoder for reconstruction pretraining.
- AlignmentModel: encoder + temporary KV head + decoder for the LLaVA intermediate-alignment phase.

All modules standardize vision tokens channelwise with fixed feature statistics (feature_mean / feature_std) and run
the double-stream blocks in bf16 under autocast.
"""
import json
import os
from typing import Optional

import torch
import torch.nn as nn

from vcompactor.models.blocks import init_weights
from vcompactor.models.config import VCompactorConfig
from vcompactor.models.decoder import DoubleStreamDecoder
from vcompactor.models.encoder import DoubleStreamEncoder
from vcompactor.models.heads import EmbeddingHead, KVAlignmentHead, KVHeadConfig
from vcompactor.models.rope import stream_ropes


class _StandardizedEncoder(nn.Module):
    def __init__(self, cfg: VCompactorConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = DoubleStreamEncoder(cfg)
        self.register_buffer("feature_mean", torch.zeros(cfg.vision_dim))
        self.register_buffer("feature_std", torch.ones(cfg.vision_dim))

    @torch.no_grad()
    def set_feature_stats(self, mean, std):
        self.feature_mean.copy_(mean)
        self.feature_std.copy_(std)

    def standardize(self, x):
        return (x.float() - self.feature_mean) / self.feature_std

    def unstandardize(self, x):
        return x * self.feature_std + self.feature_mean

    def split_steps(self, vision_tokens):
        """[N, d] or [B, N, d] -> [B, n_steps * grid^2, d] (trailing tokens dropped) and n_steps."""
        x = vision_tokens[None] if vision_tokens.dim() == 2 else vision_tokens
        n_steps = x.shape[1] // self.cfg.tokens_per_frame
        return x[:, : n_steps * self.cfg.tokens_per_frame], n_steps

    def ropes(self, n_steps: int, device):
        return stream_ropes(self.cfg, n_steps, device)

    def encode(self, vision_tokens):
        """Raw vision tokens -> final query representations [B, groups * queries_per_step, width]."""
        x, n_steps = self.split_steps(vision_tokens)
        x = self.standardize(x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            return self.encoder(x, n_steps, self.ropes(n_steps, x.device))


class VCompactor(_StandardizedEncoder):
    """Vision tokens X [B, n_steps * grid^2, d] -> compact tokens Z_m [B, m, d] with
    m = (temporal_groups or n_steps) * tokens_per_step."""

    def __init__(self, cfg: VCompactorConfig):
        super().__init__(cfg)
        init_weights(self.encoder)
        self.embedding_head = EmbeddingHead(cfg)

    def forward(self, vision_tokens, return_queries: bool = False):
        queries = self.encode(vision_tokens)
        tokens = self.embedding_head(queries, self.feature_mean, self.feature_std)
        return (tokens, queries) if return_queries else tokens

    def select_budget(self, tokens, tokens_per_step: Optional[int]):
        """Matryoshka budgets: keep the first `tokens_per_step` tokens of every temporal step (or group)."""
        if not tokens_per_step or tokens_per_step == self.cfg.tokens_per_step:
            return tokens
        if not 0 < tokens_per_step <= self.cfg.tokens_per_step:
            raise ValueError(f"tokens_per_step must be in [1, {self.cfg.tokens_per_step}], got {tokens_per_step}")
        b, m, d = tokens.shape
        groups = m // self.cfg.tokens_per_step
        return tokens.view(b, groups, self.cfg.tokens_per_step, d)[:, :, :tokens_per_step].reshape(b, -1, d)

    @torch.no_grad()
    def load_encoder(self, checkpoint: dict):
        """Encoder weights and feature statistics from a reconstruction or alignment checkpoint (EMA weights)."""
        state = checkpoint["model"]
        self.encoder.load_state_dict({k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")})
        self.set_feature_stats(state["feature_mean"], state["feature_std"])

    def save_pretrained(self, path: str):
        from safetensors.torch import save_file

        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump({"architecture": "VCompactor", **self.cfg.to_dict()}, f, indent=2)
        save_file({k: v.detach().contiguous().cpu() for k, v in self.state_dict().items()},
                  os.path.join(path, "model.safetensors"))

    @classmethod
    def from_pretrained(cls, path: str, device="cpu", revision: Optional[str] = None,
                        subfolder: Optional[str] = None) -> "VCompactor":
        """Load config.json + model.safetensors from a local directory or the Hugging Face Hub: "user/repo" (with an
        optional subfolder) or "user/repo/subfolder"; only that subfolder is downloaded."""
        from safetensors.torch import load_file

        if os.path.isdir(path):
            path = os.path.join(path, subfolder) if subfolder else path
        else:
            from huggingface_hub import snapshot_download

            parts = path.split("/")
            repo_id, subfolder = "/".join(parts[:2]), "/".join(parts[2:]) or subfolder
            prefix = f"{subfolder}/" if subfolder else ""
            path = snapshot_download(repo_id, revision=revision,
                                     allow_patterns=[prefix + "config.json", prefix + "model.safetensors"])
            path = os.path.join(path, subfolder) if subfolder else path
        with open(os.path.join(path, "config.json")) as f:
            cfg = VCompactorConfig.from_dict(json.load(f))
        model = cls(cfg)
        model.load_state_dict(load_file(os.path.join(path, "model.safetensors")))
        return model.to(device).eval()


class ReconstructionAutoencoder(_StandardizedEncoder):
    """Reconstruction pretraining: raw vision tokens -> standardized reconstruction (same shape)."""

    def __init__(self, cfg: VCompactorConfig):
        super().__init__(cfg)
        self.decoder = DoubleStreamDecoder(cfg)
        init_weights(self)

    def forward(self, vision_tokens):
        x, n_steps = self.split_steps(vision_tokens)
        x = self.standardize(x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            ropes = self.ropes(n_steps, x.device)
            out = self.decoder(self.encoder(x, n_steps, ropes), n_steps, ropes).float()
        return out[0] if vision_tokens.dim() == 2 else out


class AlignmentModel(_StandardizedEncoder):
    """LLaVA intermediate alignment: the KV codes are the bottleneck of the reconstruction, so the temporary KV
    interface must retain reconstructible content."""

    def __init__(self, cfg: VCompactorConfig, kv: KVHeadConfig):
        super().__init__(cfg)
        init_weights(self.encoder)
        self.kv_head = KVAlignmentHead(cfg, kv)
        self.decoder = DoubleStreamDecoder(cfg)
        init_weights(self.decoder)

    def kv_codes(self, vision_tokens):
        """Raw vision tokens [B, N, d] -> normalized KV codes [B, m, code_dim] and n_steps."""
        x, n_steps = self.split_steps(vision_tokens)
        x = self.standardize(x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            queries = self.encoder(x, n_steps, self.ropes(n_steps, x.device))
        return self.kv_head.codes(queries), n_steps

    def reconstruct(self, codes, n_steps: int):
        """KV codes [B, m, code_dim] -> standardized reconstruction through the reverse projection."""
        queries = self.kv_head.reverse_queries(codes)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=codes.is_cuda):
            recon = self.decoder(queries, n_steps, self.ropes(n_steps, codes.device))
        return recon.float()

    def forward(self, vision_tokens):
        """Raw vision tokens [N, d] or [B, N, d] -> standardized reconstruction through the KV bottleneck."""
        x = vision_tokens[None] if vision_tokens.dim() == 2 else vision_tokens
        codes, n_steps = self.kv_codes(x)
        recon = self.reconstruct(codes, n_steps)
        return recon[0] if vision_tokens.dim() == 2 else recon

    @torch.no_grad()
    def load_autoencoder(self, checkpoint: dict):
        """Encoder, decoder and feature statistics from a reconstruction checkpoint."""
        state = checkpoint["model"]
        for prefix, module in (("encoder.", self.encoder), ("decoder.", self.decoder)):
            module.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
        self.set_feature_stats(state["feature_mean"], state["feature_std"])


class DistributionMatchingModel(nn.Module):
    """What DDP wraps in output-distribution matching: the compactor plus the reconstruction decoder, which reads the
    encoder query representations directly. Returns compact tokens [B, m, d] and the standardized reconstruction."""

    def __init__(self, compactor: VCompactor, decoder: DoubleStreamDecoder):
        super().__init__()
        self.compactor, self.decoder = compactor, decoder

    def forward(self, vision_tokens):
        tokens, queries = self.compactor(vision_tokens, return_queries=True)
        _, n_steps = self.compactor.split_steps(vision_tokens)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=queries.is_cuda):
            recon = self.decoder(queries, n_steps, self.compactor.ropes(n_steps, queries.device))
        return tokens, recon.float()
