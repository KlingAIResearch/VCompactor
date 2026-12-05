"""Configuration of the VCompactor compression encoder (Sec. 3.2 and Table S1 of the paper)."""
from dataclasses import asdict, dataclass, fields


@dataclass
class VCompactorConfig:
    # Input: projected vision tokens of the frozen VLM, laid out as `grid x grid` tokens per temporal step.
    vision_dim: int = 3584  # VLM hidden dimension d (3584 for the LLaVA-7B backbones)
    grid: int = 14  # spatial side of one temporal step (14 for LLaVA-OneVision, 13 for LLaVA-Video)

    # Double-stream Transformer encoder / training-only decoder.
    width: int = 2048
    head_dim: int = 128
    encoder_depth: int = 8
    decoder_depth: int = 8

    # Output budget: `tokens_per_step` compact tokens per temporal step, each formed from `subtokens_per_token`
    # query sub-tokens. With temporal_groups = G > 0, the steps are split evenly into G groups that each receive
    # `tokens_per_step` tokens (budgets below one token per step).
    tokens_per_step: int = 2
    subtokens_per_token: int = 4
    temporal_groups: int = 0

    # 3D RoPE over (time, height, width); rope_time + 2 * rope_space must equal head_dim.
    rope_time: int = 64
    rope_space: int = 32
    theta_time: float = 2048.0
    theta_space: float = 1024.0
    # Grid index -> RoPE row / column coordinate. (trained grid - 1) / (input grid - 1) maps a finer input grid
    # (e.g. native 27 x 27 image crops) into the trained coordinate range.
    space_scale: float = 1.0

    gradient_checkpointing: bool = False

    def __post_init__(self):
        if self.rope_time + 2 * self.rope_space != self.head_dim:
            raise ValueError("rope_time + 2 * rope_space must equal head_dim")
        if self.width % self.head_dim:
            raise ValueError("width must be a multiple of head_dim")

    @property
    def tokens_per_frame(self) -> int:
        """Vision tokens per temporal step."""
        return self.grid * self.grid

    @property
    def queries_per_step(self) -> int:
        """Query sub-tokens per temporal step (or per temporal group)."""
        return self.tokens_per_step * self.subtokens_per_token

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "VCompactorConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in known})
