import os
from dataclasses import dataclass, field
from pathlib import Path

from transformers import PretrainedConfig

PITCHES = 88
STEPS_PER_MEASURE = 16
MAX_MEASURES = 80
TOKENS_PER_MEASURE = PITCHES * STEPS_PER_MEASURE // 8
TOKENS_PER_SEGMENT = 44
EOS_TOKEN = 256
TIME_SIGNATURE_CLASSES = 5
CHORD_CLASSES = 25


def environment_path(name: str) -> Path:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Set {name} before starting training.")
    return Path(value).expanduser()


@dataclass
class TrainingConfig:
    data_dir: Path = field(default_factory=lambda: environment_path("PIANO_DATA_DIR"))
    output_dir: Path = field(default_factory=lambda: environment_path("PIANO_CHECKPOINT_OUTPUT"))
    tensorboard_log_dir: Path = field(default_factory=lambda: environment_path("PIANO_LOG_DIR"))
    gradient_accumulation_steps: int = 128
    num_epochs: int = 8
    learning_rate: float = 1e-4
    lr_warmup_steps: int = 50
    save_model_epochs: int = 1
    num_workers: int = 8
    max_measures: int = MAX_MEASURES
    max_grad_norm: float = 1.0
    mixed_precision: str = "fp16"
    enable_progress: bool = False
    run_name: str = "music_transformer"

    def __post_init__(self) -> None:
        if min(self.gradient_accumulation_steps, self.num_epochs, self.save_model_epochs) <= 0:
            raise ValueError("Training counts must be positive.")
        if self.learning_rate <= 0 or self.max_grad_norm <= 0:
            raise ValueError("Learning rate and gradient clipping must be positive.")
        if self.lr_warmup_steps < 0 or self.num_workers < 0:
            raise ValueError("Warmup steps and worker count must be nonnegative.")
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError("Unsupported mixed precision setting.")


class ModelConfig(PretrainedConfig):
    model_type = "pianoroll-event"

    def __init__(
        self,
        hidden_size: int = 768,
        encoder_layers: int = 4,
        encoder_heads: int = 8,
        token_layers: int = 4,
        token_heads: int = 12,
        token_vocab_size: int = EOS_TOKEN + 1,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if min(hidden_size, encoder_layers, encoder_heads, token_layers, token_heads) <= 0:
            raise ValueError("Layer counts, head counts and hidden size must be positive.")
        if hidden_size % encoder_heads or hidden_size % token_heads:
            raise ValueError("Hidden size must be divisible by both head counts.")
        if token_vocab_size <= EOS_TOKEN:
            raise ValueError("The vocabulary must include the end-of-sequence token.")
        self.hidden_size = hidden_size
        self.encoder_layers = encoder_layers
        self.encoder_heads = encoder_heads
        self.token_layers = token_layers
        self.token_heads = token_heads
        self.token_vocab_size = token_vocab_size
