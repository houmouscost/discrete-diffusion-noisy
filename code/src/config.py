"""Configuration dataclasses for all experiment variants."""

from dataclasses import dataclass, field
from typing import Optional
from omegaconf import OmegaConf


@dataclass
class DataConfig:
    dataset: str = "text8"
    data_dir: str = "./data"
    seq_len: int = 256
    vocab_size: int = 256
    tokenizer: str = "char"
    bpe_vocab_size: int = 4096
    train_split: float = 0.9
    num_workers: int = 4


@dataclass
class NoiseConfig:
    enabled: bool = False
    noise_type: str = "character"
    noise_rate: float = 0.0
    char_swap_prob: float = 0.4
    char_insert_prob: float = 0.3
    char_delete_prob: float = 0.3


@dataclass
class ModelConfig:
    n_layers: int = 6
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1536
    dropout: float = 0.1
    max_seq_len: int = 512
    causal: bool = False


@dataclass
class DiffusionConfig:
    n_timesteps: int = 256
    transition_type: str = "uniform"
    beta_schedule: str = "cosine"
    beta_start: float = 0.0001
    beta_end: float = 0.02
    noise_schedule: str = "loglinear"
    mask_token_id: int = 256


@dataclass
class PolarConfig:
    enabled: bool = False
    analysis_steps: int = 20
    reliability_threshold: float = 0.9
    adaptive_schedule: bool = False


@dataclass
class TrainingConfig:
    batch_size: int = 64
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    max_steps: int = 50000
    warmup_steps: int = 1000
    lr_scheduler: str = "cosine"
    grad_clip: float = 1.0
    log_every: int = 100
    eval_every: int = 2000
    save_every: int = 5000
    checkpoint_dir: str = "./checkpoints"


@dataclass
class EvalConfig:
    num_samples: int = 1000
    sample_length: int = 256
    temperature: float = 1.0
    compute_memorization: bool = True
    compute_diversity: bool = True
    compute_perplexity: bool = True


@dataclass
class LogConfig:
    use_wandb: bool = True
    project: str = "discrete-diffusion-noisy"
    entity: Optional[str] = None


@dataclass
class ExperimentConfig:
    seed: int = 42
    device: str = "cuda"
    model_type: str = "autoregressive"
    data: DataConfig = field(default_factory=DataConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    polar: PolarConfig = field(default_factory=PolarConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    logging: LogConfig = field(default_factory=LogConfig)


def load_config(yaml_path: str) -> ExperimentConfig:
    """Load config from YAML, merge with base, return dataclass."""
    base = OmegaConf.load("code/configs/base.yaml")
    override = OmegaConf.load(yaml_path)
    merged = OmegaConf.merge(base, override)
    flat = OmegaConf.to_container(merged, resolve=True)
    return ExperimentConfig(
        seed=flat.get("seed", 42),
        device=flat.get("device", "cuda"),
        model_type=flat.get("model_type", "autoregressive"),
        data=DataConfig(**flat.get("data", {})),
        noise=NoiseConfig(**flat.get("noise", {})),
        model=ModelConfig(**flat.get("model", {})),
        diffusion=DiffusionConfig(**flat.get("diffusion", {})),
        polar=PolarConfig(**flat.get("polar", PolarConfig())),
        training=TrainingConfig(**flat.get("training", {})),
        evaluation=EvalConfig(**flat.get("evaluation", {})),
        logging=LogConfig(**flat.get("logging", {})),
    )
