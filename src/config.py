"""Single source of truth for every hyperparameter (WP01).

Values follow Song & Choi (2023) where the paper fixes them; the split
fractions, seed list and paths are project choices. Paths are relative to the
repository root. Standard library only: importing this module must not pull in
TensorFlow, numpy or pandas.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Immutable experiment configuration."""

    # Inputs: "Medium" is computed row-wise as (High + Low) / 2 (WP03).
    features: tuple = ("Open", "High", "Low", "Medium", "Vol.", "Change %")
    # "Price" is the daily close (verified in docs/dataset_report.md).
    target: str = "Price"

    window_candidates: tuple = (5, 21, 42)

    # First 80% of rows is the train+validation region; the last 10% of that
    # region is validation, leaving the final 20% of rows as test.
    train_frac: float = 0.8
    val_frac_of_train: float = 0.1

    batch_size: int = 32
    max_epochs: int = 50
    patience: int = 10
    learning_rate: float = 0.0005
    loss: str = "huber"

    conv_filters: int = 32
    conv_kernel: int = 3
    lstm_units: int = 128
    dropout: float = 0.2

    seeds: tuple = (0, 1, 2)

    raw_csv: Path = Path("data/raw/EGX_30_Historical_Data.csv")
    results_dir: Path = Path("results")

    # WP-D bonus variant. "level" is the original next-day-close target with a
    # ReLU output; "delta" predicts Price[t + 1] - Price[t] with a linear output.
    # The default leaves every original field and code path unchanged.
    variant: str = "level"
    # Variant runs default to their own directory so original rows are untouched.
    bonus_results_dir: Path = Path("results/bonus")


def default_config() -> Config:
    """Return the default configuration."""
    return Config()
