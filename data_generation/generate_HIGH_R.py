"""CLI generator for High-Resistance (HIGH_R) cable fault waveforms."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from data_generation.config import OfflineGenerationConfig, load_generation_config
from data_generation.generate_dataset import generate_class_dataset, run_single_class_cli
from data_generation.simulation_engine.base_engine import OperatingClass


def generate_HIGH_R_dataset(
    cfg: OfflineGenerationConfig | None = None,
    *,
    samples: int | None = None,
    seed: int | None = None,
    resume: bool = True,
    workers: int | None = None,
    datasets_root: Path | None = None,
) -> dict[str, Any]:
    """Generate and validate offline HIGH_R fault waveforms."""
    active_cfg = cfg or load_generation_config()
    return generate_class_dataset(
        OperatingClass.HIGH_R,
        cfg=active_cfg,
        samples=samples,
        seed=seed,
        resume=resume,
        workers=workers,
        datasets_root=datasets_root,
    )


if __name__ == "__main__":
    raise SystemExit(run_single_class_cli(OperatingClass.HIGH_R))
