"""Resolve a materialized partition from the companion's Hydra configuration."""

from gridwaveforms.windows_helper import generate_paths as generate_window_paths

from dl_fault_analysis.config import MainConfig


def generate_paths(
    config: MainConfig,
    data_file_ext: str = "raw",
    labels_file_ext: str = "parquet",
) -> tuple[str, str]:
    """Resolve waveform and label paths without creating an output directory."""
    return generate_window_paths(
        config, data_file_ext, labels_file_ext, create_directory=False
    )
