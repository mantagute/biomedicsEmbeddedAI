"""Camada `repositories/`: Acesso a arquivos CSV brutos e persistência de cache (.npz)."""

from emg_loso.repositories.cache_repository import (
    NpzSubjectCacheRepository,
    build_subject_dataset_from_csv,
    ensure_subjects_cached,
)
from emg_loso.repositories.csv_repository import (
    discover_subject_recordings,
    load_angles_dataframe,
    load_emg_array,
    parse_recording_id,
)
from emg_loso.repositories.results_repository import (
    export_results,
    load_fold_checkpoint,
    save_fold_checkpoint,
)

__all__ = [
    "NpzSubjectCacheRepository",
    "build_subject_dataset_from_csv",
    "discover_subject_recordings",
    "ensure_subjects_cached",
    "export_results",
    "load_angles_dataframe",
    "load_emg_array",
    "load_fold_checkpoint",
    "parse_recording_id",
    "save_fold_checkpoint",
]
