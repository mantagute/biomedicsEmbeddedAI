"""Camada `domain/`: Entidades imutáveis, taxonomias, exceções, contratos e física pura do sinal."""

from emg_loso.domain.entities import (
    FoldPartition,
    RecordingInfo,
    SignalProcessingConfig,
    SubjectDataset,
)
from emg_loso.domain.enums import (
    ALLOWED_REPS_BY_ROLE,
    FeatureSet,
    FingerDoF,
    FrequencyCode,
    MotorTask,
    SplitRole,
)
from emg_loso.domain.exceptions import (
    ContractViolationError,
    DataLeakageViolationError,
    DomainError,
    InvalidSignalShapeError,
)
from emg_loso.domain.ports import (
    AdaptableRegressorPort,
    FeatureExtractorPort,
    SubjectCacheRepositoryPort,
)
from emg_loso.domain.quantization import (
    FixedPointSpec,
    QuantizationReport,
    quantize_ap_fixed,
    quantize_half_away,
)

__all__ = [
    "ALLOWED_REPS_BY_ROLE",
    "AdaptableRegressorPort",
    "ContractViolationError",
    "DataLeakageViolationError",
    "DomainError",
    "FeatureExtractorPort",
    "FeatureSet",
    "FingerDoF",
    "FixedPointSpec",
    "FoldPartition",
    "FrequencyCode",
    "InvalidSignalShapeError",
    "MotorTask",
    "QuantizationReport",
    "RecordingInfo",
    "SignalProcessingConfig",
    "SplitRole",
    "SubjectCacheRepositoryPort",
    "SubjectDataset",
    "quantize_ap_fixed",
    "quantize_half_away",
]
