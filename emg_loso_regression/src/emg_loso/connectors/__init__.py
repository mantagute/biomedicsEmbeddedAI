"""Camada `connectors/`: Adaptadores para frameworks de Deep Learning (Keras) e síntese HLS (`hls4ml`)."""

from emg_loso.connectors.biomlp_connector import (
    BioMLPRegressor,
    BioMlpConfig,
    TemporalBioMlpSequence,
    assemble_lagged_batch,
    split_edc_fds_features,
)
from emg_loso.connectors.cnn2d_connector import Cnn2dConfig, TopographicCNN2D
from emg_loso.connectors.hls_export_connector import (
    FixedPointSpec,
    FoldedLayerWeights,
    QuantizationReport,
    export_golden_sequence_to_hls_header,
    export_weights_to_hls_header,
    extract_folded_biomlp_layers,
    extract_folded_cnn2d_layers,
    extract_folded_mlp_layers,
    extract_ridge_layer,
    inspect_quantization_saturation,
    quantize_ap_fixed,
    simulate_biomlp_forward,
    simulate_cnn2d_forward,
    simulate_mlp_forward,
    simulate_ridge_forward,
)
from emg_loso.connectors.mlp_connector import DeepMLPRegressor, MlpConfig
from emg_loso.connectors.ridge_connector import RidgeRegressor

__all__ = [
    "BioMLPRegressor",
    "BioMlpConfig",
    "Cnn2dConfig",
    "DeepMLPRegressor",
    "FixedPointSpec",
    "FoldedLayerWeights",
    "MlpConfig",
    "QuantizationReport",
    "RidgeRegressor",
    "TemporalBioMlpSequence",
    "TopographicCNN2D",
    "assemble_lagged_batch",
    "export_golden_sequence_to_hls_header",
    "export_weights_to_hls_header",
    "extract_folded_biomlp_layers",
    "extract_folded_cnn2d_layers",
    "extract_folded_mlp_layers",
    "extract_ridge_layer",
    "inspect_quantization_saturation",
    "quantize_ap_fixed",
    "simulate_biomlp_forward",
    "simulate_cnn2d_forward",
    "simulate_mlp_forward",
    "simulate_ridge_forward",
    "split_edc_fds_features",
]
