"""
connectors/hls_codegen.py
-------------------------
Emissão de headers C++ (`.h`) com pesos folded, constantes de padronização
Z-score e sequências golden em ponto fixo para Vitis/Vivado HLS.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from emg_loso.controllers.loso_controller import FeatureStandardizer
from emg_loso.domain.quantization import FixedPointSpec

if TYPE_CHECKING:
    from emg_loso.connectors.hls_export_connector import FoldedLayerWeights


def _format_nested_values(arr: np.ndarray) -> str:
    """Formata recursivamente tensores N-D com chaves aninhadas para evitar warnings C++."""
    if arr.ndim == 1:
        return "{" + ", ".join(f"{float(v):.8f}f" for v in arr) + "}"
    return "{" + ", ".join(_format_nested_values(sub) for sub in arr) + "}"


def _format_c_array(name: str, arr: np.ndarray, c_type: str) -> str:
    """Formata um tensor NumPy N-D em declaração `static const` C++."""
    dims = "".join(f"[{d}]" for d in arr.shape)
    return f"static const {c_type} {name}{dims} = {_format_nested_values(arr)};\n"


def export_weights_to_hls_header(
    out_path: Path,
    folded_layers: list[FoldedLayerWeights],
    spec: FixedPointSpec,
    standardizer: FeatureStandardizer | None = None,
    guard_name: str = "EMG_MODEL_WEIGHTS_H",
    weight_type: str = "hls_weight_t",
    raw_type: str = "hls_raw_t",
    use_shared_types_header: bool = False,
) -> Path:
    """Gera header C++ `.h` com pesos folded + standardizer para Vitis/Vivado HLS."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        f"#ifndef {guard_name}",
        f"#define {guard_name}",
        "",
    ]

    if use_shared_types_header:
        lines.append('#include "hls_fixed_types.hpp"')
        lines.append("")
        mean_type = raw_type
        inv_type = weight_type
    else:
        lines.extend([
            "#include <ap_fixed.h>",
            "",
            f"typedef ap_fixed<{spec.total_bits}, {spec.int_bits}, AP_RND, AP_SAT> {weight_type};",
            "",
        ])
        mean_type = weight_type
        inv_type = weight_type

    if standardizer is not None and standardizer.mean_ is not None and standardizer.scale_ is not None:
        inv_scale = (1.0 / standardizer.scale_).astype(np.float32)
        lines.append("// FeatureStandardizer: x_norm = (x - MEAN) * INV_SCALE")
        lines.append(_format_c_array("STD_MEAN", standardizer.mean_, mean_type))
        lines.append(_format_c_array("STD_INV_SCALE", inv_scale, inv_type))

    for layer in folded_layers:
        upper = layer.name.upper()
        lines.append(f"// Camada {layer.name} ({layer.kind}, act={layer.activation})")
        lines.append(_format_c_array(f"{upper}_W", layer.weight, weight_type))
        lines.append(_format_c_array(f"{upper}_B", layer.bias, weight_type))

    lines.append(f"#endif // {guard_name}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_golden_sequence_to_hls_header(
    out_path: Path,
    x_raw_seq: np.ndarray,
    y_ref_seq: np.ndarray,
    raw_type: str = "hls_raw_t",
    out_type: str = "hls_bio_t",
    guard_name: str = "EMG_GOLDEN_SEQ_H",
) -> Path:
    """Gera header C++ `.h` com sequência temporal real e saída de referência `ap_fixed`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_steps = len(x_raw_seq)
    lines: list[str] = [
        f"#ifndef {guard_name}",
        f"#define {guard_name}",
        "",
        '#include "hls_fixed_types.hpp"',
        "",
        f"constexpr int GOLDEN_N_STEPS = {n_steps};",
        "",
        _format_c_array("GOLDEN_X_RAW", x_raw_seq.astype(np.float32), raw_type),
        _format_c_array("GOLDEN_Y_REF", y_ref_seq.astype(np.float32), out_type),
        f"#endif // {guard_name}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
