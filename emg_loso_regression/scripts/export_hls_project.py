"""
scripts/export_hls_project.py
-----------------------------
Exportador oficial da Etapa 5 para Vitis HLS (`hls/`).

Treina os dois modelos da Fronteira de Pareto (`BioMLP-Temporal` e `Ridge-Temporal`),
aplica BatchNormalization folding, quantiza pesos/referências de forma bit-accurate e
gera em `hls/`:
  - `biomlp_weights.h` + `biomlp_golden.h` (ap_fixed<18, 8>)
  - `ridge_weights.h`  + `ridge_golden.h`  (ap_fixed<16, 8>)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from emg_loso.config import TEST_REPS
from emg_loso.connectors import (
    BioMLPRegressor,
    BioMlpConfig,
    FixedPointSpec,
    RidgeRegressor,
    export_golden_sequence_to_hls_header,
    export_weights_to_hls_header,
    extract_folded_biomlp_layers,
    extract_ridge_layer,
    inspect_quantization_saturation,
    quantize_ap_fixed,
    simulate_biomlp_forward,
    simulate_ridge_forward,
)
from emg_loso.controllers.loso_controller import FeatureStandardizer
from emg_loso.domain.entities import SubjectDataset
from emg_loso.domain.signal.temporal import (
    build_causal_lag_features,
    find_recording_segments,
)
from emg_loso.repositories import NpzSubjectCacheRepository


def _q_half_away(x: np.ndarray, spec: FixedPointSpec) -> np.ndarray:
    """Quantização half-away-from-zero idêntica a `std::round` do C++ HLS."""
    step = spec.step
    u = x.astype(np.float64) / step
    q_int = np.sign(u) * np.floor(np.abs(u) + 0.5)
    return np.clip(q_int * step, spec.min_val, spec.max_val)


def _standardize_like_hls(
    x_raw_seq: np.ndarray,
    scaler: FeatureStandardizer,
    raw_spec: FixedPointSpec,
    w_spec: FixedPointSpec,
) -> np.ndarray:
    """Reproduz bit-a-bit a padronização `hls_acc_t` + `std::round` executada no kernel C++ HLS."""
    assert scaler.mean_ is not None and scaler.scale_ is not None
    acc_spec = FixedPointSpec(32, 16)
    x_q = _q_half_away(x_raw_seq, raw_spec)
    mean_q = _q_half_away(scaler.mean_, raw_spec)
    inv_q = _q_half_away((1.0 / scaler.scale_).astype(np.float32), w_spec)
    diff = _q_half_away(x_q - mean_q, acc_spec)
    prod = _q_half_away(diff * inv_q, acc_spec)
    return _q_half_away(prod, w_spec).astype(np.float32)


def _step_by_step_golden(
    x_norm_seq: np.ndarray,
    lags: tuple[int, ...],
    forward_fn,
    folded_layers,
    w_spec: FixedPointSpec,
) -> np.ndarray:
    """Executa inferência causal frame a frame + OutEMA (>> 2) bit-accurate."""
    n_steps = len(x_norm_seq)
    y_out = np.zeros((n_steps, 5), dtype=np.float32)
    ema = np.zeros(5, dtype=np.float32)

    for t in range(n_steps):
        parts = [x_norm_seq[t]]
        for d in lags:
            parts.append(x_norm_seq[max(0, t - d)])
        x_lag = np.concatenate(parts, axis=0)[None, :]
        y_raw = forward_fn(x_lag, folded_layers, spec=w_spec)[0]
        if t == 0:
            ema = y_raw
        else:
            delta = quantize_ap_fixed(y_raw - ema, w_spec)
            step_ema = quantize_ap_fixed(delta * np.float32(0.25), w_spec)
            ema = quantize_ap_fixed(ema + step_ema, w_spec)
        y_out[t] = ema
    return y_out


def _find_clean_test_segment(ds: SubjectDataset, n_steps: int) -> np.ndarray:
    """Retorna `x_raw_seq` `(n_steps, 384)` limpo no início de uma gravação de `rep2`."""
    for start, end in find_recording_segments(ds.task_ids, ds.rep_ids, ds.freq_codes):
        if int(ds.rep_ids[start]) in TEST_REPS and (end - start) >= n_steps:
            seg = ds.x_flat[start : start + n_steps]
            if np.isfinite(seg).all():
                return seg.copy()
    raise RuntimeError(f"Nenhum segmento limpo de {n_steps} passos encontrado em {ds.subject}.")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Exportador Vitis HLS (Etapa 5)")
    p.add_argument("--cache-dir", type=Path, default=root / "data" / "cache_hw_causal")
    p.add_argument("--hls-dir", type=Path, default=root / "hls")
    p.add_argument("--target-subject", type=str, default="Sub001")
    p.add_argument("--source-subjects", nargs="+", default=["Sub002", "Sub003"])
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--n-steps", type=int, default=20)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo = NpzSubjectCacheRepository(args.cache_dir)
    lags = (5, 10)

    # 1. Carregar sujeitos de origem e sujeito alvo
    x_list, y_list = [], []
    for s in args.source_subjects:
        ds = repo.load_subject(s)
        mask = np.isfinite(ds.x_flat).all(axis=1) & np.isfinite(ds.y_angles).all(axis=1)
        x_aug = build_causal_lag_features(
            ds.x_flat[mask], ds.task_ids[mask], ds.rep_ids[mask], ds.freq_codes[mask], lags=lags
        )
        x_list.append(x_aug)
        y_list.append(ds.y_angles[mask])
    x_tr = np.concatenate(x_list, axis=0)
    y_tr = np.concatenate(y_list, axis=0)

    tds = repo.load_subject(args.target_subject)
    cal_mask = (~np.isin(tds.rep_ids, TEST_REPS)) & np.isfinite(tds.x_flat).all(axis=1) & np.isfinite(tds.y_angles).all(axis=1)
    x_cal = build_causal_lag_features(
        tds.x_flat[cal_mask], tds.task_ids[cal_mask], tds.rep_ids[cal_mask], tds.freq_codes[cal_mask], lags=lags
    )
    y_cal = tds.y_angles[cal_mask]

    # Standardizer ajustado sobre os 384 canais base (1 bloco = shift-register da FPGA)
    x_tr_base = np.concatenate([repo.load_subject(s).x_flat for s in args.source_subjects], axis=0)
    scaler_384 = FeatureStandardizer().fit(x_tr_base)
    assert scaler_384.mean_ is not None and scaler_384.scale_ is not None
    scaler_1152 = FeatureStandardizer()
    scaler_1152.mean_ = np.tile(scaler_384.mean_, 1 + len(lags))
    scaler_1152.scale_ = np.tile(scaler_384.scale_, 1 + len(lags))

    x_tr_s = scaler_1152.transform(x_tr, inplace=True)
    x_cal_s = scaler_1152.transform(x_cal)
    x_raw_seq = _find_clean_test_segment(tds, args.n_steps)

    raw_spec = FixedPointSpec(24, 12)
    bio_spec = FixedPointSpec(18, 8)
    ridge_spec = FixedPointSpec(16, 8)

    # 2. Treinar, adaptar e exportar BioMLP-Temporal (ap_fixed<18, 8>)
    bio = BioMLPRegressor(
        BioMlpConfig(
            n_temporal_blocks=1 + len(lags),
            branch_units=24,
            fusion_units=64,
            epochs=args.epochs,
            batch_size=1024,
        )
    )
    bio.fit_backbone(x_tr_s, y_tr)
    bio.adapt_head(x_cal_s, y_cal)
    folded_bio = extract_folded_biomlp_layers(bio)
    rep_bio = inspect_quantization_saturation(folded_bio, bio_spec)

    export_weights_to_hls_header(
        args.hls_dir / "biomlp_weights.h",
        folded_bio,
        bio_spec,
        standardizer=scaler_384,
        guard_name="BIOMLP_WEIGHTS_H",
        weight_type="hls_bio_t",
        raw_type="hls_raw_t",
        use_shared_types_header=True,
    )
    x_norm_bio = _standardize_like_hls(x_raw_seq, scaler_384, raw_spec, bio_spec)
    y_ref_bio = _step_by_step_golden(x_norm_bio, lags, simulate_biomlp_forward, folded_bio, bio_spec)
    export_golden_sequence_to_hls_header(
        args.hls_dir / "biomlp_golden.h",
        x_raw_seq,
        y_ref_bio,
        raw_type="hls_raw_t",
        out_type="hls_bio_t",
        guard_name="BIOMLP_GOLDEN_H",
    )

    # 3. Treinar, adaptar e exportar Ridge-Temporal (ap_fixed<16, 8>)
    ridge = RidgeRegressor(alpha=10.0)
    ridge.fit_backbone(x_tr_s, y_tr)
    ridge.adapt_head(x_cal_s, y_cal)
    folded_ridge = extract_ridge_layer(ridge)
    rep_ridge = inspect_quantization_saturation(folded_ridge, ridge_spec)

    export_weights_to_hls_header(
        args.hls_dir / "ridge_weights.h",
        folded_ridge,
        ridge_spec,
        standardizer=scaler_384,
        guard_name="RIDGE_WEIGHTS_H",
        weight_type="hls_ridge_t",
        raw_type="hls_raw_t",
        use_shared_types_header=True,
    )
    x_norm_ridge = _standardize_like_hls(x_raw_seq, scaler_384, raw_spec, ridge_spec)
    y_ref_ridge = _step_by_step_golden(x_norm_ridge, lags, simulate_ridge_forward, folded_ridge, ridge_spec)
    export_golden_sequence_to_hls_header(
        args.hls_dir / "ridge_golden.h",
        x_raw_seq,
        y_ref_ridge,
        raw_type="hls_raw_t",
        out_type="hls_ridge_t",
        guard_name="RIDGE_GOLDEN_H",
    )

    print("=== Exportação Vitis HLS Concluída ===")
    print(
        f"BioMLP-Temporal: params={rep_bio.total_weights} (~{rep_bio.total_weights * 18 / 8 / 1024:.1f} KB em 18-bit) "
        f"| sat={rep_bio.n_saturated_weights} | max_w={rep_bio.max_abs_observed:.2f}"
    )
    print(
        f"Ridge-Temporal : params={rep_ridge.total_weights} (~{rep_ridge.total_weights * 16 / 8 / 1024:.1f} KB em 16-bit) "
        f"| sat={rep_ridge.n_saturated_weights} | max_w={rep_ridge.max_abs_observed:.2f}"
    )
    print(f"Arquivos gerados em: {args.hls_dir}")


if __name__ == "__main__":
    main()
