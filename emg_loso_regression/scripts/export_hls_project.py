"""
scripts/export_hls_project.py
-----------------------------
CLI fina do Exportador oficial da Etapa 5 para Vitis HLS (`hls/`).

Treina os dois modelos da Fronteira de Pareto (`BioMLP-Temporal` e `Ridge-Temporal`),
delega a simulação golden bit-accurate para `hls_export_controller` e gera em `hls/`:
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
    RidgeRegressor,
    export_golden_sequence_to_hls_header,
    export_weights_to_hls_header,
    extract_folded_biomlp_layers,
    extract_ridge_layer,
    inspect_quantization_saturation,
    simulate_biomlp_forward,
    simulate_ridge_forward,
)
from emg_loso.controllers import (
    FeatureStandardizer,
    find_clean_test_segment,
    standardize_like_hls,
    step_by_step_golden,
)
from emg_loso.domain.quantization import FixedPointSpec
from emg_loso.domain.signal.temporal import build_causal_lag_features
from emg_loso.repositories import NpzSubjectCacheRepository


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Exportador Vitis HLS (Etapa 5)")
    p.add_argument("--cache-dir", type=Path, default=root / "data" / "cache_hw_causal")
    p.add_argument("--hls-dir", type=Path, default=root / "hls")
    p.add_argument("--target-subject", type=str, default="Sub001")
    p.add_argument("--source-subjects", nargs="+", default=["Sub002", "Sub003"])
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--n-steps", type=int, default=20)
    p.add_argument(
        "--prefix",
        type=str,
        default="",
        help="Prefixo opcional dos headers gerados (ex.: 'mld_' para Linha B).",
    )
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

    n_feat_per_muscle = tds.x_flat.shape[1] // 2  # 192 (Linha A) ou 48 (Linha B)
    pfx = args.prefix
    pfx_up = pfx.upper()

    # Standardizer ajustado sobre os canais base (1 bloco = shift-register da FPGA)
    x_tr_base = np.concatenate([repo.load_subject(s).x_flat for s in args.source_subjects], axis=0)
    scaler_base = FeatureStandardizer().fit(x_tr_base)
    assert scaler_base.mean_ is not None and scaler_base.scale_ is not None
    scaler_lagged = FeatureStandardizer()
    scaler_lagged.mean_ = np.tile(scaler_base.mean_, 1 + len(lags))
    scaler_lagged.scale_ = np.tile(scaler_base.scale_, 1 + len(lags))

    x_tr_s = scaler_lagged.transform(x_tr, inplace=True)
    x_cal_s = scaler_lagged.transform(x_cal)
    x_raw_seq = find_clean_test_segment(tds, args.n_steps)

    raw_spec = FixedPointSpec(24, 12)
    bio_spec = FixedPointSpec(18, 8)
    ridge_spec = FixedPointSpec(16, 8)

    # 2. Treinar, adaptar e exportar BioMLP-Temporal (ap_fixed<18, 8>)
    bio = BioMLPRegressor(
        BioMlpConfig(
            n_temporal_blocks=1 + len(lags),
            n_features_per_muscle=n_feat_per_muscle,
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
        args.hls_dir / f"{pfx}biomlp_weights.h",
        folded_bio,
        bio_spec,
        standardizer=scaler_base,
        guard_name=f"{pfx_up}BIOMLP_WEIGHTS_H",
        weight_type="hls_bio_t",
        raw_type="hls_raw_t",
        use_shared_types_header=True,
    )
    x_norm_bio = standardize_like_hls(x_raw_seq, scaler_base, raw_spec, bio_spec)
    y_ref_bio = step_by_step_golden(
        x_norm_bio,
        lags,
        lambda x, layers, spec=None: simulate_biomlp_forward(
            x, layers, spec=spec, n_features_per_muscle=n_feat_per_muscle
        ),
        folded_bio,
        bio_spec,
    )
    export_golden_sequence_to_hls_header(
        args.hls_dir / f"{pfx}biomlp_golden.h",
        x_raw_seq,
        y_ref_bio,
        raw_type="hls_raw_t",
        out_type="hls_bio_t",
        guard_name=f"{pfx_up}BIOMLP_GOLDEN_H",
    )

    # 3. Treinar, adaptar e exportar Ridge-Temporal (ap_fixed<16, 8>)
    ridge = RidgeRegressor(alpha=10.0)
    ridge.fit_backbone(x_tr_s, y_tr)
    ridge.adapt_head(x_cal_s, y_cal)
    folded_ridge = extract_ridge_layer(ridge)
    rep_ridge = inspect_quantization_saturation(folded_ridge, ridge_spec)

    export_weights_to_hls_header(
        args.hls_dir / f"{pfx}ridge_weights.h",
        folded_ridge,
        ridge_spec,
        standardizer=scaler_base,
        guard_name=f"{pfx_up}RIDGE_WEIGHTS_H",
        weight_type="hls_ridge_t",
        raw_type="hls_raw_t",
        use_shared_types_header=True,
    )
    x_norm_ridge = standardize_like_hls(x_raw_seq, scaler_base, raw_spec, ridge_spec)
    y_ref_ridge = step_by_step_golden(
        x_norm_ridge, lags, simulate_ridge_forward, folded_ridge, ridge_spec
    )
    export_golden_sequence_to_hls_header(
        args.hls_dir / f"{pfx}ridge_golden.h",
        x_raw_seq,
        y_ref_ridge,
        raw_type="hls_raw_t",
        out_type="hls_ridge_t",
        guard_name=f"{pfx_up}RIDGE_GOLDEN_H",
    )

    print(f"=== Exportação Vitis HLS Concluída (features={tds.x_flat.shape[1]}, prefix='{pfx}') ===")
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
