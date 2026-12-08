"""
scripts/run_uda_and_calibration_study.py
----------------------------------------
Estudo de Otimização Biomédica com Custo Zero de Hardware na FPGA:
1. Per-Subject Normalization + UDA (Subject-Adaptive Z-Score):
   - No treino, cada sujeito de origem é normalizado pela sua própria estatística EMG.
   - No sujeito alvo inédito, atualiza apenas `STD_MEAN[384]` e `STD_INV_SCALE[384]`
     usando EMG não-rotulado (`rep0+1` sem rótulos Vicon!) -> **0 LUTs/DSPs extras**.
2. Curva de Eficiência de Calibração (`Head-TL`):
   - Mede o R²/RMSE usando `10%` (~3.5s/tarefa), `25%` (~8.7s/tarefa), `50%` (só `rep0`)
     e `100%` (`rep0+rep1`) na calibração da cabeça linear.
"""
from __future__ import annotations

import argparse
import csv
import gc
from pathlib import Path
import time

import numpy as np
from tensorflow.keras import callbacks, optimizers

from emg_loso.config import TEST_REPS
from emg_loso.connectors.biomlp_connector import BioMLPRegressor, BioMlpConfig
from emg_loso.controllers.loso_controller import FeatureStandardizer
from emg_loso.controllers.metrics import compute_regression_metrics
from emg_loso.domain.signal.temporal import (
    apply_causal_ema,
    compute_causal_lag_indices,
    find_recording_segments,
)
from emg_loso.repositories import NpzSubjectCacheRepository

from run_temporal_loso import (  # type: ignore[import-not-found]
    _TemporalBioMlpSequence,
    _assemble_lagged_batch,
    _fit_ridge_temporal_chunked,
)


def _select_calibration_mask(
    task_ids: np.ndarray,
    rep_ids: np.ndarray,
    freq_codes: np.ndarray,
    fraction: float,
) -> np.ndarray:
    """Seleciona fração realista de calibração mantendo todas as tarefas representadas."""
    n = len(rep_ids)
    if fraction >= 0.999:
        return np.ones(n, dtype=bool)
    if abs(fraction - 0.50) < 1e-6:
        mask = rep_ids == 0
        if mask.any():
            return mask

    mask = np.zeros(n, dtype=bool)
    for start, end in find_recording_segments(task_ids, rep_ids, freq_codes):
        keep = max(1, int((end - start) * fraction))
        mask[start : start + keep] = True
    return mask


def _load_split_subjects(
    repo: NpzSubjectCacheRepository,
    source_subjects: list[str],
    target_subject: str,
    lags: tuple[int, ...],
    per_subject_norm: bool,
):
    """Carrega sujeitos de origem e alvo aplicando Global Scaler ou PS-Norm + UDA."""
    x_list, y_list, lag_list = [], [], []
    total_rows = 0
    for s in source_subjects:
        ds = repo.load_subject(s)
        mask = np.isfinite(ds.x_flat).all(axis=1) & np.isfinite(ds.y_angles).all(axis=1)
        xb = ds.x_flat[mask].copy()
        yb = ds.y_angles[mask]
        lb = compute_causal_lag_indices(
            ds.task_ids[mask], ds.rep_ids[mask], ds.freq_codes[mask], lags=lags
        )
        if per_subject_norm:
            FeatureStandardizer().fit_transform(xb, inplace=True)
        x_list.append(xb)
        y_list.append(yb)
        lag_list.append(lb)
        total_rows += len(xb)

    x_train = np.empty((total_rows, 384), dtype=np.float32)
    y_train = np.empty((total_rows, 5), dtype=np.float32)
    lag_train = np.empty((total_rows, len(lags)), dtype=np.int32)
    off = 0
    while x_list:
        xb, yb, lb = x_list.pop(0), y_list.pop(0), lag_list.pop(0)
        n = len(xb)
        x_train[off : off + n] = xb
        y_train[off : off + n] = yb
        lag_train[off : off + n] = lb + off
        off += n
        del xb, yb, lb

    tds = repo.load_subject(target_subject)
    cal_mask = (
        (~np.isin(tds.rep_ids, TEST_REPS))
        & np.isfinite(tds.x_flat).all(axis=1)
        & np.isfinite(tds.y_angles).all(axis=1)
    )
    tst_mask = (
        np.isin(tds.rep_ids, TEST_REPS)
        & np.isfinite(tds.x_flat).all(axis=1)
        & np.isfinite(tds.y_angles).all(axis=1)
    )

    x_cal = tds.x_flat[cal_mask]
    y_cal = tds.y_angles[cal_mask]
    t_cal, r_cal, f_cal = tds.task_ids[cal_mask], tds.rep_ids[cal_mask], tds.freq_codes[cal_mask]
    lag_cal = compute_causal_lag_indices(t_cal, r_cal, f_cal, lags=lags)

    x_tst = tds.x_flat[tst_mask]
    y_tst = tds.y_angles[tst_mask]
    t_tst, r_tst, f_tst = tds.task_ids[tst_mask], tds.rep_ids[tst_mask], tds.freq_codes[tst_mask]
    lag_tst = compute_causal_lag_indices(t_tst, r_tst, f_tst, lags=lags)

    if per_subject_norm:
        # UDA: calcula Z-score apenas no EMG nao-rotulado de calibracao do alvo
        scaler = FeatureStandardizer().fit(x_cal)
    else:
        scaler = FeatureStandardizer()
        scaler.fit_transform(x_train, inplace=True)

    x_cal_s = scaler.transform(x_cal)
    x_tst_s = scaler.transform(x_tst)
    return (
        x_train, y_train, lag_train,
        x_cal_s, y_cal, lag_cal, t_cal, r_cal, f_cal,
        x_tst_s, y_tst, lag_tst, t_tst, r_tst, f_tst,
    )


def _eval_fold_both_models(
    repo: NpzSubjectCacheRepository,
    source_subjects: list[str],
    target: str,
    lags: tuple[int, ...],
    output_ema: float,
    epochs: int,
    batch_size: int,
    per_subject_norm: bool,
    calib_fractions: tuple[float, ...],
) -> tuple[list[dict], list[dict]]:
    """Avalia Zero-Shot (ou UDA Zero-Shot) e Curva de Calibração para Ridge e BioMLP."""
    (
        x_tr, y_tr, lag_tr,
        x_cal_s, y_cal, lag_cal, t_cal, r_cal, f_cal,
        x_tst_s, y_tst, lag_tst, t_tst, r_tst, f_tst,
    ) = _load_split_subjects(repo, source_subjects, target, lags, per_subject_norm=per_subject_norm)

    x_cal_lag = _assemble_lagged_batch(x_cal_s, lag_cal, np.arange(len(x_cal_s)))
    x_tst_lag = _assemble_lagged_batch(x_tst_s, lag_tst, np.arange(len(x_tst_s)))
    norm_tag = "PS-Norm+UDA" if per_subject_norm else "GlobalScaler"

    uda_rows: list[dict] = []
    cal_rows: list[dict] = []

    # 1) Ridge-Temporal
    w_zs, b_zs = _fit_ridge_temporal_chunked(x_tr, lag_tr, y_tr, alpha=10.0)
    y_zs_r = apply_causal_ema((x_tst_lag @ w_zs + b_zs).astype(np.float32), t_tst, r_tst, f_tst, alpha=output_ema)
    m_zs_r = compute_regression_metrics(y_tst, y_zs_r)
    uda_rows.append({
        "model": "Ridge-Temporal", "norm": norm_tag, "subject": target,
        "r2": m_zs_r.mean_r2, "rmse": m_zs_r.mean_rmse_deg, "r": m_zs_r.mean_pearson_r,
    })

    for frac in calib_fractions:
        cm = _select_calibration_mask(t_cal, r_cal, f_cal, frac)
        x_sub = x_cal_lag[cm]
        xm = x_sub.mean(axis=0, dtype=np.float64)
        ym = y_cal[cm].mean(axis=0, dtype=np.float64)
        xc = x_sub.astype(np.float64) - xm
        yc = y_cal[cm].astype(np.float64) - ym
        xtx = xc.T @ xc
        xtx.flat[:: x_sub.shape[1] + 1] += 10.0
        wp = np.linalg.solve(xtx, xc.T @ yc).astype(np.float32)
        bp = (ym - xm @ wp).astype(np.float32)
        y_p = apply_causal_ema((x_tst_lag @ wp + bp).astype(np.float32), t_tst, r_tst, f_tst, alpha=output_ema)
        mp = compute_regression_metrics(y_tst, y_p)
        cal_rows.append({
            "model": "Ridge-Temporal", "norm": norm_tag, "subject": target,
            "calib_frac": frac, "r2": mp.mean_r2, "rmse": mp.mean_rmse_deg, "r": mp.mean_pearson_r,
        })

    # 2) BioMLP-Temporal
    cfg = BioMlpConfig(
        n_temporal_blocks=1 + len(lags), branch_units=24, fusion_units=64,
        epochs=epochs, batch_size=batch_size, ridge_alpha=10.0,
    )
    bio = BioMLPRegressor(cfg)
    bio.model.compile(optimizer=optimizers.Adam(cfg.learning_rate), loss="mse")
    perm = np.random.default_rng(cfg.seed).permutation(len(x_tr))
    nv = max(1, int(len(x_tr) * cfg.validation_split))
    tr_seq = _TemporalBioMlpSequence(x_tr, lag_tr, y_tr, perm[nv:], batch_size, True, cfg.seed)
    va_seq = _TemporalBioMlpSequence(x_tr, lag_tr, y_tr, perm[:nv], 1024, False, cfg.seed)
    bio.model.fit(
        tr_seq, validation_data=va_seq, epochs=epochs,
        callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=cfg.early_stopping_patience, restore_best_weights=True)],
        verbose=0,
    )
    del x_tr, y_tr, lag_tr
    gc.collect()

    y_zs_b = apply_causal_ema(bio.predict(x_tst_lag), t_tst, r_tst, f_tst, alpha=output_ema)
    m_zs_b = compute_regression_metrics(y_tst, y_zs_b)
    uda_rows.append({
        "model": "BioMLP-Temporal", "norm": norm_tag, "subject": target,
        "r2": m_zs_b.mean_r2, "rmse": m_zs_b.mean_rmse_deg, "r": m_zs_b.mean_pearson_r,
    })

    for frac in calib_fractions:
        cm = _select_calibration_mask(t_cal, r_cal, f_cal, frac)
        bio.adapt_head(x_cal_lag[cm], y_cal[cm])
        y_p = apply_causal_ema(bio.predict(x_tst_lag), t_tst, r_tst, f_tst, alpha=output_ema)
        mp = compute_regression_metrics(y_tst, y_p)
        cal_rows.append({
            "model": "BioMLP-Temporal", "norm": norm_tag, "subject": target,
            "calib_frac": frac, "r2": mp.mean_r2, "rmse": mp.mean_rmse_deg, "r": mp.mean_pearson_r,
        })

    return uda_rows, cal_rows


def _summarize_rows(rows: list[dict], group_keys: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        k = tuple(r[g] for g in group_keys)
        groups.setdefault(k, []).append(r)

    summary = []
    for k, grp in groups.items():
        r2s = [float(x["r2"]) for x in grp]
        rmses = [float(x["rmse"]) for x in grp]
        rs = [float(x["r"]) for x in grp]
        ddof = 1 if len(grp) > 1 else 0
        row = {g: v for g, v in zip(group_keys, k)}
        row.update({
            "n": len(grp),
            "r2_mean": float(np.mean(r2s)),
            "r2_sd": float(np.std(r2s, ddof=ddof)),
            "rmse_mean": float(np.mean(rmses)),
            "rmse_sd": float(np.std(rmses, ddof=ddof)),
            "r_mean": float(np.mean(rs)),
            "r_sd": float(np.std(rs, ddof=ddof)),
        })
        summary.append(row)
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Estudo UDA (PS-Norm) + Curva de Calibração")
    p.add_argument("--cache-dir", type=Path, default=root / "data" / "cache_hw_causal")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "uda_study")
    p.add_argument("--subjects", nargs="+", default=["Sub001", "Sub002", "Sub003", "Sub015", "Sub019"])
    p.add_argument("--all-cached-sources", action="store_true")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lags", type=int, nargs="+", default=[5, 10])
    p.add_argument("--output-ema", type=float, default=0.25)
    args = p.parse_args()

    repo = NpzSubjectCacheRepository(args.cache_dir)
    all_subs = repo.list_cached_subjects() if args.all_cached_sources else args.subjects
    lags = tuple(args.lags)
    calib_fracs = (0.10, 0.25, 0.50, 1.00)

    t0 = time.perf_counter()
    all_uda, all_cal = [], []
    for target in args.subjects:
        sources = [s for s in all_subs if s != target]
        print(f"\n--- Sujeito Alvo: {target} (Fontes: {len(sources)}) ---")
        for ps_norm in (False, True):
            u_rows, c_rows = _eval_fold_both_models(
                repo, sources, target, lags, args.output_ema, args.epochs, args.batch_size,
                per_subject_norm=ps_norm, calib_fractions=(1.00,) if not ps_norm else calib_fracs,
            )
            all_uda.extend(u_rows)
            all_cal.extend(c_rows)
            for ur in u_rows:
                print(f"  [{ur['norm']:<12s} | ZS ] {ur['model']:<16s} R²={ur['r2']:+.3f} | RMSE={ur['rmse']:5.2f}° | r={ur['r']:.3f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in (("uda_raw.csv", all_uda), ("calibration_raw.csv", all_cal)):
        with (args.out_dir / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    uda_sum = _summarize_rows(all_uda, ("model", "norm"))
    cal_sum = _summarize_rows(all_cal, ("model", "norm", "calib_frac"))

    print("\n=== RESUMO 1: Zero-Shot (GlobalScaler) vs UDA Zero-Shot (PS-Norm, 0 rótulos Vicon) ===")
    md_uda = ["| Model | Normalization | R2 | RMSE (deg) | Pearson r |", "| --- | --- | --- | --- | --- |"]
    for r in uda_sum:
        line = f"| {r['model']} | {r['norm']} | {r['r2_mean']:+.3f} ± {r['r2_sd']:.3f} | {r['rmse_mean']:.2f} ± {r['rmse_sd']:.2f} | {r['r_mean']:.3f} ± {r['r_sd']:.3f} |"
        print(line)
        md_uda.append(line)
    (args.out_dir / "uda_comparison.md").write_text("\n".join(md_uda) + "\n", encoding="utf-8")

    print("\n=== RESUMO 2: Curva de Eficiência de Calibração (Head-TL) ===")
    md_cal = ["| Model | Normalization | Calib Fraction | R2 | RMSE (deg) | Pearson r |", "| --- | --- | --- | --- | --- | --- |"]
    for r in cal_sum:
        line = f"| {r['model']} | {r['norm']} | {int(r['calib_frac']*100)}% | {r['r2_mean']:+.3f} ± {r['r2_sd']:.3f} | {r['rmse_mean']:.2f} ± {r['rmse_sd']:.2f} | {r['r_mean']:.3f} ± {r['r_sd']:.3f} |"
        print(line)
        md_cal.append(line)
    (args.out_dir / "calibration_curve.md").write_text("\n".join(md_cal) + "\n", encoding="utf-8")
    print(f"\nConcluído em {time.perf_counter() - t0:.1f}s. Resultados em: {args.out_dir}")


if __name__ == "__main__":
    main()
