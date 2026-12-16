"""
controllers/temporal_loso_controller.py
---------------------------------------
Orquestração do protocolo LOSO Temporal Causal e do estudo UDA / Curva de Calibração.
Sem dependências diretas de TensorFlow ou Scikit-Learn (delegadas a `connectors/`).
"""
from __future__ import annotations

import gc
import numpy as np

from emg_loso.config import TEST_REPS
from emg_loso.connectors.biomlp_connector import (
    BioMLPRegressor,
    BioMlpConfig,
    assemble_lagged_batch,
)
from emg_loso.controllers.loso_controller import FeatureStandardizer, FoldEvaluationResult
from emg_loso.controllers.metrics import compute_regression_metrics
from emg_loso.domain.entities import FoldPartition
from emg_loso.domain.ports import SubjectCacheRepositoryPort
from emg_loso.domain.signal.temporal import (
    apply_causal_ema,
    compute_causal_lag_indices,
    find_recording_segments,
)


def fit_ridge_temporal_chunked(
    x_base: np.ndarray,
    lag_idx: np.ndarray,
    y: np.ndarray,
    alpha: float,
    chunk_size: int = 50_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Equações normais em blocos para Ridge com lags causais (< 250 MB RAM extra)."""
    n_rows = len(x_base)
    n_feat = x_base.shape[1] * (1 + lag_idx.shape[1])
    n_out = y.shape[1]

    sum_x = np.zeros(n_feat, dtype=np.float64)
    sum_y = np.zeros(n_out, dtype=np.float64)
    for s in range(0, n_rows, chunk_size):
        rows = np.arange(s, min(s + chunk_size, n_rows))
        xb = assemble_lagged_batch(x_base, lag_idx, rows).astype(np.float64, copy=False)
        sum_x += xb.sum(axis=0)
        sum_y += y[rows].astype(np.float64, copy=False).sum(axis=0)
    x_mean = sum_x / n_rows
    y_mean = sum_y / n_rows

    xtx = np.zeros((n_feat, n_feat), dtype=np.float64)
    xty = np.zeros((n_feat, n_out), dtype=np.float64)
    for s in range(0, n_rows, chunk_size):
        rows = np.arange(s, min(s + chunk_size, n_rows))
        xb = assemble_lagged_batch(x_base, lag_idx, rows).astype(np.float64, copy=False) - x_mean
        yb = y[rows].astype(np.float64, copy=False) - y_mean
        xtx += xb.T @ xb
        xty += xb.T @ yb

    xtx.flat[:: n_feat + 1] += alpha
    w = np.linalg.solve(xtx, xty)
    return w.astype(np.float32), (y_mean - x_mean @ w).astype(np.float32)


def select_calibration_mask(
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


def load_split_subjects(
    repo: SubjectCacheRepositoryPort,
    source_subjects: tuple[str, ...] | list[str],
    target_subject: str,
    lags: tuple[int, ...],
    per_subject_norm: bool,
):
    """Carrega sujeitos de origem e alvo aplicando Global Scaler ou PS-Norm + UDA."""
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    lag_list: list[np.ndarray] = []
    total_rows = 0
    n_feat: int | None = None
    n_out: int | None = None

    for src in source_subjects:
        ds = repo.load_subject(src)
        mask = np.isfinite(ds.x_flat).all(axis=1) & np.isfinite(ds.y_angles).all(axis=1)
        xb = ds.x_flat[mask].copy() if per_subject_norm else ds.x_flat[mask]
        yb = ds.y_angles[mask]
        if n_feat is None:
            n_feat = xb.shape[1]
            n_out = yb.shape[1]
        l_idx = compute_causal_lag_indices(
            ds.task_ids[mask], ds.rep_ids[mask], ds.freq_codes[mask], lags=lags
        )
        if per_subject_norm:
            FeatureStandardizer().fit_transform(xb, inplace=True)
        x_list.append(xb)
        y_list.append(yb)
        lag_list.append(l_idx)
        total_rows += len(xb)

    assert n_feat is not None and n_out is not None
    x_train = np.empty((total_rows, n_feat), dtype=np.float32)
    y_train = np.empty((total_rows, n_out), dtype=np.float32)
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


def run_temporal_fold(
    repo: SubjectCacheRepositoryPort,
    partition: FoldPartition,
    model_key: str,
    lags: tuple[int, ...],
    output_ema_alpha: float,
    epochs: int,
    batch_size: int,
    branch_units: int,
    fusion_units: int,
    ridge_alpha: float,
    per_subject_norm: bool = False,
) -> FoldEvaluationResult:
    """Executa 1 fold LOSO completo com contexto temporal causal e OutEMA."""
    (
        x_train, y_train, lag_train,
        x_cal_s, y_cal, lag_cal, _tc, _rc, _fc,
        x_tst_s, y_tst, lag_tst, t_tst, r_tst, f_tst,
    ) = load_split_subjects(
        repo,
        partition.source_subjects,
        partition.target_subject,
        lags=lags,
        per_subject_norm=per_subject_norm,
    )

    x_cal_lag = assemble_lagged_batch(x_cal_s, lag_cal, np.arange(len(x_cal_s)))
    x_tst_lag = assemble_lagged_batch(x_tst_s, lag_tst, np.arange(len(x_tst_s)))

    norm_suffix = ", norm=ps_uda" if per_subject_norm else ""
    if model_key == "ridge_temporal":
        model_name = f"Ridge-Temporal(lags={lags}, ema={output_ema_alpha}{norm_suffix})"
        w_zs, b_zs = fit_ridge_temporal_chunked(x_train, lag_train, y_train, alpha=ridge_alpha)
        del x_train, lag_train, y_train
        gc.collect()

        y_zs = (x_tst_lag @ w_zs + b_zs).astype(np.float32)
        w_p, b_p = fit_ridge_temporal_chunked(x_cal_s, lag_cal, y_cal, alpha=ridge_alpha)
        y_pers = (x_tst_lag @ w_p + b_p).astype(np.float32)

    elif model_key == "biomlp_temporal":
        cfg = BioMlpConfig(
            n_temporal_blocks=1 + len(lags),
            n_features_per_muscle=x_train.shape[1] // 2,
            branch_units=branch_units,
            fusion_units=fusion_units,
            epochs=epochs,
            batch_size=batch_size,
            ridge_alpha=ridge_alpha,
        )
        plugin = BioMLPRegressor(cfg)
        model_name = (
            f"BioMLP-Temporal(b{branch_units}-f{fusion_units}, lags={lags}, ema={output_ema_alpha}{norm_suffix})"
        )
        plugin.fit_backbone_lagged(x_train, lag_train, y_train)
        del x_train, lag_train, y_train
        gc.collect()

        y_zs = plugin.predict(x_tst_lag)
        plugin.adapt_head(x_cal_lag, y_cal)
        y_pers = plugin.predict(x_tst_lag)
    else:
        raise ValueError(f"Modelo temporal desconhecido: {model_key}")

    if output_ema_alpha < 1.0:
        y_zs = apply_causal_ema(y_zs, t_tst, r_tst, f_tst, alpha=output_ema_alpha)
        y_pers = apply_causal_ema(y_pers, t_tst, r_tst, f_tst, alpha=output_ema_alpha)

    return FoldEvaluationResult(
        fold_index=partition.fold_index,
        target_subject=partition.target_subject,
        model_name=model_name,
        zero_shot=compute_regression_metrics(y_tst, y_zs),
        personalized=compute_regression_metrics(y_tst, y_pers),
    )


def eval_uda_fold_both_models(
    repo: SubjectCacheRepositoryPort,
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
    ) = load_split_subjects(repo, source_subjects, target, lags, per_subject_norm=per_subject_norm)

    x_cal_lag = assemble_lagged_batch(x_cal_s, lag_cal, np.arange(len(x_cal_s)))
    x_tst_lag = assemble_lagged_batch(x_tst_s, lag_tst, np.arange(len(x_tst_s)))
    norm_tag = "PS-Norm+UDA" if per_subject_norm else "GlobalScaler"

    uda_rows: list[dict] = []
    cal_rows: list[dict] = []

    # 1) Ridge-Temporal
    w_zs, b_zs = fit_ridge_temporal_chunked(x_tr, lag_tr, y_tr, alpha=10.0)
    y_zs_r = apply_causal_ema((x_tst_lag @ w_zs + b_zs).astype(np.float32), t_tst, r_tst, f_tst, alpha=output_ema)
    m_zs_r = compute_regression_metrics(y_tst, y_zs_r)
    uda_rows.append({
        "model": "Ridge-Temporal", "norm": norm_tag, "subject": target,
        "r2": m_zs_r.mean_r2, "rmse": m_zs_r.mean_rmse_deg, "r": m_zs_r.mean_pearson_r,
    })

    for frac in calib_fractions:
        cm = select_calibration_mask(t_cal, r_cal, f_cal, frac)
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
        n_temporal_blocks=1 + len(lags),
        n_features_per_muscle=x_tr.shape[1] // 2,  
        branch_units=24, fusion_units=64,
        epochs=epochs, batch_size=batch_size, ridge_alpha=10.0,
    )
    bio = BioMLPRegressor(cfg)
    bio.fit_backbone_lagged(x_tr, lag_tr, y_tr)
    del x_tr, y_tr, lag_tr
    gc.collect()

    y_zs_b = apply_causal_ema(bio.predict(x_tst_lag), t_tst, r_tst, f_tst, alpha=output_ema)
    m_zs_b = compute_regression_metrics(y_tst, y_zs_b)
    uda_rows.append({
        "model": "BioMLP-Temporal", "norm": norm_tag, "subject": target,
        "r2": m_zs_b.mean_r2, "rmse": m_zs_b.mean_rmse_deg, "r": m_zs_b.mean_pearson_r,
    })

    for frac in calib_fractions:
        cm = select_calibration_mask(t_cal, r_cal, f_cal, frac)
        bio.adapt_head(x_cal_lag[cm], y_cal[cm])
        y_p = apply_causal_ema(bio.predict(x_tst_lag), t_tst, r_tst, f_tst, alpha=output_ema)
        mp = compute_regression_metrics(y_tst, y_p)
        cal_rows.append({
            "model": "BioMLP-Temporal", "norm": norm_tag, "subject": target,
            "calib_frac": frac, "r2": mp.mean_r2, "rmse": mp.mean_rmse_deg, "r": mp.mean_pearson_r,
        })

    return uda_rows, cal_rows


def summarize_study_rows(rows: list[dict], group_keys: tuple[str, ...]) -> list[dict]:
    """Agrega médias e desvios-padrão amostrais (`ddof=1`) por grupo experimental."""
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
