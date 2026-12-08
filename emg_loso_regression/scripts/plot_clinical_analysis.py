"""
scripts/plot_clinical_analysis.py
---------------------------------
Gerador de Figuras Clínicas & Validação Física para o Artigo:
1. Figura 4 (`fig4_trajectories_vicon_vs_hls.{png,pdf}`):
   Curvas temporais contínuas dos 5 dedos (15 s em tarefa combinada do `rep2`),
   sobrepondo Vicon (Ground Truth), `BioMLP-Temporal` (`float32`) e
   simulação FPGA (`ap_fixed<18, 8>`).
2. Figura 5 (`fig5_freq_and_task_breakdown.{png,pdf}`) + `table_clinical_breakdown.{csv,md}`:
   Análise granular por frequência (`0.50 Hz` vs. `0.75 Hz`) e por categoria motora
   (Dedos Isolados Tasks 1-5 vs. Tarefas Combinadas/Preensão Tasks 6-8), em
   UDA Zero-Shot e Personalizado (`float32` e `ap_fixed<18, 8>`).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from emg_loso.config import TEST_REPS
from emg_loso.connectors import (
    BioMLPRegressor,
    BioMlpConfig,
    FixedPointSpec,
    extract_folded_biomlp_layers,
    quantize_ap_fixed,
    simulate_biomlp_forward,
)
from emg_loso.controllers.loso_controller import FeatureStandardizer
from emg_loso.controllers.metrics import compute_regression_metrics
from emg_loso.domain.signal.temporal import (
    apply_causal_ema,
    build_causal_lag_features,
    find_recording_segments,
)
from emg_loso.repositories import NpzSubjectCacheRepository

DOF_LABELS = ["Thumb (deg)", "Index (deg)", "Middle (deg)", "Ring (deg)", "Little (deg)"]


def _apply_fixed_ema(
    y_seq: np.ndarray,
    task_ids: np.ndarray,
    rep_ids: np.ndarray,
    freq_codes: np.ndarray,
    spec: FixedPointSpec,
) -> np.ndarray:
    """OutEMA causal com >> 2 bit-accurate para ponto fixo."""
    out = np.empty_like(y_seq, dtype=np.float32)
    for start, end in find_recording_segments(task_ids, rep_ids, freq_codes):
        ema = quantize_ap_fixed(y_seq[start], spec)
        out[start] = ema
        for t in range(start + 1, end):
            delta = quantize_ap_fixed(y_seq[t] - ema, spec)
            step = quantize_ap_fixed(delta * np.float32(0.25), spec)
            ema = quantize_ap_fixed(ema + step, spec)
            out[t] = ema
    return out


def plot_trajectories(
    y_true: np.ndarray,
    y_fp32: np.ndarray,
    y_q18: np.ndarray,
    task_ids: np.ndarray,
    rep_ids: np.ndarray,
    freq_codes: np.ndarray,
    out_dir: Path,
    target_subject: str,
    task_id: int = 8,
    freq_code: int = 50,
    n_samples: int = 1500,
) -> None:
    """Figura 4: Vicon vs float32 vs ap_fixed<18,8> em 15s contínuos nos 5 dedos."""
    seg_slice = None
    for s, e in find_recording_segments(task_ids, rep_ids, freq_codes):
        if int(task_ids[s]) == task_id and int(freq_codes[s]) == freq_code and (e - s) >= n_samples:
            seg_slice = slice(s, s + n_samples)
            break
    if seg_slice is None:
        raise RuntimeError(f"Segmento Task {task_id} @ {freq_code} não encontrado no teste.")

    yt = y_true[seg_slice]
    yp = y_fp32[seg_slice]
    yq = y_q18[seg_slice]
    t_sec = np.arange(len(yt)) / 100.0
    seg_metrics = compute_regression_metrics(yt, yq)

    fig, axes = plt.subplots(5, 1, figsize=(12.5, 9.2), sharex=True, dpi=300)
    for d, ax in enumerate(axes):
        ax.plot(t_sec, yt[:, d], color="#0f172a", linewidth=1.6, label="Ground Truth (Vicon)")
        ax.plot(t_sec, yp[:, d], color="#2563eb", linewidth=1.2, alpha=0.85, label="BioMLP-Temporal (float32)")
        ax.plot(t_sec, yq[:, d], color="#10b981", linewidth=1.2, linestyle="--", label="FPGA Quantized (ap_fixed<18,8>)")
        fm = seg_metrics.per_finger[d]
        ax.set_ylabel(DOF_LABELS[d], fontsize=9)
        ax.set_title(
            f"{DOF_LABELS[d].split()[0]} — R² = {fm.r2:.3f} | RMSE = {fm.rmse_deg:.2f}° | r = {fm.pearson_r:.3f}",
            loc="right",
            fontsize=8.5,
            pad=2,
        )
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].legend(loc="upper left", ncol=3, frameon=True, fontsize=8.5)
    axes[-1].set_xlabel("Time (s) [100 Hz causal stream]", fontsize=10)
    fig.suptitle(
        f"Continuous 5-DoF Finger Kinematics Decoding ({target_subject}, Rep 2, Task {task_id}, {freq_code/100:.2f} Hz)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_trajectories_vicon_vs_hls.png", dpi=300)
    fig.savefig(out_dir / "fig4_trajectories_vicon_vs_hls.pdf")
    plt.close(fig)


def plot_clinical_breakdown(
    y_true: np.ndarray,
    preds_map: dict[str, np.ndarray],
    task_ids: np.ndarray,
    freq_codes: np.ndarray,
    out_dir: Path,
    target_subject: str,
) -> list[dict]:
    """Figura 5 + Tabela: 0.50 Hz vs 0.75 Hz e Isolated (1-5) vs Combined (6-8)."""
    slices = [
        ("0.50 Hz (Slow)", freq_codes == 50),
        ("0.75 Hz (Fast)", freq_codes == 75),
        ("Isolated (Tasks 1–5)", np.isin(task_ids, [1, 2, 3, 4, 5])),
        ("Combined (Tasks 6–8)", np.isin(task_ids, [6, 7, 8])),
        ("All Tasks", np.ones(len(task_ids), dtype=bool)),
    ]

    rows: list[dict] = []
    for cond_label, mask in slices:
        yt = y_true[mask]
        for reg_label, y_pred in preds_map.items():
            m = compute_regression_metrics(yt, y_pred[mask])
            rows.append({
                "condition": cond_label,
                "regime": reg_label,
                "r2": round(m.mean_r2, 4),
                "rmse_deg": round(m.mean_rmse_deg, 2),
                "nrmse_pct": round(m.mean_nrmse_pct, 2),
                "pearson_r": round(m.mean_pearson_r, 4),
            })

    csv_path = out_dir / "table_clinical_breakdown.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        "| Condition | Regime | R2 | RMSE (deg) | NRMSE (%) | Pearson r |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['condition']} | {r['regime']} | {r['r2']:.4f} | {r['rmse_deg']:.2f} | {r['nrmse_pct']:.2f} | {r['pearson_r']:.4f} |"
        )
    (out_dir / "table_clinical_breakdown.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Plotar Figura 5 (apenas condições específicas, sem 'All Tasks')
    plot_conds = [c for c, _ in slices[:-1]]
    regimes = list(preds_map.keys())
    x = np.arange(len(plot_conds))
    width = 0.8 / len(regimes)
    colors = ["#94a3b8", "#2563eb", "#10b981"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.3), dpi=300)
    for ax, (metric_key, ylabel) in zip(axes, [("r2", "R² ↑"), ("rmse_deg", "RMSE (°) ↓")]):
        for i, reg in enumerate(regimes):
            vals = [next(r[metric_key] for r in rows if r["condition"] == c and r["regime"] == reg) for c in plot_conds]
            offset = (i - (len(regimes) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width, label=reg, color=colors[i % len(colors)], edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(plot_conds, rotation=12, ha="right", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[0].set_ylim(0.0, 1.0)
    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)
    fig.suptitle(
        f"Clinical Breakdown by Speed & Task Complexity ({target_subject}, BioMLP-Temporal + UDA)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_freq_and_task_breakdown.png", dpi=300)
    fig.savefig(out_dir / "fig5_freq_and_task_breakdown.pdf")
    plt.close(fig)
    return rows


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Gerador de figuras clínicas (Etapa 6)")
    p.add_argument("--cache-dir", type=Path, default=root / "data" / "cache_hw_causal")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "figures")
    p.add_argument("--target-subject", type=str, default="Sub001")
    p.add_argument("--source-subjects", nargs="+", default=["Sub002", "Sub003", "Sub004", "Sub005"])
    p.add_argument("--epochs", type=int, default=15)
    args = p.parse_args()

    repo = NpzSubjectCacheRepository(args.cache_dir)
    lags = (5, 10)
    x_list, y_list = [], []
    for s in args.source_subjects:
        ds = repo.load_subject(s)
        mask = np.isfinite(ds.x_flat).all(axis=1) & np.isfinite(ds.y_angles).all(axis=1)
        xb = ds.x_flat[mask].copy()
        FeatureStandardizer().fit_transform(xb, inplace=True)
        x_lag = build_causal_lag_features(xb, ds.task_ids[mask], ds.rep_ids[mask], ds.freq_codes[mask], lags=lags)
        x_list.append(x_lag)
        y_list.append(ds.y_angles[mask])
    x_tr = np.concatenate(x_list, axis=0)
    y_tr = np.concatenate(y_list, axis=0)

    tds = repo.load_subject(args.target_subject)
    cal_mask = (~np.isin(tds.rep_ids, TEST_REPS)) & np.isfinite(tds.x_flat).all(axis=1) & np.isfinite(tds.y_angles).all(axis=1)
    tst_mask = np.isin(tds.rep_ids, TEST_REPS) & np.isfinite(tds.x_flat).all(axis=1) & np.isfinite(tds.y_angles).all(axis=1)

    scaler = FeatureStandardizer().fit(tds.x_flat[cal_mask])
    x_cal_s = scaler.transform(tds.x_flat[cal_mask])
    x_tst_s = scaler.transform(tds.x_flat[tst_mask])

    x_cal_lag = build_causal_lag_features(x_cal_s, tds.task_ids[cal_mask], tds.rep_ids[cal_mask], tds.freq_codes[cal_mask], lags=lags)
    x_tst_lag = build_causal_lag_features(x_tst_s, tds.task_ids[tst_mask], tds.rep_ids[tst_mask], tds.freq_codes[tst_mask], lags=lags)
    y_cal = tds.y_angles[cal_mask]
    y_tst = tds.y_angles[tst_mask]
    t_tst, r_tst, f_tst = tds.task_ids[tst_mask], tds.rep_ids[tst_mask], tds.freq_codes[tst_mask]

    bio = BioMLPRegressor(BioMlpConfig(n_temporal_blocks=3, branch_units=24, fusion_units=64, epochs=args.epochs, batch_size=1024))
    bio.fit_backbone(x_tr, y_tr)
    y_zs = apply_causal_ema(bio.predict(x_tst_lag), t_tst, r_tst, f_tst, alpha=0.25)

    bio.adapt_head(x_cal_lag, y_cal)
    y_pers_fp32 = apply_causal_ema(bio.predict(x_tst_lag), t_tst, r_tst, f_tst, alpha=0.25)

    spec_18_8 = FixedPointSpec(18, 8)
    folded = extract_folded_biomlp_layers(bio)
    y_raw_q18 = simulate_biomlp_forward(x_tst_lag, folded, spec=spec_18_8)
    y_pers_q18 = _apply_fixed_ema(y_raw_q18, t_tst, r_tst, f_tst, spec_18_8)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_trajectories(y_tst, y_pers_fp32, y_pers_q18, t_tst, r_tst, f_tst, args.out_dir, args.target_subject)
    plot_clinical_breakdown(
        y_tst,
        {
            "UDA Zero-Shot (0 labels)": y_zs,
            "Personalized (float32)": y_pers_fp32,
            "Personalized (ap_fixed<18,8>)": y_pers_q18,
        },
        t_tst,
        f_tst,
        args.out_dir,
        args.target_subject,
    )
    print(f"Figuras clínicas salvas em {args.out_dir}")
    print((args.out_dir / "table_clinical_breakdown.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
