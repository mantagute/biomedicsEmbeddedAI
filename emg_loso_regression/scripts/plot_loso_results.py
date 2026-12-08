"""
scripts/plot_loso_results.py
----------------------------
Gerador automático de tabelas (Markdown/CSV) e figuras de qualidade de publicação
(PNG/PDF 300 DPI) a partir dos resultados LOSO em `results/{ridge,mlp,cnn2d}/`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_LABELS = {
    "ridge": "Ridge (Linear)",
    "mlp": "DeepMLP (128-64)",
    "cnn2d": "TopographicCNN2D (GAP)",
    "ridge_temporal": "Ridge-Temporal",
    "biomlp_temporal": "BioMLP-Temporal",
    "biomlp_temporal_uda": "BioMLP-Temporal + UDA",
}
DOF_ORDER = ["thumb_z", "index_z", "middle_z", "ring_z", "little_z"]
DOF_LABELS = ["Thumb", "Index", "Middle", "Ring", "Little"]


def load_available_results(results_root: Path, model_keys: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Carrega `loso_folds.csv`, `loso_per_finger.csv` e `loso_summary.json` disponíveis."""
    folds_frames: list[pd.DataFrame] = []
    finger_frames: list[pd.DataFrame] = []
    summaries: list[dict] = []

    for key in model_keys:
        mdir = results_root / key
        folds_path = mdir / "loso_folds.csv"
        finger_path = mdir / "loso_per_finger.csv"
        summary_path = mdir / "loso_summary.json"
        if not (folds_path.exists() and finger_path.exists() and summary_path.exists()):
            continue

        df_folds = pd.read_csv(folds_path)
        df_folds["model_key"] = key
        df_folds["model_label"] = MODEL_LABELS.get(key, key)
        folds_frames.append(df_folds)

        df_finger = pd.read_csv(finger_path)
        df_finger["model_key"] = key
        df_finger["model_label"] = MODEL_LABELS.get(key, key)
        finger_frames.append(df_finger)

        s_list = json.loads(summary_path.read_text(encoding="utf-8"))
        for item in s_list:
            item["model_key"] = key
            item["model_label"] = MODEL_LABELS.get(key, key)
            summaries.append(item)

    if not folds_frames:
        raise SystemExit(f"Nenhum resultado encontrado em {results_root} para {model_keys}")

    return (
        pd.concat(folds_frames, ignore_index=True),
        pd.concat(finger_frames, ignore_index=True),
        summaries,
    )


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body]) + "\n"


def export_summary_tables(
    df_folds: pd.DataFrame,
    df_fingers: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Gera tabelas consolidadas em CSV e Markdown."""
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for (mkey, mlabel), grp in df_folds.groupby(["model_key", "model_label"], sort=False):
        for regime in ("zero_shot", "personalized"):
            sub = grp[grp["regime"] == regime]
            rows.append({
                "Model": mlabel,
                "Regime": "Zero-Shot" if regime == "zero_shot" else "Personalized",
                "N_Folds": len(sub),
                "RMSE (deg)": f"{sub['mean_rmse_deg'].mean():.2f} ± {sub['mean_rmse_deg'].std(ddof=1):.2f}",
                "NRMSE (%)": f"{sub['mean_nrmse_pct'].mean():.2f} ± {sub['mean_nrmse_pct'].std(ddof=1):.2f}",
                "MAE (deg)": f"{sub['mean_mae_deg'].mean():.2f} ± {sub['mean_mae_deg'].std(ddof=1):.2f}",
                "R2": f"{sub['mean_r2'].mean():.3f} ± {sub['mean_r2'].std(ddof=1):.3f}",
                "Pearson r": f"{sub['mean_pearson_r'].mean():.3f} ± {sub['mean_pearson_r'].std(ddof=1):.3f}",
            })
    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(out_dir / "table_summary.csv", index=False)
    (out_dir / "table_summary.md").write_text(_df_to_markdown(df_sum), encoding="utf-8")

    # Tabela por dedo (Personalizado)
    pers = df_fingers[df_fingers["regime"] == "personalized"]
    f_rows = []
    for (mkey, mlabel), grp in pers.groupby(["model_key", "model_label"], sort=False):
        for dof in DOF_ORDER:
            sub = grp[grp["dof"] == dof]
            f_rows.append({
                "Model": mlabel,
                "DoF": dof,
                "RMSE (deg)": f"{sub['rmse_deg'].mean():.2f} ± {sub['rmse_deg'].std(ddof=1):.2f}",
                "NRMSE (%)": f"{sub['nrmse_pct'].mean():.2f} ± {sub['nrmse_pct'].std(ddof=1):.2f}",
                "R2": f"{sub['r2'].mean():.3f} ± {sub['r2'].std(ddof=1):.3f}",
                "Pearson r": f"{sub['pearson_r'].mean():.3f} ± {sub['pearson_r'].std(ddof=1):.3f}",
            })
    df_fsum = pd.DataFrame(f_rows)
    df_fsum.to_csv(out_dir / "table_per_finger.csv", index=False)
    (out_dir / "table_per_finger.md").write_text(_df_to_markdown(df_fsum), encoding="utf-8")


def plot_model_comparison(df_folds: pd.DataFrame, out_dir: Path) -> None:
    """Figura 1: Zero-Shot vs Personalized para RMSE, R² e Pearson r."""
    models = list(df_folds["model_label"].unique())
    x = np.arange(len(models))
    width = 0.35

    metrics = [
        ("mean_rmse_deg", "RMSE (°) ↓", None),
        ("mean_r2", "R² ↑", (-1.5, 1.0)),
        ("mean_pearson_r", "Pearson r ↑", (0.0, 1.0)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300)
    for ax, (col, ylabel, ylim) in zip(axes, metrics):
        zs_means, zs_sds, p_means, p_sds = [], [], [], []
        for m in models:
            sub_zs = df_folds[(df_folds["model_label"] == m) & (df_folds["regime"] == "zero_shot")][col]
            sub_p = df_folds[(df_folds["model_label"] == m) & (df_folds["regime"] == "personalized")][col]
            zs_means.append(sub_zs.mean())
            zs_sds.append(sub_zs.std(ddof=1))
            p_means.append(sub_p.mean())
            p_sds.append(sub_p.std(ddof=1))

        ax.bar(x - width / 2, zs_means, width, yerr=zs_sds, capsize=4, label="Zero-Shot", color="#94a3b8", edgecolor="black", linewidth=0.6)
        ax.bar(x + width / 2, p_means, width, yerr=p_sds, capsize=4, label="Personalized (Head-TL)", color="#2563eb", edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=12, ha="right", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if col == "mean_r2":
            ax.axhline(0.0, color="black", linewidth=0.8, linestyle=":")

    axes[0].legend(loc="upper right", frameon=True, fontsize=8)
    fig.suptitle("LOSO Cross-Subject Evaluation (N = 21 Subjects, 5-DoF Finger Kinematics)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_model_comparison.png", dpi=300)
    fig.savefig(out_dir / "fig1_model_comparison.pdf")
    plt.close(fig)


def plot_per_finger(df_fingers: pd.DataFrame, out_dir: Path) -> None:
    """Figura 2: Desempenho por dedo (Personalized) entre os modelos."""
    pers = df_fingers[df_fingers["regime"] == "personalized"]
    models = list(pers["model_label"].unique())
    x = np.arange(len(DOF_ORDER))
    width = 0.8 / max(1, len(models))
    colors = ["#94a3b8", "#3b82f6", "#f59e0b", "#475569", "#059669", "#0d9488"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=300)
    for ax, (col, ylabel) in zip(axes, [("r2", "Personalized R² ↑"), ("rmse_deg", "Personalized RMSE (°) ↓")]):
        for i, m in enumerate(models):
            means, sds = [], []
            for dof in DOF_ORDER:
                vals = pers[(pers["model_label"] == m) & (pers["dof"] == dof)][col]
                means.append(vals.mean())
                sds.append(vals.std(ddof=1))
            offset = (i - (len(models) - 1) / 2.0) * width
            ax.bar(x + offset, means, width, yerr=sds, capsize=3, label=m, color=colors[i % len(colors)], edgecolor="black", linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(DOF_LABELS, fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[0].set_ylim(0.0, 1.0)
    axes[0].legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.suptitle("Per-Finger Personalized Regression Performance (Mean ± SD across 21 Subjects)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_per_finger_performance.png", dpi=300)
    fig.savefig(out_dir / "fig2_per_finger_performance.pdf")
    plt.close(fig)


def plot_per_subject(df_folds: pd.DataFrame, out_dir: Path) -> None:
    """Figura 3: R² Personalizado por sujeito (Sub001..Sub021) comparando modelos."""
    pers = df_folds[df_folds["regime"] == "personalized"].copy()
    subjects = sorted(pers["target_subject"].unique())
    models = list(pers["model_label"].unique())
    x = np.arange(len(subjects))
    markers = ["o", "s", "^", "D", "P", "*"]
    colors = ["#94a3b8", "#3b82f6", "#f59e0b", "#475569", "#059669", "#0d9488"]

    fig, ax = plt.subplots(figsize=(13, 4.2), dpi=300)
    for i, m in enumerate(models):
        sub = pers[pers["model_label"] == m].set_index("target_subject").reindex(subjects)
        ax.plot(x, sub["mean_r2"].values, marker=markers[i % len(markers)], linewidth=1.6, markersize=5.5, label=m, color=colors[i % len(colors)])

    ax.axhline(0.0, color="red", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("Personalized R² (Mean over 5 DoFs)", fontsize=10)
    ax.set_title("Subject-by-Subject Personalized R² Across All 21 LOSO Folds", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_per_subject_r2.png", dpi=300)
    fig.savefig(out_dir / "fig3_per_subject_r2.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gerador de gráficos e tabelas LOSO")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["ridge", "mlp", "cnn2d", "ridge_temporal", "biomlp_temporal", "biomlp_temporal_uda"],
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "figures",
    )
    args = parser.parse_args()

    df_folds, df_fingers, _ = load_available_results(args.results_root, args.models)
    export_summary_tables(df_folds, df_fingers, args.out_dir)
    plot_model_comparison(df_folds, args.out_dir)
    plot_per_finger(df_fingers, args.out_dir)
    plot_per_subject(df_folds, args.out_dir)
    print(f"Tabelas e figuras geradas com sucesso em: {args.out_dir}")
    print((args.out_dir / "table_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
