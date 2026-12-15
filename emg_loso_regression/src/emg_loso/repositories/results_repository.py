"""
repositories/results_repository.py
----------------------------------
Camada de Armazenamento (Repository): Persistência atômica de checkpoints de
folds LOSO e exportação de tabelas/resumos experimentais em CSV e JSON.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from emg_loso.controllers.loso_controller import FoldEvaluationResult, LosoSummaryResult
from emg_loso.controllers.metrics import FingerMetrics, RegressionMetrics


def _metrics_to_dict(m: RegressionMetrics) -> dict:
    return {
        "mean_rmse_deg": m.mean_rmse_deg,
        "mean_mae_deg": m.mean_mae_deg,
        "mean_nrmse_pct": m.mean_nrmse_pct,
        "mean_r2": m.mean_r2,
        "mean_pearson_r": m.mean_pearson_r,
        "per_finger": [
            {
                "dof": f.dof,
                "rmse_deg": f.rmse_deg,
                "mae_deg": f.mae_deg,
                "nrmse_pct": f.nrmse_pct,
                "r2": f.r2,
                "pearson_r": f.pearson_r,
            }
            for f in m.per_finger
        ],
    }


def _dict_to_metrics(d: dict) -> RegressionMetrics:
    return RegressionMetrics(
        per_finger=tuple(FingerMetrics(**f) for f in d["per_finger"]),
        mean_rmse_deg=float(d["mean_rmse_deg"]),
        mean_mae_deg=float(d["mean_mae_deg"]),
        mean_nrmse_pct=float(d["mean_nrmse_pct"]),
        mean_r2=float(d["mean_r2"]),
        mean_pearson_r=float(d["mean_pearson_r"]),
    )


def save_fold_checkpoint(path: Path, fold_res: FoldEvaluationResult) -> None:
    """Persiste checkpoint JSON de um fold de forma atômica (`.tmp.json` -> rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fold_index": fold_res.fold_index,
        "target_subject": fold_res.target_subject,
        "model_name": fold_res.model_name,
        "zero_shot": _metrics_to_dict(fold_res.zero_shot),
        "personalized": _metrics_to_dict(fold_res.personalized),
    }
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_fold_checkpoint(path: Path) -> FoldEvaluationResult:
    """Carrega checkpoint JSON de um fold LOSO."""
    d = json.loads(path.read_text(encoding="utf-8"))
    return FoldEvaluationResult(
        fold_index=int(d["fold_index"]),
        target_subject=str(d["target_subject"]),
        model_name=str(d["model_name"]),
        zero_shot=_dict_to_metrics(d["zero_shot"]),
        personalized=_dict_to_metrics(d["personalized"]),
    )


def export_results(summaries: list[LosoSummaryResult], out_dir: Path) -> None:
    """Exporta resultados por fold, por dedo e resumo agregado para CSV/JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_csv = out_dir / "loso_folds.csv"
    with folds_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model",
            "fold_index",
            "target_subject",
            "regime",
            "mean_rmse_deg",
            "mean_mae_deg",
            "mean_nrmse_pct",
            "mean_r2",
            "mean_pearson_r",
        ])
        for s in summaries:
            for fold in s.folds:
                for regime, m in (
                    ("zero_shot", fold.zero_shot),
                    ("personalized", fold.personalized),
                ):
                    writer.writerow([
                        s.model_name,
                        fold.fold_index,
                        fold.target_subject,
                        regime,
                        f"{m.mean_rmse_deg:.4f}",
                        f"{m.mean_mae_deg:.4f}",
                        f"{m.mean_nrmse_pct:.4f}",
                        f"{m.mean_r2:.6f}",
                        f"{m.mean_pearson_r:.6f}",
                    ])

    fingers_csv = out_dir / "loso_per_finger.csv"
    with fingers_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model",
            "fold_index",
            "target_subject",
            "regime",
            "dof",
            "rmse_deg",
            "mae_deg",
            "nrmse_pct",
            "r2",
            "pearson_r",
        ])
        for s in summaries:
            for fold in s.folds:
                for regime, m in (
                    ("zero_shot", fold.zero_shot),
                    ("personalized", fold.personalized),
                ):
                    for finger in m.per_finger:
                        writer.writerow([
                            s.model_name,
                            fold.fold_index,
                            fold.target_subject,
                            regime,
                            finger.dof,
                            f"{finger.rmse_deg:.4f}",
                            f"{finger.mae_deg:.4f}",
                            f"{finger.nrmse_pct:.4f}",
                            f"{finger.r2:.6f}",
                            f"{finger.pearson_r:.6f}",
                        ])

    summary_json = out_dir / "loso_summary.json"
    payload = [
        {
            "model": s.model_name,
            "n_folds": len(s.folds),
            "aggregate": {
                k: {"mean": mean_val, "sd": sd_val}
                for k, (mean_val, sd_val) in s.aggregate_table().items()
            },
        }
        for s in summaries
    ]
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nResultados exportados em:\n  - {folds_csv}\n  - {fingers_csv}\n  - {summary_json}")
