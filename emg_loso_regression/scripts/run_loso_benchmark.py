"""
scripts/run_loso_benchmark.py
-----------------------------
Executor oficial do protocolo LOSO (Leave-One-Subject-Out) para o artigo.

Recursos de Robustez (Anti-OOM e Retomada):
1. Checkpoint por fold: cada fold concluído é salvo atomicamente em
   `<out-dir>/folds/<model>_<SubXXX>.json`. Se o experimento for interrompido,
   basta reexecutar o mesmo comando que ele retoma do próximo fold pendente.
2. Isolamento em subprocesso: por padrão, cada fold roda em um processo filho
   limpo (`--single-fold-subject`), garantindo que 100% da RAM de alocadores do
   TensorFlow seja devolvida ao SO entre folds (evitando `exit code 137`).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable

from emg_loso.connectors import (
    Cnn2dConfig,
    DeepMLPRegressor,
    MlpConfig,
    RidgeRegressor,
    TopographicCNN2D,
)
from emg_loso.controllers import LosoController
from emg_loso.controllers.loso_controller import FoldEvaluationResult, LosoSummaryResult
from emg_loso.controllers.metrics import FingerMetrics, RegressionMetrics
from emg_loso.domain.entities import FoldPartition
from emg_loso.domain.ports import AdaptableRegressorPort
from emg_loso.repositories import NpzSubjectCacheRepository


def build_model_factory(
    model_key: str,
    epochs: int,
    batch_size: int,
    mlp_hidden: tuple[int, ...],
    cnn_latent: int,
    adaptation_mode: str,
    ridge_alpha: float,
) -> Callable[[], AdaptableRegressorPort]:
    """Cria a factory de modelo correspondente à chave CLI."""
    if model_key == "ridge":
        return lambda: RidgeRegressor(alpha=ridge_alpha)
    if model_key == "mlp":
        cfg = MlpConfig(
            hidden_units=mlp_hidden,
            epochs=epochs,
            batch_size=batch_size,
            adaptation_mode=adaptation_mode,  # type: ignore[arg-type]
            ridge_alpha=ridge_alpha,
        )
        return lambda: DeepMLPRegressor(cfg)
    if model_key == "cnn2d":
        cfg_cnn = Cnn2dConfig(
            latent_dim=cnn_latent,
            epochs=epochs,
            batch_size=batch_size,
            adaptation_mode=adaptation_mode,  # type: ignore[arg-type]
            ridge_alpha=ridge_alpha,
        )
        return lambda: TopographicCNN2D(cfg_cnn)
    raise ValueError(f"Modelo desconhecido: {model_key}")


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Runner LOSO Multi-DoF HD-sEMG")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "cache_hw_causal",
        help="Diretório contendo os caches SubXXX.npz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
        help="Diretório de saída para CSVs, JSON e checkpoints de folds",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["ridge", "mlp", "cnn2d"],
        choices=["ridge", "mlp", "cnn2d"],
        help="Modelos a avaliar no protocolo LOSO",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Subconjunto opcional de sujeitos (ex: Sub001 Sub002 Sub003). Padrão: todos em cache.",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Épocas de treino do backbone")
    parser.add_argument("--batch-size", type=int, default=1024, help="Batch size de treino DL")
    parser.add_argument(
        "--mlp-hidden",
        type=int,
        nargs="+",
        default=[128, 64],
        help="Camadas ocultas do DeepMLPRegressor",
    )
    parser.add_argument(
        "--cnn-latent",
        type=int,
        default=64,
        help="Dimensão latente pré-cabeça da TopographicCNN2D",
    )
    parser.add_argument(
        "--adaptation-mode",
        choices=["ridge", "adam"],
        default="ridge",
        help="Modo de personalização da cabeça linear",
    )
    parser.add_argument("--ridge-alpha", type=float, default=10.0, help="Regularização Ridge")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocessa folds mesmo que já exista checkpoint em <out-dir>/folds/",
    )
    parser.add_argument(
        "--single-fold-subject",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def _run_single_fold_worker(args: argparse.Namespace, subjects: list[str]) -> None:
    repo = NpzSubjectCacheRepository(args.cache_dir)
    ctrl = LosoController(repo)
    model_key = args.models[0]
    target = args.single_fold_subject
    idx = subjects.index(target)
    sources = tuple(s for s in subjects if s != target)
    partition = FoldPartition(fold_index=idx, target_subject=target, source_subjects=sources)

    factory = build_model_factory(
        model_key=model_key,
        epochs=args.epochs,
        batch_size=args.batch_size,
        mlp_hidden=tuple(args.mlp_hidden),
        cnn_latent=args.cnn_latent,
        adaptation_mode=args.adaptation_mode,
        ridge_alpha=args.ridge_alpha,
    )
    fold_res = ctrl.run_single_fold(partition, model_factory=factory)
    ckpt_path = args.out_dir / "folds" / f"{model_key}_{target}.json"
    save_fold_checkpoint(ckpt_path, fold_res)
    print(
        f"[Fold {idx + 1:02d}/{len(subjects):02d} | {target}] "
        f"ZS R²={fold_res.zero_shot.mean_r2:+.3f} (RMSE={fold_res.zero_shot.mean_rmse_deg:.2f}°) -> "
        f"Pers R²={fold_res.personalized.mean_r2:+.3f} (RMSE={fold_res.personalized.mean_rmse_deg:.2f}°)"
    )


def main() -> None:
    args = parse_args()
    repo = NpzSubjectCacheRepository(args.cache_dir)
    subjects = args.subjects if args.subjects is not None else repo.list_cached_subjects()
    if len(subjects) < 2:
        raise SystemExit(f"São necessários pelo menos 2 sujeitos em cache; encontrados: {subjects}")

    if args.single_fold_subject is not None:
        _run_single_fold_worker(args, subjects)
        return

    print(f"Executando LOSO em {len(subjects)} sujeitos: {subjects}")
    summaries: list[LosoSummaryResult] = []
    script_path = str(Path(__file__).resolve())

    for model_key in args.models:
        t0 = time.perf_counter()
        print(f"\n{'=' * 70}\nModelo: {model_key}\n{'=' * 70}")
        fold_results: list[FoldEvaluationResult] = []

        for idx, target in enumerate(subjects):
            ckpt_path = args.out_dir / "folds" / f"{model_key}_{target}.json"
            if ckpt_path.exists() and not args.overwrite:
                fold_res = load_fold_checkpoint(ckpt_path)
                print(
                    f"[Fold {idx + 1:02d}/{len(subjects):02d} | {target}] (cache) "
                    f"ZS R²={fold_res.zero_shot.mean_r2:+.3f} (RMSE={fold_res.zero_shot.mean_rmse_deg:.2f}°) -> "
                    f"Pers R²={fold_res.personalized.mean_r2:+.3f} (RMSE={fold_res.personalized.mean_rmse_deg:.2f}°)"
                )
            else:
                cmd = [
                    sys.executable,
                    script_path,
                    "--cache-dir", str(args.cache_dir),
                    "--out-dir", str(args.out_dir),
                    "--models", model_key,
                    "--subjects", *subjects,
                    "--epochs", str(args.epochs),
                    "--batch-size", str(args.batch_size),
                    "--mlp-hidden", *(str(x) for x in args.mlp_hidden),
                    "--cnn-latent", str(args.cnn_latent),
                    "--adaptation-mode", args.adaptation_mode,
                    "--ridge-alpha", str(args.ridge_alpha),
                    "--single-fold-subject", target,
                ]
                subprocess.run(cmd, check=True)
                fold_res = load_fold_checkpoint(ckpt_path)

            fold_results.append(fold_res)

        summary = LosoSummaryResult(
            model_name=fold_results[0].model_name,
            folds=tuple(fold_results),
        )
        print("\n" + summary.format_summary())
        summaries.append(summary)
        print(f"Tempo total ({model_key}): {time.perf_counter() - t0:.1f}s")

    export_results(summaries, args.out_dir)


if __name__ == "__main__":
    main()
