"""
scripts/run_uda_and_calibration_study.py
----------------------------------------
CLI fina do Estudo 2: Adaptação de Domínio Não-Supervisionada (UDA via PS-Norm)
+ Curva de Eficiência de Calibração. Delega a lógica para `TemporalLosoController`.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

from emg_loso.controllers import eval_uda_fold_both_models, summarize_study_rows
from emg_loso.repositories import NpzSubjectCacheRepository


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
            u_rows, c_rows = eval_uda_fold_both_models(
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

    uda_sum = summarize_study_rows(all_uda, ("model", "norm"))
    cal_sum = summarize_study_rows(all_cal, ("model", "norm", "calib_frac"))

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
