"""
scripts/parse_hls_reports.py
----------------------------
Extrator automático dos relatórios XML do Vitis/Vivado HLS (`*_csynth.xml`).

Varre `<build-dir>/prj_<modelo>/sol_<placa>/syn/report/*_csynth.xml` e consolida
as métricas exigidas de hardware em `hls_fpga_comparison.csv` e `.md`:
  - LUTs, FFs, DSPs e BRAM_18K (absoluto e % disponível no dispositivo)
  - Frequência estimada (MHz), Latência (ciclos e µs) e Throughput (inf/s)
  - Diagnóstico `fits_device` (`YES` vs. `OVERFLOW (...)`) para FPGAs menores.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import xml.etree.ElementTree as ET


def _find_text(root: ET.Element, paths: list[str], default: str | None = None) -> str | None:
    """Retorna o primeiro texto não vazio encontrado entre os XPaths candidatos."""
    for p in paths:
        node = root.find(p)
        if node is not None and node.text is not None and node.text.strip():
            return node.text.strip()
    return default


def _parse_int(root: ET.Element, paths: list[str], default: int = 0) -> int:
    val = _find_text(root, paths)
    if val is None or val in {"undef", "?", "-"}:
        return default
    return int(float(val))


def _parse_float(root: ET.Element, paths: list[str], default: float = 0.0) -> float:
    val = _find_text(root, paths)
    if val is None or val in {"undef", "?", "-"}:
        return default
    return float(val)


def parse_csynth_xml(xml_path: Path, model: str, board: str) -> dict[str, object]:
    """Extrai métricas de timing, latência e área de um relatório `*_csynth.xml`."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    part = _find_text(root, [".//UserAssignments/Part"], default="unknown") or "unknown"
    target_clk_ns = _parse_float(root, [".//UserAssignments/TargetClockPeriod"], default=10.0)
    est_clk_ns = _parse_float(
        root,
        [".//PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod"],
        default=target_clk_ns,
    )
    if est_clk_ns <= 0.0:
        est_clk_ns = target_clk_ns

    lat_cycles = _parse_int(
        root,
        [
            ".//PerformanceEstimates/SummaryOfOverallLatency/Average-caseLatency",
            ".//PerformanceEstimates/SummaryOfOverallLatency/Worst-caseLatency",
        ],
        default=0,
    )
    interval_cycles = _parse_int(
        root,
        [".//PerformanceEstimates/SummaryOfOverallLatency/Interval-max"],
        default=0,
    )
    if interval_cycles <= 0:
        interval_cycles = lat_cycles

    # Recursos usados
    lut = _parse_int(root, [".//AreaEstimates/Resources/LUT"])
    ff = _parse_int(root, [".//AreaEstimates/Resources/FF"])
    dsp = _parse_int(
        root,
        [".//AreaEstimates/Resources/DSP", ".//AreaEstimates/Resources/DSP48E"],
    )
    bram = _parse_int(root, [".//AreaEstimates/Resources/BRAM_18K"])

    # Recursos disponíveis no chip
    avail_lut = _parse_int(root, [".//AreaEstimates/AvailableResources/LUT"])
    avail_ff = _parse_int(root, [".//AreaEstimates/AvailableResources/FF"])
    avail_dsp = _parse_int(
        root,
        [
            ".//AreaEstimates/AvailableResources/DSP",
            ".//AreaEstimates/AvailableResources/DSP48E",
        ],
    )
    avail_bram = _parse_int(root, [".//AreaEstimates/AvailableResources/BRAM_18K"])

    def _pct(used: int, avail: int) -> float:
        return (100.0 * used / avail) if avail > 0 else 0.0

    lut_pct = _pct(lut, avail_lut)
    ff_pct = _pct(ff, avail_ff)
    dsp_pct = _pct(dsp, avail_dsp)
    bram_pct = _pct(bram, avail_bram)

    overflows = [
        tag
        for tag, pct in (("LUT", lut_pct), ("FF", ff_pct), ("DSP", dsp_pct), ("BRAM", bram_pct))
        if pct > 100.0
    ]
    fits_device = f"OVERFLOW ({'/'.join(overflows)})" if overflows else "YES"

    fmax_mhz = 1000.0 / est_clk_ns if est_clk_ns > 0.0 else 0.0
    latency_us = (lat_cycles * est_clk_ns) / 1000.0
    throughput_inf_s = (
        1e9 / (interval_cycles * est_clk_ns) if (interval_cycles > 0 and est_clk_ns > 0.0) else 0.0
    )

    return {
        "model": model,
        "board": board,
        "part": part,
        "target_clock_ns": round(target_clk_ns, 3),
        "est_clock_ns": round(est_clk_ns, 3),
        "fmax_mhz": round(fmax_mhz, 2),
        "latency_cycles": lat_cycles,
        "interval_cycles": interval_cycles,
        "latency_us": round(latency_us, 3),
        "throughput_inf_s": round(throughput_inf_s, 1),
        "lut": lut,
        "avail_lut": avail_lut,
        "lut_pct": round(lut_pct, 2),
        "ff": ff,
        "avail_ff": avail_ff,
        "ff_pct": round(ff_pct, 2),
        "dsp": dsp,
        "avail_dsp": avail_dsp,
        "dsp_pct": round(dsp_pct, 2),
        "bram_18k": bram,
        "avail_bram_18k": avail_bram,
        "bram_pct": round(bram_pct, 2),
        "fits_device": fits_device,
    }


def discover_and_parse(hls_build_dir: Path) -> list[dict[str, object]]:
    """Varre `<hls_build_dir>/prj_*/sol_*/syn/report/*_csynth.xml` ordenado por modelo e placa."""
    rows: list[dict[str, object]] = []
    if not hls_build_dir.exists():
        return rows

    xml_files = sorted(hls_build_dir.glob("prj_*/sol_*/syn/report/*_csynth.xml"))
    for xml_path in xml_files:
        # .../prj_<model>/sol_<board>/syn/report/<top>_csynth.xml
        sol_dir = xml_path.parents[2]
        prj_dir = xml_path.parents[3]
        model = prj_dir.name.removeprefix("prj_")
        board = sol_dir.name.removeprefix("sol_")
        rows.append(parse_csynth_xml(xml_path, model=model, board=board))

    rows.sort(key=lambda r: (str(r["model"]), str(r["board"])))
    return rows


def format_markdown_table(rows: list[dict[str, object]]) -> str:
    """Formata os resultados extraídos em tabela Markdown legível."""
    headers = [
        "Model",
        "Board",
        "Part",
        "Fmax (MHz)",
        "Latency (cyc / µs)",
        "Throughput (inf/s)",
        "LUT (%)",
        "FF (%)",
        "DSP (%)",
        "BRAM_18K (%)",
        "Fits?",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join([
                str(r["model"]),
                str(r["board"]),
                str(r["part"]),
                f"{float(r['fmax_mhz']):.2f}",  # type: ignore[arg-type]
                f"{r['latency_cycles']} / {float(r['latency_us']):.2f}",  # type: ignore[arg-type]
                f"{float(r['throughput_inf_s']):.1f}",  # type: ignore[arg-type]
                f"{r['lut']} ({float(r['lut_pct']):.1f}%)",  # type: ignore[arg-type]
                f"{r['ff']} ({float(r['ff_pct']):.1f}%)",  # type: ignore[arg-type]
                f"{r['dsp']} ({float(r['dsp_pct']):.1f}%)",  # type: ignore[arg-type]
                f"{r['bram_18k']} ({float(r['bram_pct']):.1f}%)",  # type: ignore[arg-type]
                str(r["fits_device"]),
            ])
            + " |"
        )
    return "\n".join(lines) + "\n"


def export_hls_comparison(rows: list[dict[str, object]], out_dir: Path) -> tuple[Path, Path]:
    """Salva `hls_fpga_comparison.csv` e `hls_fpga_comparison.md` em `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "hls_fpga_comparison.csv"
    md_path = out_dir / "hls_fpga_comparison.md"

    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")

    md_text = format_markdown_table(rows) if rows else "Nenhum relatório `*_csynth.xml` encontrado.\n"
    md_path.write_text(md_text, encoding="utf-8")
    return csv_path, md_path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Parser de relatórios *_csynth.xml do Vitis HLS")
    p.add_argument("--build-dir", type=Path, default=root / "hls" / "hls_build")
    p.add_argument("--out-dir", type=Path, default=root / "results" / "hls")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows = discover_and_parse(args.build_dir)
    if not rows:
        raise SystemExit(
            f"Nenhum relatório *_csynth.xml encontrado em {args.build_dir}. "
            "Execute `vitis_hls -f hls/run_synth_matrix.tcl` primeiro."
        )
    csv_path, md_path = export_hls_comparison(rows, args.out_dir)
    print(format_markdown_table(rows))
    print(f"Relatórios salvos em:\n  - {csv_path}\n  - {md_path}")


if __name__ == "__main__":
    main()
