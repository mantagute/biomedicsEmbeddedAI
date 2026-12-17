#!/usr/bin/env python3
"""
Benchmark End-to-End 100% em Hardware FPGA na Zybo Z7-20 (PYNQ 3.0.1).

Executa o acelerador unificado `mld_e2e_ridge` diretamente sobre janelas
brutas de HD-sEMG (308 x 128 floats = 157.696 bytes) via DDR + S_AXI_HP0:
  DDR (pynq.allocate) -> [PL: MLD-BFM 96 (Jacobi 4x4) -> Ridge-Temporal] -> 5 DoFs

Compatível com Python 3.10 + NumPy 1.21.5 (imagem padrão PYNQ 3.0.1 Belfast).
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

WIN_SAMPLES = 308
N_CHANNELS = 128
N_DOFS = 5
FS_HZ = 2052.52
OUT_WIDTH = 16
OUT_FRAC = 8  # ap_fixed<16, 8>


def decode_ap_fixed(raw_val: int, width: int, frac_bits: int) -> float:
    """Decodifica palavra two's complement de `width` bits para float."""
    mask = (1 << width) - 1
    v = raw_val & mask
    if v & (1 << (width - 1)):
        v -= 1 << width
    return float(v) / float(1 << frac_bits)


def _extract_define_int(text: str, suffix: str, default: int | None = None) -> int:
    pattern = re.compile(
        rf"^\s*#define\s+\w*{re.escape(suffix)}\s+(0x[0-9a-fA-F]+|\d+)\b",
        re.MULTILINE,
    )
    match = pattern.search(text)
    if not match:
        if default is not None:
            return default
        raise ValueError(f"Macro '*{suffix}' nao encontrada no header _hw.h.")
    return int(match.group(1), 0)


def parse_e2e_hw_header(hw_path: Path) -> Dict[str, int]:
    """Extrai offsets de registradores AXI-Lite para kernel com m_axi em `*_hw.h`."""
    text = hw_path.read_text(encoding="utf-8", errors="ignore")
    return {
        "ap_ctrl": _extract_define_int(text, "CTRL_ADDR_AP_CTRL", default=0x00),
        "emg_addr": _extract_define_int(text, "CTRL_ADDR_EMG_WINDOW_DATA"),
        "emg_bits": _extract_define_int(text, "CTRL_BITS_EMG_WINDOW_DATA", default=64),
        "reset_state": _extract_define_int(text, "CTRL_ADDR_RESET_STATE_DATA"),
        "y_angles_base": _extract_define_int(text, "CTRL_ADDR_Y_ANGLES_BASE"),
        "y_angles_high": _extract_define_int(text, "CTRL_ADDR_Y_ANGLES_HIGH"),
        "y_angles_width": _extract_define_int(text, "CTRL_WIDTH_Y_ANGLES"),
        "y_angles_depth": _extract_define_int(text, "CTRL_DEPTH_Y_ANGLES"),
    }


def make_synthetic_emg_window() -> np.ndarray:
    """Mesma janela determinística (308, 128) validada no `tb_mld_e2e_ridge.cpp`."""
    t = np.arange(WIN_SAMPLES, dtype=np.float32)[:, None]
    c = np.arange(N_CHANNELS, dtype=np.float32)[None, :]
    f = 60.0 + (c % 8.0) * 15.0
    return (50.0 * np.sin((2.0 * np.pi) * f * t / np.float32(FS_HZ) + 0.1 * c)).astype(np.float32)


def _element_byte_stride(width: int, base: int, high: int, depth: int) -> int:
    stride = 1 if width <= 8 else (2 if width <= 16 else 4)
    if (high - base + 1) < depth * stride:
        raise ValueError("Espaco AXI-Lite insuficiente para Y_ANGLES.")
    return stride


def _read_axi_array(mmio: object, base: int, stride: int, depth: int, width: int) -> List[int]:
    mask = (1 << width) - 1
    out: List[int] = []
    if stride == 2:
        for i in range(0, depth, 2):
            w = mmio.read(base + 2 * i)
            out.append(w & mask)
            if i + 1 < depth:
                out.append((w >> 16) & mask)
    elif stride == 4:
        for i in range(depth):
            out.append(mmio.read(base + 4 * i) & mask)
    else:
        for i in range(0, depth, 4):
            w = mmio.read(base + i)
            for lane in range(4):
                if i + lane < depth:
                    out.append((w >> (8 * lane)) & mask)
    return out


def _resolve_hls_ip(ol: object, top_fn: str):
    ip_dict = getattr(ol, "ip_dict", {})
    if top_fn in ip_dict:
        return getattr(ol, top_fn)
    for name in ip_dict:
        if top_fn in name:
            return getattr(ol, name)
    available = ", ".join(sorted(ip_dict.keys()))
    raise KeyError(f"IP '{top_fn}' nao encontrado no overlay. Disponiveis: [{available}]")


def _stats_us(ns_list: List[int]) -> Tuple[float, float, float]:
    arr = np.asarray(ns_list, dtype=np.float64) / 1e3
    return float(np.mean(arr)), float(np.percentile(arr, 95)), float(np.max(arr))


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark End-to-End PL (Zybo Z7-20 PYNQ 3.0.1)")
    p.add_argument("--overlay-dir", type=Path, default=Path("mld_e2e_ridge"))
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    hw_path = args.overlay_dir / "mld_e2e_ridge_hw.h"
    reg = parse_e2e_hw_header(hw_path) if hw_path.is_file() else None

    if args.dry_run:
        print(f"[DRY-RUN] Header _hw.h: {hw_path} ({'encontrado' if reg else 'ausente'})")
        if reg:
            print(f"[DRY-RUN] Registradores: {reg}")
        return 0

    if reg is None:
        raise FileNotFoundError(f"Header nao encontrado: {hw_path}")

    bit_path = args.overlay_dir / "mld_e2e_ridge.bit"
    if not bit_path.is_file():
        raise FileNotFoundError(f"Bitstream nao encontrado: {bit_path}")

    out_stride = _element_byte_stride(
        reg["y_angles_width"], reg["y_angles_base"], reg["y_angles_high"], reg["y_angles_depth"]
    )

    from pynq import Overlay, allocate  # type: ignore

    print(f"Carregando overlay E2E: {bit_path}")
    ol = Overlay(str(bit_path))
    ip = _resolve_hls_ip(ol, "mld_e2e_ridge_infer")
    mmio = ip.mmio

    # Buffer DMA contíguo na DDR compartilhada com S_AXI_HP0
    emg_buf = allocate(shape=(WIN_SAMPLES, N_CHANNELS), dtype=np.float32)
    emg_src = make_synthetic_emg_window()
    np.copyto(emg_buf, emg_src)
    emg_buf.flush()

    phys_addr = int(emg_buf.physical_address)
    emg_lo = phys_addr & 0xFFFFFFFF
    emg_hi = (phys_addr >> 32) & 0xFFFFFFFF

    t_flush_ns: List[int] = []
    t_pl_ns: List[int] = []
    t_read_ns: List[int] = []
    t_total_ns: List[int] = []
    last_angles: List[float] = [0.0] * N_DOFS

    total_runs = args.warmup + args.iters
    for step in range(total_runs):
        t0 = time.perf_counter_ns()
        np.copyto(emg_buf, emg_src)
        emg_buf.flush()
        t1 = time.perf_counter_ns()

        mmio.write(reg["emg_addr"], emg_lo)
        if reg["emg_bits"] >= 64:
            mmio.write(reg["emg_addr"] + 4, emg_hi)
        mmio.write(reg["reset_state"], 1 if step == 0 else 0)
        mmio.write(reg["ap_ctrl"], 0x01)
        while (mmio.read(reg["ap_ctrl"]) & 0x02) == 0:
            pass
        t2 = time.perf_counter_ns()

        raw_out = _read_axi_array(mmio, reg["y_angles_base"], out_stride, N_DOFS, OUT_WIDTH)
        last_angles = [decode_ap_fixed(v, OUT_WIDTH, OUT_FRAC) for v in raw_out]
        t3 = time.perf_counter_ns()

        if step >= args.warmup:
            t_flush_ns.append(t1 - t0)
            t_pl_ns.append(t2 - t1)
            t_read_ns.append(t3 - t2)
            t_total_ns.append(t3 - t0)

    emg_buf.freebuffer()

    f_m, f_p95, f_max = _stats_us(t_flush_ns)
    p_m, p_p95, p_max = _stats_us(t_pl_ns)
    r_m, r_p95, r_max = _stats_us(t_read_ns)
    e_m, e_p95, e_max = _stats_us(t_total_ns)

    print("=" * 70)
    print("PYNQ Hardware End-to-End: mld_e2e_ridge (EMG 308x128 -> MLD-BFM -> 5 DoFs)")
    print(f"Warmup: {args.warmup} | Iteracoes medidas: {args.iters}")
    print(f"DMA Copy+Flush PS->DDR (us): mean={f_m:7.2f} | p95={f_p95:7.2f} | max={f_max:7.2f}")
    print(f"PL E2E (Extract+Infer) (us): mean={p_m:7.2f} | p95={p_p95:7.2f} | max={p_max:7.2f}")
    print(f"MMIO Read (5 DoFs)     (us): mean={r_m:7.2f} | p95={r_p95:7.2f} | max={r_max:7.2f}")
    print(f"TOTAL Ponta a Ponta    (us): mean={e_m:7.2f} ({e_m/1e3:.3f} ms) | p95={e_p95:7.2f} | max={e_max:7.2f}")
    print(f"Throughput Real Ponta a Ponta: {1e6 / e_m:,.1f} Hz | PL pura: {1e6 / p_m:,.1f} Hz")
    print("Ultimos 5 DoFs (deg):", [round(v, 4) for v in last_angles])
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
