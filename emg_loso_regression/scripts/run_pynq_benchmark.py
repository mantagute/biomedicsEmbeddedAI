#!/usr/bin/env python3
"""
Benchmark e validação bit-accurate na Zybo Z7-20 (PYNQ 3.0.1).

Carrega o overlay Vivado (.bit + .hwh) e usa o mapa de registradores (_hw.h)
para executar a sequência golden do Vitis HLS diretamente no hardware FPGA
via AXI4-Lite MMIO.

Exemplos:
  # Teste local de parsing (Mac/Windows, sem placa):
  python3 scripts/run_pynq_benchmark.py --model biomlp_temporal \
      --golden-header hls/biomlp_golden.h --dry-run

  # Execução real na Zybo Z7-20 (PYNQ 3.0.1):
  sudo python3 run_pynq_benchmark.py --model biomlp_temporal \
      --overlay-dir . --golden-header biomlp_golden.h --repeat 10
"""

from __future__ import annotations

import argparse
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

MODEL_SPECS: Dict[str, Dict[str, int | str]] = {
    "biomlp_temporal": {
        "top_fn": "biomlp_temporal_infer",
        "in_width": 24,
        "in_frac": 12,
        "out_width": 18,
        "out_frac": 10,  # ap_fixed<18, 8>
        "n_flat": 384,
        "n_dofs": 5,
    },
    "ridge_temporal": {
        "top_fn": "ridge_temporal_infer",
        "in_width": 24,
        "in_frac": 12,
        "out_width": 16,
        "out_frac": 8,  # ap_fixed<16, 8>
        "n_flat": 384,
        "n_dofs": 5,
    },
    "mld_biomlp_temporal": {
        "top_fn": "mld_biomlp_temporal_infer",
        "in_width": 24,
        "in_frac": 12,
        "out_width": 18,
        "out_frac": 10,  # ap_fixed<18, 8>
        "n_flat": 96,
        "n_dofs": 5,
    },
    "mld_ridge_temporal": {
        "top_fn": "mld_ridge_temporal_infer",
        "in_width": 24,
        "in_frac": 12,
        "out_width": 16,
        "out_frac": 8,  # ap_fixed<16, 8>
        "n_flat": 96,
        "n_dofs": 5,
    },
}


def encode_ap_fixed(val: float, width: int, frac_bits: int) -> int:
    """Codifica float em ap_fixed<W, I, AP_RND_INF, AP_SAT> (two's complement)."""
    scaled = val * (1 << frac_bits)
    if scaled >= 0.0:
        q = math.floor(scaled + 0.5)
    else:
        q = math.ceil(scaled - 0.5)
    min_int = -(1 << (width - 1))
    max_int = (1 << (width - 1)) - 1
    if q < min_int:
        q = min_int
    elif q > max_int:
        q = max_int
    return q & ((1 << width) - 1)


def decode_ap_fixed(raw_val: int, width: int, frac_bits: int) -> float:
    """Decodifica palavra two's complement de `width` bits para float."""
    mask = (1 << width) - 1
    v = raw_val & mask
    sign_bit = 1 << (width - 1)
    if v & sign_bit:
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


def parse_hw_header(hw_path: Path) -> Dict[str, int]:
    """Extrai offsets e dimensões do mapa de registradores AXI-Lite (`*_hw.h`)."""
    text = hw_path.read_text(encoding="utf-8", errors="ignore")
    reg_map = {
        "ap_ctrl": _extract_define_int(text, "CTRL_ADDR_AP_CTRL", default=0x00),
        "reset_state": _extract_define_int(text, "CTRL_ADDR_RESET_STATE_DATA"),
        "x_raw_base": _extract_define_int(text, "CTRL_ADDR_X_RAW_BASE"),
        "x_raw_high": _extract_define_int(text, "CTRL_ADDR_X_RAW_HIGH"),
        "x_raw_width": _extract_define_int(text, "CTRL_WIDTH_X_RAW"),
        "x_raw_depth": _extract_define_int(text, "CTRL_DEPTH_X_RAW"),
        "y_angles_base": _extract_define_int(text, "CTRL_ADDR_Y_ANGLES_BASE"),
        "y_angles_high": _extract_define_int(text, "CTRL_ADDR_Y_ANGLES_HIGH"),
        "y_angles_width": _extract_define_int(text, "CTRL_WIDTH_Y_ANGLES"),
        "y_angles_depth": _extract_define_int(text, "CTRL_DEPTH_Y_ANGLES"),
    }
    return reg_map


def _parse_c_2d_array(text: str, name: str) -> np.ndarray:
    pattern = re.compile(
        rf"\b{re.escape(name)}\s*\[\s*(\d+)\s*\]\s*\[\s*(\d+)\s*\]\s*=\s*\{{(.*?)\}}\s*;",
        re.DOTALL,
    )
    match = pattern.search(text)
    if not match:
        raise ValueError(f"Array '{name}[][]' nao encontrado no header golden.")
    rows = int(match.group(1))
    cols = int(match.group(2))
    body = match.group(3)
    nums = [
        float(tok[:-1] if tok.endswith(("f", "F")) else tok)
        for tok in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?[fF]?", body)
    ]
    expected = rows * cols
    if len(nums) != expected:
        raise ValueError(
            f"Array '{name}' esperava {expected} valores ({rows}x{cols}), encontrou {len(nums)}."
        )
    return np.asarray(nums, dtype=np.float64).reshape(rows, cols)


def parse_golden_header(header_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Lê GOLDEN_X_RAW[N][384] e GOLDEN_Y_REF[N][5] de um header C++."""
    text = header_path.read_text(encoding="utf-8", errors="ignore")
    x_raw = _parse_c_2d_array(text, "GOLDEN_X_RAW")
    y_ref = _parse_c_2d_array(text, "GOLDEN_Y_REF")
    return x_raw, y_ref


def _element_byte_stride(width: int, base: int, high: int, depth: int) -> int:
    if width <= 8:
        stride = 1
    elif width <= 16:
        stride = 2
    elif width <= 32:
        stride = 4
    else:
        raise ValueError(f"Largura AXI-Lite nao suportada: {width} bits")

    span = high - base + 1
    if span < depth * stride:
        raise ValueError(
            f"Espaco AXI-Lite insuficiente: span={span} bytes < depth*stride={depth * stride}."
        )
    return stride


def write_axi_array(
    mmio: object, base: int, stride: int, values: List[int] | np.ndarray
) -> None:
    """Escreve vetor em ap_memory AXI4-Lite usando slice vetorizado quando possível."""
    mmio_arr = getattr(mmio, "array", None)
    if stride == 4 and mmio_arr is not None:
        w0 = base >> 2
        mmio_arr[w0 : w0 + len(values)] = values
        return

    if stride == 4:
        for i, val in enumerate(values):
            mmio.write(base + 4 * i, int(val))
    elif stride == 2:
        n = len(values)
        for i in range(0, n, 2):
            addr = base + 2 * i  # sempre alinhado em 4 bytes
            lo = int(values[i]) & 0xFFFF
            if i + 1 < n:
                hi = int(values[i + 1]) & 0xFFFF
            else:
                hi = (mmio.read(addr) >> 16) & 0xFFFF
            mmio.write(addr, (hi << 16) | lo)
    else:
        n = len(values)
        for i in range(0, n, 4):
            addr = base + i
            cur = mmio.read(addr) if (i + 4 > n) else 0
            word = 0
            for lane in range(4):
                byte_val = (int(values[i + lane]) & 0xFF) if (i + lane < n) else ((cur >> (8 * lane)) & 0xFF)
                word |= byte_val << (8 * lane)
            mmio.write(addr, word)


def read_axi_array(mmio: object, base: int, stride: int, depth: int, width: int) -> List[int]:
    """Lê vetor de ap_memory AXI4-Lite respeitando packing de 16/32 bits."""
    mask = (1 << width) - 1
    mmio_arr = getattr(mmio, "array", None)
    out: List[int] = []
    if stride == 4 and mmio_arr is not None:
        w0 = base >> 2
        words = mmio_arr[w0 : w0 + depth]
        return [int(w) & mask for w in words]
    if stride == 2 and mmio_arr is not None:
        w0 = base >> 2
        n_words = (depth + 1) // 2
        words = mmio_arr[w0 : w0 + n_words]
        for idx, word in enumerate(words):
            w_int = int(word)
            out.append(w_int & mask)
            if (2 * idx + 1) < depth:
                out.append((w_int >> 16) & mask)
        return out

    if stride == 4:
        for i in range(depth):
            out.append(mmio.read(base + 4 * i) & mask)
    elif stride == 2:
        for i in range(0, depth, 2):
            word = mmio.read(base + 2 * i)
            out.append(word & mask)
            if i + 1 < depth:
                out.append((word >> 16) & mask)
    else:
        for i in range(0, depth, 4):
            word = mmio.read(base + i)
            for lane in range(4):
                if i + lane < depth:
                    out.append((word >> (8 * lane)) & mask)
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


def _summarize_us(samples_ns: List[int]) -> Tuple[float, float, float]:
    arr = np.asarray(samples_ns, dtype=np.float64) / 1e3
    return float(np.mean(arr)), float(np.percentile(arr, 95)), float(np.max(arr))


def run_benchmark(args: argparse.Namespace) -> int:
    spec = MODEL_SPECS[args.model]
    overlay_dir = Path(args.overlay_dir)
    golden_path = Path(args.golden_header)

    if not golden_path.is_file():
        raise FileNotFoundError(f"Golden header nao encontrado: {golden_path}")

    x_raw, y_ref = parse_golden_header(golden_path)
    n_steps, n_flat = x_raw.shape
    n_dofs = y_ref.shape[1]
    if n_flat != int(spec["n_flat"]) or n_dofs != int(spec["n_dofs"]):
        raise ValueError(
            f"Dimensoes inesperadas no golden: X={x_raw.shape}, Y={y_ref.shape}."
        )

    hw_path = overlay_dir / f"{args.model}_hw.h"
    reg_map: Dict[str, int] | None = None
    if hw_path.is_file():
        reg_map = parse_hw_header(hw_path)
    elif not args.dry_run:
        raise FileNotFoundError(f"Header de registradores nao encontrado: {hw_path}")

    in_w = int(spec["in_width"])
    in_f = int(spec["in_frac"])
    out_w = int(spec["out_width"])
    out_f = int(spec["out_frac"])

    # Pré-codifica todas as amostras em ap_fixed<24, 12>
    x_encoded: List[List[int]] = [
        [encode_ap_fixed(float(v), in_w, in_f) for v in x_raw[t]]
        for t in range(n_steps)
    ]

    if args.dry_run:
        print(f"[DRY-RUN] Modelo: {args.model} ({spec['top_fn']})")
        print(f"[DRY-RUN] Golden lido com sucesso: X={x_raw.shape}, Y={y_ref.shape}")
        if reg_map is not None:
            in_stride = _element_byte_stride(
                reg_map["x_raw_width"],
                reg_map["x_raw_base"],
                reg_map["x_raw_high"],
                reg_map["x_raw_depth"],
            )
            out_stride = _element_byte_stride(
                reg_map["y_angles_width"],
                reg_map["y_angles_base"],
                reg_map["y_angles_high"],
                reg_map["y_angles_depth"],
            )
            print(
                f"[DRY-RUN] _hw.h OK: AP_CTRL=0x{reg_map['ap_ctrl']:02x}, "
                f"RESET=0x{reg_map['reset_state']:02x}, "
                f"X_RAW=0x{reg_map['x_raw_base']:04x}..0x{reg_map['x_raw_high']:04x} (stride={in_stride}B), "
                f"Y_ANGLES=0x{reg_map['y_angles_base']:04x}..0x{reg_map['y_angles_high']:04x} (stride={out_stride}B)"
            )
        else:
            print(f"[DRY-RUN] Aviso: {hw_path} ainda nao gerado; mapa AXI-Lite pulado.")

        # Testa round-trip de codificação/decodificação na amostra 0
        sample0_dec = [decode_ap_fixed(encode_ap_fixed(float(v), out_w, out_f), out_w, out_f) for v in y_ref[0]]
        max_q_err = float(np.max(np.abs(np.asarray(sample0_dec) - y_ref[0])))
        print(f"[DRY-RUN] Round-trip ap_fixed<{out_w},{out_w - out_f}> step 0 max diff: {max_q_err:.6f} deg")
        return 0

    assert reg_map is not None
    bit_path = overlay_dir / f"{args.model}.bit"
    hwh_path = overlay_dir / f"{args.model}.hwh"
    if not bit_path.is_file() or not hwh_path.is_file():
        raise FileNotFoundError(f"Overlay incompleto em '{overlay_dir}' (.bit ou .hwh ausente).")

    in_stride = _element_byte_stride(
        reg_map["x_raw_width"],
        reg_map["x_raw_base"],
        reg_map["x_raw_high"],
        reg_map["x_raw_depth"],
    )
    out_stride = _element_byte_stride(
        reg_map["y_angles_width"],
        reg_map["y_angles_base"],
        reg_map["y_angles_high"],
        reg_map["y_angles_depth"],
    )

    from pynq import Overlay  # import tardio para permitir --dry-run fora da placa

    print(f"Carregando overlay: {bit_path}")
    ol = Overlay(str(bit_path))
    ip = _resolve_hls_ip(ol, str(spec["top_fn"]))
    mmio = ip.mmio
    mmio_arr = getattr(mmio, "array", None)

    x_payload: List[List[int] | np.ndarray] = (
        [np.asarray(row, dtype=np.uint32) for row in x_encoded]
        if (in_stride == 4 and mmio_arr is not None)
        else x_encoded
    )

    ctrl_off = reg_map["ap_ctrl"]
    rst_off = reg_map["reset_state"]
    x_base = reg_map["x_raw_base"]
    y_base = reg_map["y_angles_base"]
    ctrl_idx = ctrl_off >> 2
    rst_idx = rst_off >> 2

    def run_single_pass() -> Tuple[np.ndarray, List[int], List[int], List[int], List[int]]:
        y_hw = np.zeros((n_steps, n_dofs), dtype=np.float64)
        write_ns: List[int] = []
        pl_ns: List[int] = []
        read_ns: List[int] = []
        e2e_ns: List[int] = []

        for t in range(n_steps):
            t_e2e_start = time.perf_counter_ns()
            write_axi_array(mmio, x_base, in_stride, x_payload[t])
            if mmio_arr is not None:
                mmio_arr[rst_idx] = 1 if t == 0 else 0
            else:
                mmio.write(rst_off, 1 if t == 0 else 0)

            t_pl_start = time.perf_counter_ns()
            if mmio_arr is not None:
                mmio_arr[ctrl_idx] = 0x01  # ap_start
                deadline = t_pl_start + 1_000_000_000  # timeout 1.0 s
                while (int(mmio_arr[ctrl_idx]) & 0x02) == 0:  # ap_done (bit 1)
                    if time.perf_counter_ns() > deadline:
                        raise TimeoutError(f"Timeout esperando ap_done no passo t={t}.")
            else:
                mmio.write(ctrl_off, 0x01)  # ap_start
                deadline = t_pl_start + 1_000_000_000  # timeout 1.0 s
                while (mmio.read(ctrl_off) & 0x02) == 0:  # ap_done (bit 1)
                    if time.perf_counter_ns() > deadline:
                        raise TimeoutError(f"Timeout esperando ap_done no passo t={t}.")
            t_pl_end = time.perf_counter_ns()

            raw_y = read_axi_array(mmio, y_base, out_stride, n_dofs, out_w)
            t_e2e_end = time.perf_counter_ns()

            for d in range(n_dofs):
                y_hw[t, d] = decode_ap_fixed(raw_y[d], out_w, out_f)
            write_ns.append(t_pl_start - t_e2e_start)
            pl_ns.append(t_pl_end - t_pl_start)
            read_ns.append(t_e2e_end - t_pl_end)
            e2e_ns.append(t_e2e_end - t_e2e_start)

        return y_hw, write_ns, pl_ns, read_ns, e2e_ns

    for _ in range(args.n_warmup):
        run_single_pass()

    all_write_ns: List[int] = []
    all_pl_ns: List[int] = []
    all_read_ns: List[int] = []
    all_e2e_ns: List[int] = []
    last_y_hw = np.zeros((n_steps, n_dofs), dtype=np.float64)
    for _ in range(args.repeat):
        last_y_hw, write_ns, pl_ns, read_ns, e2e_ns = run_single_pass()
        all_write_ns.extend(write_ns)
        all_pl_ns.extend(pl_ns)
        all_read_ns.extend(read_ns)
        all_e2e_ns.extend(e2e_ns)

    diff = last_y_hw - y_ref
    abs_err = np.abs(diff)
    max_abs_err = float(np.max(abs_err))
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    wr_mean, wr_p95, wr_max = _summarize_us(all_write_ns)
    pl_mean, pl_p95, pl_max = _summarize_us(all_pl_ns)
    rd_mean, rd_p95, rd_max = _summarize_us(all_read_ns)
    e2e_mean, e2e_p95, e2e_max = _summarize_us(all_e2e_ns)

    print("==================================================================")
    print(f"PYNQ Hardware Verification: {args.model} ({spec['top_fn']})")
    print(f"Passos: {n_steps} | Warmup: {args.n_warmup} | Repeticoes: {args.repeat}")
    print(f"Max Abs Error vs. Golden : {max_abs_err:.6f} deg")
    print(f"RMSE vs. Golden          : {rmse:.6f} deg")
    print(f"Latencia MMIO Write (us) : mean={wr_mean:.2f} | p95={wr_p95:.2f} | max={wr_max:.2f}")
    print(f"Latencia PL pura (us)    : mean={pl_mean:.2f} | p95={pl_p95:.2f} | max={pl_max:.2f}")
    print(f"Latencia MMIO Read (us)  : mean={rd_mean:.2f} | p95={rd_p95:.2f} | max={rd_max:.2f}")
    print(f"Latencia E2E+MMIO (us)   : mean={e2e_mean:.2f} | p95={e2e_p95:.2f} | max={e2e_max:.2f}")
    print("==================================================================")
    print("Ultimo passo (t=19) FPGA vs. Golden (deg):")
    print("  FPGA  :", np.round(last_y_hw[-1], 4).tolist())
    print("  Golden:", np.round(y_ref[-1], 4).tolist())
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark e validacao FPGA via PYNQ MMIO")
    p.add_argument(
        "--model",
        required=True,
        choices=sorted(MODEL_SPECS.keys()),
        help="Modelo HLS alvo",
    )
    p.add_argument(
        "--overlay-dir",
        default=".",
        help="Diretorio contendo <model>.bit, <model>.hwh e <model>_hw.h",
    )
    p.add_argument(
        "--golden-header",
        required=True,
        help="Caminho para biomlp_golden.h ou ridge_golden.h",
    )
    p.add_argument("--n-warmup", type=int, default=0, help="Passagens completas de warmup")
    p.add_argument("--repeat", type=int, default=1, help="Passagens completas medidas")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida parsing dos headers localmente sem carregar pynq.Overlay",
    )
    return p


if __name__ == "__main__":
    raise SystemExit(run_benchmark(build_arg_parser().parse_args()))
