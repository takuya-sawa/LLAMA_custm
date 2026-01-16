#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

# Prefer local gguf-py bundled with llama.cpp checkout
THIS_DIR = Path(__file__).resolve().parent
LLAMA_CPP_DIR = THIS_DIR.parent
GGUF_PY_DIR = LLAMA_CPP_DIR / "gguf-py"
if GGUF_PY_DIR.exists():
    sys.path.insert(0, str(GGUF_PY_DIR))

try:
    from gguf.gguf_reader import GGUFReader
except Exception as e:
    raise SystemExit(
        "Failed to import gguf-py. Expected to find it at "
        f"{GGUF_PY_DIR}. Original error: {e}"
    )


@dataclass(frozen=True)
class TensorStats:
    shape: Tuple[int, ...]
    dtype: str
    n: int
    nnz: int
    frac_zero: float
    min: float
    max: float
    mean: float
    std: float
    abs_mean: float
    abs_max: float
    l2: float


def _to_float32(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.float32:
        return a
    if a.dtype == np.float16:
        return a.astype(np.float32)
    if a.dtype == np.float64:
        return a.astype(np.float32)
    # GGUF might store tensors as int types for some reason; convert anyway.
    return a.astype(np.float32)


def compute_stats(a: np.ndarray) -> TensorStats:
    a = np.asarray(a)
    shape = tuple(int(x) for x in a.shape)
    dtype = str(a.dtype)
    af = _to_float32(a).reshape(-1)

    n = int(af.size)
    if n == 0:
        return TensorStats(
            shape=shape,
            dtype=dtype,
            n=0,
            nnz=0,
            frac_zero=1.0,
            min=float("nan"),
            max=float("nan"),
            mean=float("nan"),
            std=float("nan"),
            abs_mean=float("nan"),
            abs_max=float("nan"),
            l2=float("nan"),
        )

    nnz = int(np.count_nonzero(af))
    frac_zero = float((n - nnz) / n)

    mn = float(np.min(af))
    mx = float(np.max(af))
    mean = float(np.mean(af))
    std = float(np.std(af))
    abs_mean = float(np.mean(np.abs(af)))
    abs_max = float(np.max(np.abs(af)))
    l2 = float(np.linalg.norm(af))

    return TensorStats(
        shape=shape,
        dtype=dtype,
        n=n,
        nnz=nnz,
        frac_zero=frac_zero,
        min=mn,
        max=mx,
        mean=mean,
        std=std,
        abs_mean=abs_mean,
        abs_max=abs_max,
        l2=l2,
    )


def read_gguf_lora_pairs(path: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """Returns { base_name: {"A": ndarray, "B": ndarray} } for all pairs found."""
    reader = GGUFReader(str(path), mode="r")

    pairs: Dict[str, Dict[str, np.ndarray]] = {}

    for t in reader.tensors:
        name = t.name
        # adapter convention in llama.cpp: <base>.lora_a / <base>.lora_b
        if name.endswith(".lora_a"):
            base = name[: -len(".lora_a")]
            pairs.setdefault(base, {})["A"] = np.array(t.data)
        elif name.endswith(".lora_b"):
            base = name[: -len(".lora_b")]
            pairs.setdefault(base, {})["B"] = np.array(t.data)

    # filter incomplete
    pairs = {k: v for k, v in pairs.items() if "A" in v and "B" in v}
    return pairs


_BIN_HEADER_STRUCT = struct.Struct(
    "<"  # little-endian
    "I"  # magic
    "I"  # version
    "32s"  # architecture
    "I"  # n_layer
    "I"  # d_model
    "I"  # vocab_size
    "I"  # rank
    "f"  # alpha
    "16s"  # layout
    "16s"  # dtype
    "I"  # has_lm_head
    "I"  # has_layers
    "8I"  # reserved
)


@dataclass(frozen=True)
class BinHeader:
    magic: int
    version: int
    architecture: str
    n_layer: int
    d_model: int
    vocab_size: int
    rank: int
    alpha: float
    layout: str
    dtype: str
    has_lm_head: int
    has_layers: int


def _cstr(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def read_lora_train_bin(path: Path) -> Tuple[BinHeader, Dict[str, Dict[str, np.ndarray]]]:
    """Parse lora-train's .bin format and return (header, pairs).

    Currently supports head-only payload (has_layers=0) and v2 head+layers (has_layers=1)
    but for stats we always at least return the head weights as base 'output.weight'.
    """
    data = path.read_bytes()
    if len(data) < _BIN_HEADER_STRUCT.size:
        raise ValueError(f"File too small: {len(data)} bytes")

    (
        magic,
        version,
        arch,
        n_layer,
        d_model,
        vocab_size,
        rank,
        alpha,
        layout,
        dtype,
        has_lm_head,
        has_layers,
        *reserved,
    ) = _BIN_HEADER_STRUCT.unpack_from(data, 0)

    header = BinHeader(
        magic=magic,
        version=version,
        architecture=_cstr(arch),
        n_layer=int(n_layer),
        d_model=int(d_model),
        vocab_size=int(vocab_size),
        rank=int(rank),
        alpha=float(alpha),
        layout=_cstr(layout),
        dtype=_cstr(dtype),
        has_lm_head=int(has_lm_head),
        has_layers=int(has_layers),
    )

    # Validate magic: stored as 0x4C4F5241 ('LORA') but in little endian bytes look like 'AROL'
    if header.magic != 0x4C4F5241:
        raise ValueError(f"Invalid magic: 0x{header.magic:08X} (expected 0x4C4F5241)")
    if header.layout != "row-major":
        raise ValueError(f"Unsupported layout: {header.layout}")
    if header.dtype not in ("float32", "f32", "float"):
        raise ValueError(f"Unsupported dtype: {header.dtype}")

    off = _BIN_HEADER_STRUCT.size

    # Head LoRA: A is (rank, d_model), B is (vocab, rank)
    size_A = header.rank * header.d_model
    size_B = header.vocab_size * header.rank

    bytes_A = size_A * 4
    bytes_B = size_B * 4

    end_A = off + bytes_A
    end_B = end_A + bytes_B

    if len(data) < end_B:
        raise ValueError(
            f"Payload too small for head weights: need {end_B} bytes, got {len(data)}"
        )

    A = np.frombuffer(data, dtype=np.float32, count=size_A, offset=off).reshape(
        (header.rank, header.d_model)
    )
    B = np.frombuffer(data, dtype=np.float32, count=size_B, offset=end_A).reshape(
        (header.vocab_size, header.rank)
    )

    pairs: Dict[str, Dict[str, np.ndarray]] = {
        # lora-train applies this to lm_head / output projection; naming aligned with GGUF base tensor name.
        "output.weight": {"A": A.copy(), "B": B.copy()},
    }

    # If has_layers=1, the file also stores per-layer q/k/v/o A/B blocks.
    # We parse them into keys like 'blk.{i}.attn_q.weight' etc for per-layer stats.
    if header.version >= 2 and header.has_layers:
        off_layers = end_B
        per_mat = header.rank * header.d_model + header.d_model * header.rank
        per_layer = 4 * per_mat
        total_floats = header.n_layer * per_layer
        total_bytes = total_floats * 4
        if len(data) < off_layers + total_bytes:
            raise ValueError(
                f"Payload too small for layer weights: need {off_layers + total_bytes} bytes, got {len(data)}"
            )

        def read_mat(offset: int, n: int) -> Tuple[np.ndarray, int]:
            arr = np.frombuffer(data, dtype=np.float32, count=n, offset=offset)
            return arr.copy(), offset + n * 4

        cur = off_layers
        for layer in range(header.n_layer):
            # Order in file: A_q,B_q,A_k,B_k,A_v,B_v,A_o,B_o
            for proj in ("q", "k", "v", "o"):
                A_flat, cur = read_mat(cur, header.rank * header.d_model)
                B_flat, cur = read_mat(cur, header.d_model * header.rank)
                A_m = A_flat.reshape((header.rank, header.d_model))
                B_m = B_flat.reshape((header.d_model, header.rank))
                base = f"blk.{layer}.attn_{proj}.weight"
                pairs[base] = {"A": A_m, "B": B_m}

    return header, pairs


def summarize_pairs(pairs: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "num_pairs": int(len(pairs)),
        "pairs": {},
    }
    for base_name, ab in sorted(pairs.items()):
        A = ab["A"]
        B = ab["B"]
        out["pairs"][base_name] = {
            "A": compute_stats(A).__dict__,
            "B": compute_stats(B).__dict__,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Compare LoRA adapter stats between llama-finetune GGUF and lora-train BIN."
    )
    ap.add_argument("--gguf", type=Path, help="Path to LoRA adapter .gguf")
    ap.add_argument("--bin", type=Path, help="Path to LoRA adapter .bin (lora-train format)")
    ap.add_argument("--json", type=Path, default=None, help="Write full stats JSON to this file")
    ap.add_argument("--top", type=int, default=10, help="How many pairs to print")
    args = ap.parse_args()

    report: Dict[str, Any] = {}

    if args.gguf:
        gguf_pairs = read_gguf_lora_pairs(args.gguf)
        report["gguf"] = {
            "path": str(args.gguf),
            "size_bytes": args.gguf.stat().st_size,
            "summary": summarize_pairs(gguf_pairs),
        }

    if args.bin:
        header, bin_pairs = read_lora_train_bin(args.bin)
        report["bin"] = {
            "path": str(args.bin),
            "size_bytes": args.bin.stat().st_size,
            "header": header.__dict__,
            "summary": summarize_pairs(bin_pairs),
        }

    # Console-friendly quick view
    def quick_print(kind: str, summary: Dict[str, Any]) -> None:
        print(f"== {kind} ==")
        print(f"pairs: {summary['num_pairs']}")
        shown = 0
        for base, v in summary["pairs"].items():
            if shown >= args.top:
                break
            A = v["A"]
            B = v["B"]
            print(
                f"- {base}: A shape={tuple(A['shape'])} nnz={A['nnz']}/{A['n']} abs_mean={A['abs_mean']:.3e} abs_max={A['abs_max']:.3e} | "
                f"B shape={tuple(B['shape'])} nnz={B['nnz']}/{B['n']} abs_mean={B['abs_mean']:.3e} abs_max={B['abs_max']:.3e}"
            )
            shown += 1

    if "gguf" in report:
        quick_print("GGUF", report["gguf"]["summary"])
    if "bin" in report:
        quick_print("BIN", report["bin"]["summary"])

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote JSON: {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
