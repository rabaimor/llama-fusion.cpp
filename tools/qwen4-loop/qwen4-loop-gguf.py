#!/usr/bin/env python3
"""qwen4-loop-gguf.py: sliderforthewin's Looped-Qwen4-35B-A3B sidecar to the GGUF qwen4-loop.patch loads.

qwen4-loop-gguf.py <bundle dir> <out.gguf> [--zero-gates | --test-gates]

<bundle dir> holds loop_adapter_mlx.safetensors and loop_adapter_mlx.json, the repo's sushi/default_t3,
sushi/default_t2, mlx/default_t3 or mlx/default_t2.  Pure Python, no package needed.
Written: the low-rank matrices in ggml's order (A as {in, rank}, B as {rank, out}), the norms as 1 + w,
the gates through tanh (the *_tanh keys where the bundle has them, its folded keys in a sushi bundle),
everything F32.
--zero-gates: every gate 0 and one_plus_dkappa 1, so each pass starts from the anchor again and the
  mixers do nothing: the looped model must then write exactly what the stock model writes.
--test-gates: gs 0.5, gm 1, gamma 1, one_plus_dkappa 1, so the low-rank paths dominate the output;
  for qwen4-loop-golden.py and test-qwen4-loop.cpp only.
"""
import hashlib
import json
import math
import os
import struct
import sys
from array import array

GGUF_U32, GGUF_F32, GGUF_BOOL, GGUF_STR, GGUF_ARR = 4, 6, 7, 8, 9
ALIGN = 32


def read_safetensors(path):
    """Every tensor as (shape, array('f')); BF16 widened to F32 exactly."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        base = 8 + n
        head.pop("__metadata__", None)
        out = {}
        for name, v in head.items():
            lo, hi = v["data_offsets"]
            f.seek(base + lo)
            raw = f.read(hi - lo)
            if v["dtype"] == "F32":
                a = array("f")
                a.frombytes(raw)
            elif v["dtype"] == "BF16":
                wide = bytearray(len(raw) * 2)
                wide[2::4] = raw[0::2]
                wide[3::4] = raw[1::2]
                a = array("f")
                a.frombytes(bytes(wide))
            else:
                raise SystemExit(f"{name}: dtype {v['dtype']} not handled")
            if sys.byteorder != "little":
                a.byteswap()
            out[name] = (v["shape"], a)
    return out


def transpose(shape, a):
    """Row-major [rows, cols] to row-major [cols, rows]."""
    rows, cols = shape
    out = array("f")
    for j in range(cols):
        out.extend(a[j::cols])
    return [cols, rows], out


def load_bundle(d, gates="real"):
    """The adapter's settings and its tensors as the patch reads them: name -> (ggml ne, array('f'))."""
    meta = json.load(open(os.path.join(d, "loop_adapter_mlx.json")))
    st_path = os.path.join(d, "loop_adapter_mlx.safetensors")
    st = read_safetensors(st_path)

    need = {"hc_count": 4, "hidden_size": 2048, "mixer_source": "core_exit", "s_hat_mode": "rms_match",
            "delta_rms_match": True}
    for k, v in need.items():
        if meta.get(k) != v:
            raise SystemExit(f"{k} is {meta.get(k)!r}, the patch handles {v!r} only")
    if float(meta.get("loop_cd_omega", 0.0)) != 0.0:
        raise SystemExit("LoopCD (loop_cd_omega other than 0) is not in the patch")
    if meta.get("has_dflash_bridges"):
        raise SystemExit("DFlash bridges are not in the patch")
    if any("lora" in k for k in st):
        raise SystemExit("this bundle carries LoRA tensors; the patch handles the zero-LoRA adapter only")

    passes, hc, n_embd = int(meta["num_passes"]), 4, 2048
    folded = bool(meta.get("sushi_compat"))
    t = {}

    def gate(name, kind):
        if name + "_tanh" in st:
            return st[name + "_tanh"][1]
        v = st[name][1]
        if folded:
            return v
        if kind == "opdk":
            return array("f", (1.0 + math.tanh(x - 1.0) for x in v))
        return array("f", (math.tanh(x) for x in v))

    def flat(name):
        shape, a = st[name]
        if shape != [hc, n_embd]:
            raise SystemExit(f"{name}: shape {shape}")
        return a

    def put(name, ne, a):
        t[name] = (ne, a)

    def matrix(name, src):
        shape, a = transpose(*st[src])
        put(name, [shape[1], shape[0]], a)

    matrix("loop.entry.a", "workspace_entry.entry_a_t")
    matrix("loop.entry.b", "workspace_entry.entry_b_t")
    put("loop.entry.norm_a", [n_embd, hc], array("f", (1.0 + x for x in flat("workspace_entry.norm_a.weight"))))
    put("loop.entry.norm_s", [n_embd, hc], array("f", (1.0 + x for x in flat("workspace_entry.norm_s.weight"))))
    mixers = [int(x) for x in meta["mixer_layers"]]
    for L in mixers:
        matrix(f"loop.mix{L}.a", f"mixer.{L}.mix_a_t")
        matrix(f"loop.mix{L}.b", f"mixer.{L}.mix_b_t")
        put(f"loop.mix{L}.norm", [n_embd, hc], array("f", (1.0 + x for x in flat(f"mixer.{L}.norm.weight"))))

    const = lambda c: array("f", [c]) * (hc * n_embd)
    for p in range(1, passes):
        e, mx = f"pass.{p}.workspace_entry", f"pass.{p}.mixer"
        if gates == "zero":
            gs, gm = const(0.0), const(0.0)
        elif gates == "test":
            gs, gm = const(0.5), const(1.0)
        else:
            gs, gm = st[f"{e}.gs_tanh"][1], gate(f"{e}.gm", "tanh")
        put(f"loop.p{p}.entry.gs", [n_embd, hc], gs)
        put(f"loop.p{p}.entry.gm", [n_embd, hc], gm)
        for L in mixers:
            if gates == "zero":
                g, o = const(0.0), const(1.0)
            elif gates == "test":
                g, o = const(1.0), const(1.0)
            else:
                g, o = gate(f"{mx}.{L}.gamma", "tanh"), gate(f"{mx}.{L}.one_plus_dkappa", "opdk")
            put(f"loop.p{p}.mix{L}.gamma", [n_embd, hc], g)
            put(f"loop.p{p}.mix{L}.opdk", [n_embd, hc], o)

    for name, (ne, a) in t.items():
        if len(a) != ne[0] * ne[1]:
            raise SystemExit(f"{name}: {len(a)} values for ne {ne}")
    sha = hashlib.sha256(open(st_path, "rb").read()).hexdigest()
    return meta, mixers, sha, t


def gguf_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, kv, tensors):
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for key, (typ, val) in kv.items():
        out += gguf_str(key) + struct.pack("<I", typ)
        if typ == GGUF_U32:
            out += struct.pack("<I", val)
        elif typ == GGUF_F32:
            out += struct.pack("<f", val)
        elif typ == GGUF_BOOL:
            out += struct.pack("<B", 1 if val else 0)
        elif typ == GGUF_STR:
            out += gguf_str(val)
        elif typ == GGUF_ARR:
            out += struct.pack("<IQ", GGUF_U32, len(val)) + struct.pack(f"<{len(val)}I", *val)
    offs, infos = 0, []
    for name, (ne, a) in tensors.items():
        infos.append((name, ne, offs))
        offs += len(a) * 4
        offs += (-offs) % ALIGN
    for name, ne, o in infos:
        out += gguf_str(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
        out += struct.pack("<IQ", 0, o)      # GGML_TYPE_F32, offset in the data section
    out += bytes((-len(out)) % ALIGN)
    with open(path, "wb") as f:
        f.write(out)
        for name, (ne, a) in tensors.items():
            b = a.tobytes() if sys.byteorder == "little" else array("f", a).byteswap() or a.tobytes()
            f.write(b)
            f.write(bytes((-len(b)) % ALIGN))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    if len(args) != 2 or any(f not in ("--zero-gates", "--test-gates") for f in flags) or len(flags) > 1:
        raise SystemExit(__doc__)
    gates = "zero" if "--zero-gates" in flags else "test" if "--test-gates" in flags else "real"
    meta, mixers, sha, tensors = load_bundle(args[0], gates)
    kv = {
        "general.architecture":       (GGUF_STR, "qwen4_loop"),
        "general.name":               (GGUF_STR, "Looped-Qwen4-35B-A3B " + os.path.basename(os.path.normpath(args[0]))),
        "qwen4_loop.version":         (GGUF_U32, 1),
        "qwen4_loop.num_passes":      (GGUF_U32, int(meta["num_passes"])),
        "qwen4_loop.core_start":      (GGUF_U32, int(meta["core_start"])),
        "qwen4_loop.core_end":        (GGUF_U32, int(meta["core_end"])),
        "qwen4_loop.mixer_layers":    (GGUF_ARR, mixers),
        "qwen4_loop.delta_rms_match": (GGUF_BOOL, True),
        "qwen4_loop.eps":             (GGUF_F32, 1e-6),
        "qwen4_loop.gates":           (GGUF_STR, gates),
        "qwen4_loop.source_sha256":   (GGUF_STR, sha),
    }
    write_gguf(args[1], kv, tensors)
    print(f"{args[1]}: {len(tensors)} tensors, {os.path.getsize(args[1]) / 2**20:.2f} MiB, "
          f"{meta['num_passes']} passes over layers {meta['core_start']}..{int(meta['core_end']) - 1}, "
          f"mixers before {mixers}, gates {gates}, from {sha[:12]}")


if __name__ == "__main__":
    main()
