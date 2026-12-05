#!/usr/bin/env python3
"""qwen4-loop-golden.py: expected outputs of the loop's entry and mixers, for test-qwen4-loop.cpp.

qwen4-loop-golden.py <bundle dir> <golden.bin>

Computes in float64 straight from the bundle's safetensors, in their own layout (x @ A_t @ B_t, the norms'
1 + w applied here), after loop_math.py's FourStreamWorkspaceEntry and GroupedCrossPassMixer with
rms_match and delta_rms_match, so a wrong transpose or fold in qwen4-loop-gguf.py or in the patch shows.
Two tokens of seeded inputs; the real gates and the test gates of qwen4-loop-gguf.py --test-gates.
golden.bin, little-endian: b"QLG1", u32 T, n_embd, hc, n_cases; the inputs a, s, x, m, each T*hc*n_embd
f32 in ggml's order (token, stream, value); then per case u32 kind (0 entry, 1 mixer), layer, pass,
gates (0 real, 1 test) and its T*hc*n_embd expected f32.
"""
import math
import operator
import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
conv = __import__("qwen4-loop-gguf")

EPS, HC, N = 1e-6, 4, 2048
W = HC * N


def rms(v):
    return math.sqrt(sum(x * x for x in v) / len(v) + EPS)


def streams(v):
    return [v[h * N:(h + 1) * N] for h in range(HC)]


def matvec(x, flat, n_out):
    """x @ M for M row-major [len(x), n_out]: column j of M is flat[j::n_out]."""
    return [sum(map(operator.mul, x, flat[j::n_out])) for j in range(n_out)]


def norm1p(v, w):
    r = rms(v)
    return [x / r * (1.0 + wi) for x, wi in zip(v, w)]


def entry(st, gs, gm, a, s):
    ns_l, na_l, out = [], [], []
    wa, ws = streams(st["workspace_entry.norm_a.weight"][1]), streams(st["workspace_entry.norm_s.weight"][1])
    A, B = st["workspace_entry.entry_a_t"], st["workspace_entry.entry_b_t"]
    for h, (ah, sh) in enumerate(zip(streams(a), streams(s))):
        na_l += norm1p(ah, wa[h])
        ns_l += norm1p(sh, ws[h])
    cat = ns_l + na_l
    r = matvec(cat, A[1], A[0][1])
    d = matvec(r, B[1], B[0][1])
    for h, (ah, nsh, dh) in enumerate(zip(streams(a), streams(ns_l), streams(d))):
        ra = rms(ah)
        s_hat = [x / rms(nsh) * ra for x in nsh]
        dd = [x / rms(dh) * ra for x in dh]
        g_s, g_m = gs[h * N:(h + 1) * N], gm[h * N:(h + 1) * N]
        out += [a_ + g1 * (sh_ - a_) + g2 * d_ for a_, sh_, d_, g1, g2 in zip(ah, s_hat, dd, g_s, g_m)]
    return out


def mix(st, L, gamma, opdk, x, m):
    wn = streams(st[f"mixer.{L}.norm.weight"][1])
    A, B = st[f"mixer.{L}.mix_a_t"], st[f"mixer.{L}.mix_b_t"]
    u = []
    for h, mh in enumerate(streams(m)):
        u += norm1p(mh, wn[h])
    d = matvec(matvec(u, A[1], A[0][1]), B[1], B[0][1])
    out = []
    for h, (xh, dh) in enumerate(zip(streams(x), streams(d))):
        rx = rms(xh)
        dd = [v / rms(dh) * rx for v in dh]
        g, o = gamma[h * N:(h + 1) * N], opdk[h * N:(h + 1) * N]
        out += [oi * xi + gi * di for xi, di, gi, oi in zip(xh, dd, g, o)]
    return out


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    d, dst = sys.argv[1], sys.argv[2]
    st = conv.read_safetensors(os.path.join(d, "loop_adapter_mlx.safetensors"))
    pick = lambda k: st[k + "_tanh"][1] if k + "_tanh" in st else st[k][1]   # the sushi bundle's keys come folded
    rng = random.Random(20261205)
    T = 2

    def vec(scales):
        return [rng.gauss(0.0, scales[h]) for h in range(HC) for _ in range(N)]

    inp = {k: [vec(sc) for _ in range(T)] for k, sc in
           (("a", (0.5, 1.0, 2.0, 4.0)), ("s", (3.0, 0.7, 1.5, 0.3)), ("x", (1.0, 2.5, 0.4, 6.0)), ("m", (2.0, 0.6, 5.0, 1.2)))}

    cases = []
    for gates in (0, 1):
        for p in (1, 2):
            gs = pick(f"pass.{p}.workspace_entry.gs") if gates == 0 else [0.5] * W
            gm = pick(f"pass.{p}.workspace_entry.gm") if gates == 0 else [1.0] * W
            cases.append((0, 0, p, gates, [entry(st, gs, gm, inp["a"][t], inp["s"][t]) for t in range(T)]))
        for L, p in ((15, 1), (27, 2)):
            g = pick(f"pass.{p}.mixer.{L}.gamma") if gates == 0 else [1.0] * W
            o = pick(f"pass.{p}.mixer.{L}.one_plus_dkappa") if gates == 0 else [1.0] * W
            cases.append((1, L, p, gates, [mix(st, L, g, o, inp["x"][t], inp["m"][t]) for t in range(T)]))

    with open(dst, "wb") as f:
        f.write(b"QLG1" + struct.pack("<4I", T, N, HC, len(cases)))
        for k in "asxm":
            for t in range(T):
                f.write(struct.pack(f"<{W}f", *inp[k][t]))
        for kind, L, p, gates, outs in cases:
            f.write(struct.pack("<4I", kind, L, p, gates))
            for o in outs:
                f.write(struct.pack(f"<{W}f", *o))
    for kind, L, p, gates, outs in cases:
        o, a = outs[0], (inp["a"] if kind == 0 else inp["x"])[0]
        moved = rms([u - v for u, v in zip(o, a)]) / rms(a)
        print(f"{'entry' if kind == 0 else 'mixer ' + str(L)} pass {p}, {'real' if gates == 0 else 'test'} gates: "
              f"output moved {moved:.2e} of its input's rms")
    print(f"{dst}: {len(cases)} cases, {os.path.getsize(dst)} bytes")


if __name__ == "__main__":
    main()
