#pragma once

// Looped Qwen4-35B-A3B: a block of middle layers runs more than once a token.
//
// The schedule of passes extends Shokou1's llama-qwen4-loop.patch (MIT,
// https://huggingface.co/Shokou1/Looped-Qwen4-35B-A3B-2x-q4): an added pass reuses its
// source layer's weights and keeps its own DeltaNet state, and its own attention and
// indexer cache unless the core's attention layers share one (QWEN4_LOOP_KV=shared).
//
// The trained entry and cross-pass mixers are sliderforthewin's Looped-Qwen4-35B-A3B
// (MIT), after jasontitus/loopedqwen-next looped_qwen_next/loop_math.py:
// FourStreamWorkspaceEntry and GroupedCrossPassMixer, s_hat_mode "rms_match",
// delta_rms_match, mixer_source "core_exit". qwen4-loop-gguf.py writes the GGUF this
// reads: the low-rank matrices in ggml's order, the norms as 1 + w, the gates through tanh.
//
// Everything here is free of llama_model, so a standalone test can run the same math.

#include "ggml.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

struct qwen4_loop_mixer {
    int32_t layer = -1;                // runs before this layer on every pass after the first
    ggml_tensor * a    = nullptr;      // {hc*n_embd, rank}
    ggml_tensor * b    = nullptr;      // {rank, hc*n_embd}
    ggml_tensor * norm = nullptr;      // {n_embd, hc}, 1 + w
    std::vector<ggml_tensor *> gamma;  // by pass, {n_embd, hc}, tanh(gamma); [0] unused
    std::vector<ggml_tensor *> opdk;   // by pass, {n_embd, hc}, 1 + tanh(delta_kappa); [0] unused
};

struct qwen4_loop_adapter {
    int32_t passes     = 1;   // the pass count its gates were trained for
    int32_t core_start = -1;  // the first looped layer
    int32_t core_end   = -1;  // one past the last
    bool    delta_rms_match = true;
    float   eps        = 1e-6f;

    ggml_tensor * entry_a = nullptr;   // {2*hc*n_embd, rank}
    ggml_tensor * entry_b = nullptr;   // {rank, hc*n_embd}
    ggml_tensor * norm_a  = nullptr;   // {n_embd, hc}, 1 + w
    ggml_tensor * norm_s  = nullptr;   // {n_embd, hc}, 1 + w
    std::vector<ggml_tensor *> gs;     // by pass, {n_embd, hc}, tanh(g_state); [0] unused
    std::vector<ggml_tensor *> gm;     // by pass, {n_embd, hc}, tanh(g_mix); [0] unused
    std::vector<qwen4_loop_mixer> mixers;

    ggml_context_ptr        ctx;       // the tensors above
    ggml_backend_buffer_ptr buf;       // their data, on the core's device

    const qwen4_loop_mixer * mixer_before(int32_t layer) const {
        for (const auto & m : mixers) {
            if (m.layer == layer) {
                return &m;
            }
        }
        return nullptr;
    }
};

// Find the converter's tensors in ctx by name and check their shapes; passes, the core and
// the mixers' layers must be set first.
static inline void qwen4_loop_bind(qwen4_loop_adapter & L, ggml_context * ctx, int64_t n_embd, int64_t hc) {
    auto get = [&](const std::string & name, int64_t ne0, int64_t ne1) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
        if (!t) {
            throw std::runtime_error("Qwen4 loop: the adapter has no tensor " + name);
        }
        if (t->type != GGML_TYPE_F32 || t->ne[0] != ne0 || (ne1 > 0 && t->ne[1] != ne1) || t->ne[2] != 1 || t->ne[3] != 1) {
            throw std::runtime_error("Qwen4 loop: the adapter's tensor " + name + " has the wrong type or shape");
        }
        return t;
    };
    const int64_t w = hc*n_embd;

    L.entry_a = get("loop.entry.a", 2*w, -1);
    const int64_t rank = L.entry_a->ne[1];
    L.entry_b = get("loop.entry.b", rank, w);
    L.norm_a  = get("loop.entry.norm_a", n_embd, hc);
    L.norm_s  = get("loop.entry.norm_s", n_embd, hc);
    L.gs.assign(L.passes, nullptr);
    L.gm.assign(L.passes, nullptr);
    for (int p = 1; p < L.passes; ++p) {
        L.gs[p] = get("loop.p" + std::to_string(p) + ".entry.gs", n_embd, hc);
        L.gm[p] = get("loop.p" + std::to_string(p) + ".entry.gm", n_embd, hc);
    }
    for (auto & m : L.mixers) {
        const std::string pre = "loop.mix" + std::to_string(m.layer);
        m.a = get(pre + ".a", w, -1);
        m.b = get(pre + ".b", m.a->ne[1], w);
        m.norm = get(pre + ".norm", n_embd, hc);
        m.gamma.assign(L.passes, nullptr);
        m.opdk.assign(L.passes, nullptr);
        for (int p = 1; p < L.passes; ++p) {
            const std::string pp = "loop.p" + std::to_string(p) + ".mix" + std::to_string(m.layer);
            m.gamma[p] = get(pp + ".gamma", n_embd, hc);
            m.opdk[p]  = get(pp + ".opdk",  n_embd, hc);
        }
    }
}

// The root mean square of each stream of each token, {1, hc, T}.
static inline ggml_tensor * qwen4_loop_rms(ggml_context * ctx, ggml_tensor * x, float eps) {
    return ggml_sqrt(ctx, ggml_scale_bias(ctx, ggml_mean(ctx, ggml_sqr(ctx, x)), 1.0f, eps));
}

// loop_math.py rms_match(src, ref): src scaled, stream by stream, to ref's root mean square.
static inline ggml_tensor * qwen4_loop_rms_match(ggml_context * ctx, ggml_tensor * src, ggml_tensor * ref_rms, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, src, eps), ref_rms);
}

// The workspace entry, before the core on pass p >= 1: a is the residual that entered the core
// on pass 0, s the one that left it on pass p-1, both {n_embd, hc, T}.
static inline ggml_tensor * qwen4_loop_entry(ggml_context * ctx, const qwen4_loop_adapter & L,
        ggml_tensor * a, ggml_tensor * s, int p) {
    const int64_t n_embd = a->ne[0];
    const int64_t hc     = a->ne[1];
    const int64_t nt     = a->ne[2];

    ggml_tensor * na    = ggml_mul(ctx, ggml_rms_norm(ctx, a, L.eps), L.norm_a);
    ggml_tensor * ns    = ggml_mul(ctx, ggml_rms_norm(ctx, s, L.eps), L.norm_s);
    ggml_tensor * rms_a = qwen4_loop_rms(ctx, a, L.eps);
    ggml_tensor * s_hat = qwen4_loop_rms_match(ctx, ns, rms_a, L.eps);

    // [ns | na], each stream's values in order, then the low-rank projection
    ggml_tensor * cat = ggml_concat(ctx,
            ggml_reshape_2d(ctx, ns, n_embd*hc, nt),
            ggml_reshape_2d(ctx, na, n_embd*hc, nt), 0);
    ggml_tensor * d = ggml_mul_mat(ctx, L.entry_b, ggml_mul_mat(ctx, L.entry_a, cat));
    d = ggml_reshape_3d(ctx, d, n_embd, hc, nt);
    if (L.delta_rms_match) {
        d = qwen4_loop_rms_match(ctx, d, rms_a, L.eps);
    }

    ggml_tensor * out = ggml_add(ctx, a, ggml_mul(ctx, ggml_sub(ctx, s_hat, a), L.gs[p]));
    return ggml_add(ctx, out, ggml_mul(ctx, d, L.gm[p]));
}

// A cross-pass mixer, before its layer on pass p >= 1: x is the residual entering that layer,
// m_prev the residual that left the core on pass p-1, both {n_embd, hc, T}.
static inline ggml_tensor * qwen4_loop_mix(ggml_context * ctx, const qwen4_loop_adapter & L,
        const qwen4_loop_mixer & m, ggml_tensor * x, ggml_tensor * m_prev, int p) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * u = ggml_mul(ctx, ggml_rms_norm(ctx, m_prev, L.eps), m.norm);
    ggml_tensor * d = ggml_mul_mat(ctx, m.b, ggml_mul_mat(ctx, m.a, ggml_reshape_2d(ctx, u, n_embd*hc, nt)));
    d = ggml_reshape_3d(ctx, d, n_embd, hc, nt);
    if (L.delta_rms_match) {
        d = qwen4_loop_rms_match(ctx, d, qwen4_loop_rms(ctx, x, L.eps), L.eps);
    }

    return ggml_add(ctx, ggml_mul(ctx, x, m.opdk[p]), ggml_mul(ctx, d, m.gamma[p]));
}
