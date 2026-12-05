// test-qwen4-loop.cpp: the loop's entry and mixers, run by ggml on the CPU, against the float64 values of
// qwen4-loop-golden.py, which computes them straight from the bundle's own layout.
//
// Build in a llama.cpp tree that has qwen4-loop.patch, once that tree is built (its ggml libraries):
//   g++ -O2 -std=c++17 -I ggml/include -I src -o test-qwen4-loop tools/qwen4-loop/test-qwen4-loop.cpp -L build/bin -lggml -lggml-base -lggml-cpu -Wl,-rpath,$PWD/build/bin
// Run, the second GGUF made by qwen4-loop-gguf.py --test-gates from the same bundle:
//   test-qwen4-loop loop-t3.gguf loop-t3-test.gguf golden-t3.bin
// Exit 0 when every case lies within 1e-4 of its expected output's root mean square.

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "models/qwen4exp-loop.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static qwen4_loop_adapter load(const char * path) {
    ggml_context * ctx = nullptr;
    gguf_init_params ip = { /* .no_alloc = */ false, /* .ctx = */ &ctx };
    gguf_context * g = gguf_init_from_file(path, ip);
    if (!g) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(2);
    }
    qwen4_loop_adapter L;
    L.passes          = (int32_t) gguf_get_val_u32(g, gguf_find_key(g, "qwen4_loop.num_passes"));
    L.core_start      = (int32_t) gguf_get_val_u32(g, gguf_find_key(g, "qwen4_loop.core_start"));
    L.core_end        = (int32_t) gguf_get_val_u32(g, gguf_find_key(g, "qwen4_loop.core_end"));
    L.delta_rms_match = gguf_get_val_bool(g, gguf_find_key(g, "qwen4_loop.delta_rms_match"));
    L.eps             = gguf_get_val_f32(g, gguf_find_key(g, "qwen4_loop.eps"));
    const int64_t mid = gguf_find_key(g, "qwen4_loop.mixer_layers");
    const uint32_t * layers = (const uint32_t *) gguf_get_arr_data(g, mid);
    for (size_t i = 0; i < gguf_get_arr_n(g, mid); ++i) {
        qwen4_loop_mixer m;
        m.layer = (int32_t) layers[i];
        L.mixers.push_back(m);
    }
    gguf_free(g);
    L.ctx.reset(ctx);
    qwen4_loop_bind(L, ctx, 2048, 4);
    return L;
}

static std::vector<float> run(const qwen4_loop_adapter & L, uint32_t kind, uint32_t layer, uint32_t pass,
        const float * in1, const float * in2, int T) {
    ggml_init_params ip = { /* .mem_size = */ 128u * 1024 * 1024, /* .mem_buffer = */ nullptr, /* .no_alloc = */ false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, T);
    ggml_tensor * t2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, T);
    memcpy(t1->data, in1, ggml_nbytes(t1));
    memcpy(t2->data, in2, ggml_nbytes(t2));
    ggml_tensor * out = kind == 0
        ? qwen4_loop_entry(ctx, L, t1, t2, (int) pass)
        : qwen4_loop_mix(ctx, L, *L.mixer_before((int32_t) layer), t1, t2, (int) pass);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 4);
    std::vector<float> r(ggml_nelements(out));
    memcpy(r.data(), out->data, ggml_nbytes(out));
    ggml_free(ctx);
    return r;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <loop.gguf> <loop-test-gates.gguf> <golden.bin>\n", argv[0]);
        return 2;
    }
    ggml_cpu_init();
    qwen4_loop_adapter real = load(argv[1]);
    qwen4_loop_adapter test = load(argv[2]);

    FILE * f = fopen(argv[3], "rb");
    char magic[4];
    uint32_t hdr[4];
    if (!f || fread(magic, 1, 4, f) != 4 || memcmp(magic, "QLG1", 4) != 0 || fread(hdr, 4, 4, f) != 4) {
        fprintf(stderr, "cannot read %s\n", argv[3]);
        return 2;
    }
    const int T = (int) hdr[0];
    const size_t n = (size_t) T * hdr[1] * hdr[2];
    std::vector<float> a(n), s(n), x(n), m(n), want(n);
    for (auto * v : { &a, &s, &x, &m }) {
        if (fread(v->data(), 4, n, f) != n) {
            fprintf(stderr, "short golden file\n");
            return 2;
        }
    }

    int failed = 0;
    for (uint32_t c = 0; c < hdr[3]; ++c) {
        uint32_t k[4];
        if (fread(k, 4, 4, f) != 4 || fread(want.data(), 4, n, f) != n) {
            fprintf(stderr, "short golden file\n");
            return 2;
        }
        const qwen4_loop_adapter & L = k[3] == 0 ? real : test;
        std::vector<float> got = k[0] == 0
            ? run(L, k[0], k[1], k[2], a.data(), s.data(), T)
            : run(L, k[0], k[1], k[2], x.data(), m.data(), T);
        double ss = 0.0, worst = 0.0;
        for (size_t i = 0; i < n; ++i) {
            ss += (double) want[i] * want[i];
            worst = std::fmax(worst, std::fabs((double) got[i] - want[i]));
        }
        const double rel = worst / std::sqrt(ss / n);
        const bool ok = rel < 1e-4;
        failed += !ok;
        printf("%-9s %2u pass %u, %s gates: worst error %.2e of the rms, %s\n", k[0] == 0 ? "entry" : "mixer",
                k[1], k[2], k[3] == 0 ? "real" : "test", rel, ok ? "ok" : "FAILED");
    }
    fclose(f);
    printf("%s\n", failed ? "FAILED" : "all cases ok");
    return failed ? 1 : 0;
}
