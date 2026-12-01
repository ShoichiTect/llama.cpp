// Regression test for the relative-distance bias of GGML_OP_FLASH_ATTN_EXT on a KV cache that
// wraps around (a sliding-window cache is a ring buffer).
//
// The bias path (ggml_flash_attn_ext_set_rel_bias) must produce what the equivalent dense mask
// produces. The cells of the cache are NOT ordered by position after the wrap, so the position of
// the last cell of a chunk says nothing about the other cells of that chunk. The Metal kernel used
// to take it as the position of the whole chunk and gave every cell of a chunk that straddles the
// wrap the bias of the pad bucket. See commit 0b11a55df / issue #32.
//
// test-backend-ops cannot cover this: it compares a backend against the CPU, and the CPU has no
// implementation of the bias path. Here both sides run on the same backend, one with the bias and
// one with the dense mask that the generic path would build, so no CPU reference is needed.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static double nmse(const float * a, const float * b, size_t n) {
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        mse_a_b += (double) (a[i] - b[i]) * (a[i] - b[i]);
        mse_a_0 += (double) a[i] * a[i];
    }
    return mse_a_0 > 0.0 ? mse_a_b / mse_a_0 : 0.0;
}

struct shape_t {
    int64_t hsk;
    int64_t hsv;
    int64_t nh;
    int64_t n_kv;
    int64_t n_tok;
    int64_t n_bucket;
    int64_t start;     // position of the oldest cell: kv_pos[i] = (i + start) % n_kv
};

static bool run_case(ggml_backend_t backend, const shape_t & s, bool equal_heads = false) {
    const int64_t n_pad = s.n_bucket - 1;              // rel_ext
    const float   kq_scale = 1.0f/sqrtf((float) s.hsk);

    ggml_init_params ip = { /*.mem_size =*/ 512u*1024u*1024u, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.hsk, s.n_tok, s.nh, 1);
    ggml_tensor * k      = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.hsk, s.n_kv,  s.nh, 1);
    ggml_tensor * v      = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.hsv, s.n_kv,  s.nh, 1);
    ggml_tensor * base   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.n_kv, s.n_tok, 1, 1);  // broadcast over heads
    ggml_tensor * bias   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.nh, s.n_bucket, s.n_tok);
    ggml_tensor * kv_pos = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_kv, 1);
    ggml_tensor * q_pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, s.n_tok);
    ggml_tensor * dense  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.n_kv, s.n_tok, s.nh, 1);

    ggml_tensor * out_bias = ggml_flash_attn_ext(ctx, q, k, v, base, kq_scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_rel_bias(out_bias, bias, kv_pos, q_pos);
    ggml_set_name(out_bias, "out_rel_bias");

    ggml_tensor * out_dense = ggml_flash_attn_ext(ctx, q, k, v, dense, kq_scale, 0.0f, 0.0f);
    ggml_set_name(out_dense, "out_dense_mask");

    // the same mask values, once broadcast over the heads (ne[2] = 1) and once per head
    // (ne[2] = nh). the kernel may take a different template for the two, which shows up as a
    // small numerical difference even though the masks are equal
    ggml_tensor * dense1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.n_kv, s.n_tok, 1, 1);
    ggml_tensor * out_shared = ggml_flash_attn_ext(ctx, q, k, v, dense1, kq_scale, 0.0f, 0.0f);
    ggml_set_name(out_shared, "out_shared_mask");

    if (!ggml_backend_supports_op(backend, out_bias) || !ggml_backend_supports_op(backend, out_dense)) {
        ggml_free(ctx);
        printf("  skip: %s has no bias-aware flash attention\n", ggml_backend_name(backend));
        return true;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_bias);
    ggml_build_forward_expand(gf, out_dense);
    ggml_build_forward_expand(gf, out_shared);

    ggml_gallocr_ptr allocr(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!ggml_gallocr_alloc_graph(allocr.get(), gf)) {
        printf("  FAIL: cannot allocate the graph\n");
        ggml_free(ctx);
        return false;
    }

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float>       q_data(ggml_nelements(q));
    std::vector<ggml_fp16_t> k_data(ggml_nelements(k));
    std::vector<ggml_fp16_t> v_data(ggml_nelements(v));
    std::vector<ggml_fp16_t> base_data(ggml_nelements(base), ggml_fp32_to_fp16(0.0f));
    std::vector<float>       bias_data(ggml_nelements(bias));
    std::vector<int32_t>     kpos_data(ggml_nelements(kv_pos));
    std::vector<int32_t>     qpos_data(ggml_nelements(q_pos));
    std::vector<ggml_fp16_t> dense_data(ggml_nelements(dense));
    std::vector<ggml_fp16_t> dense1_data(ggml_nelements(dense1));

    for (auto & x : q_data) { x = dist(rng); }
    for (auto & x : k_data) { x = ggml_fp32_to_fp16(dist(rng)); }
    for (auto & x : v_data) { x = ggml_fp32_to_fp16(dist(rng)); }

    // the cache is a ring: kv_pos[i] = (i + start) % n_kv, so the cells are ordered by position only
    // up to the wrap. a chunk that straddles it holds both the nearest cells (q_pos ~ n_kv-1) and
    // cells that are far outside the window
    for (int64_t i = 0; i < s.n_kv; ++i) {
        kpos_data[i] = (int32_t) ((i + s.start) % s.n_kv);
    }
    for (int64_t t = 0; t < s.n_tok; ++t) {
        qpos_data[t] = (int32_t) (s.n_kv - 1);
    }

    // the last bucket holds the bias of the cells that are empty, in the future or farther than rel_ext
    for (int64_t t = 0; t < s.n_tok; ++t) {
        for (int64_t b = 0; b < s.n_bucket; ++b) {
            for (int64_t h = 0; h < s.nh; ++h) {
                const int64_t mix = equal_heads ? (int64_t) 0 : h;
                bias_data[(t*s.n_bucket + b)*s.nh + h] =
                    (b == n_pad) ? -20.0f : 0.25f*((float) ((mix*7 + b*3 + t) % 11) - 5.0f);
            }
        }
    }

    // dense mask = bias[h, clamp(q_pos - kv_pos, 0, rel_ext), t] + base, rounded to the mask type
    for (int64_t h = 0; h < s.nh; ++h) {
        for (int64_t t = 0; t < s.n_tok; ++t) {
            for (int64_t kv = 0; kv < s.n_kv; ++kv) {
                int32_t d = qpos_data[t] - kpos_data[kv];
                d = d < 0 ? 0 : (d > (int32_t) n_pad ? (int32_t) n_pad : d);
                const float val = bias_data[(t*s.n_bucket + d)*s.nh + h]
                                + ggml_fp16_to_fp32(base_data[t*s.n_kv + kv]);
                dense_data[(h*s.n_tok + t)*s.n_kv + kv] = ggml_fp32_to_fp16(val);   // [n_kv, n_tok, nh, 1]
                if (h == 0) {
                    dense1_data[t*s.n_kv + kv] = ggml_fp32_to_fp16(val);           // [n_kv, n_tok, 1, 1]
                }
            }
        }
    }

    ggml_backend_tensor_set(q,      q_data.data(),    0, ggml_nbytes(q));
    ggml_backend_tensor_set(k,      k_data.data(),    0, ggml_nbytes(k));
    ggml_backend_tensor_set(v,      v_data.data(),    0, ggml_nbytes(v));
    ggml_backend_tensor_set(base,   base_data.data(), 0, ggml_nbytes(base));
    ggml_backend_tensor_set(bias,   bias_data.data(), 0, ggml_nbytes(bias));
    ggml_backend_tensor_set(kv_pos, kpos_data.data(), 0, ggml_nbytes(kv_pos));
    ggml_backend_tensor_set(q_pos,  qpos_data.data(), 0, ggml_nbytes(q_pos));
    ggml_backend_tensor_set(dense,  dense_data.data(),0, ggml_nbytes(dense));
    ggml_backend_tensor_set(dense1, dense1_data.data(),0, ggml_nbytes(dense1));

    ggml_backend_graph_compute(backend, gf);

    std::vector<float> got(ggml_nelements(out_bias));
    std::vector<float> ref(ggml_nelements(out_dense));
    ggml_backend_tensor_get(out_bias,  got.data(), 0, ggml_nbytes(out_bias));
    ggml_backend_tensor_get(out_dense, ref.data(), 0, ggml_nbytes(out_dense));

    std::vector<float> shared(ggml_nelements(out_shared));
    ggml_backend_tensor_get(out_shared, shared.data(), 0, ggml_nbytes(out_shared));
    const double err_shared = nmse(ref.data(), shared.data(), ref.size());

    const double err = nmse(got.data(), ref.data(), got.size());
    const bool   ok  = err <= 1e-6;

    printf("  hsk=%d nh=%d n_kv=%d n_tok=%d rel_ext=%d start=%d%s -> bias vs dense %.3e%s",
           (int) s.hsk, (int) s.nh, (int) s.n_kv, (int) s.n_tok, (int) n_pad, (int) s.start,
           equal_heads ? " (all heads equal)" : "", err, ok ? " ok" : " FAIL");
    if (equal_heads) {
        printf(", per-head mask vs shared mask %.3e", err_shared);
    }
    printf("\n");
    if (!ok) {
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::fabs(got[i] - ref[i]) > 1e-3f) {
                printf("    first mismatch at %zu: bias path %.6f / dense mask %.6f\n", i, got[i], ref[i]);
                break;
            }
        }
    }
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    const char * device = argc > 1 ? argv[1] : "MTL0";

    ggml_backend_load_all();

    ggml_backend_dev_t dev = ggml_backend_dev_by_name(device);
    if (dev == nullptr) {
        fprintf(stderr, "no backend device named '%s' (try MTL0 or CPU)\n", device);
        return 2;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));

    // n_tok < 20 selects the vector kernel and n_tok >= 20 the simdgroup kernel, and only the
    // latter takes the "the last cell of the chunk is the nearest one" shortcut, so the wrap cases
    // need enough query rows. start = 0 is monotonic: no wrap, as a control.
    const shape_t cases[] = {
        { 128, 128, 4, 2048, 4,  33, 0 },   // vector kernel, control
        { 128, 128, 4, 2048, 20, 33, 0 },   // simdgroup kernel, control (no wrap)
        { 128, 128, 4, 2048, 20, 33, 5 },   // wrap inside a chunk
        { 128, 128, 4, 2048, 64, 33, 3 },
        { 128, 128, 4, 1024, 32, 33, 3 },
        { 576, 512, 8, 1024, 40, 33, 3 },
        { 128, 128, 4, 2000, 20, 33, 5 },   // n_kv not a multiple of the kernel chunk size
        { 128, 128, 4, 1000, 64, 33, 5 },
        { 128, 128, 4, 777,  32, 33, 5 },
    };

    int n_fail = 0;
    printf("flash-attn relative bias on a wrapped KV cache (%s)\n", ggml_backend_name(backend.get()));
    for (const auto & s : cases) {
        if (!run_case(backend.get(), s)) {
            n_fail++;
        }
    }
    // the same mask values for every head: the per-head mask (ne[2] = nh) and the broadcast one
    // (ne[2] = 1) must give the same result. a difference here is the kernel picking a different
    // template, not a wrong mask
    for (const auto & s : { cases[1], cases[3] }) {
        if (!run_case(backend.get(), s, /*equal_heads=*/true)) {
            n_fail++;
        }
    }
    printf("%s: %d/%d cases failed\n", n_fail == 0 ? "PASS" : "FAIL", n_fail, (int) (sizeof(cases)/sizeof(cases[0])));
    return n_fail == 0 ? 0 : 1;
}
