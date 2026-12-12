#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "fixed_rows.hpp"
#include <cassert>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>
#include <cstdlib>

// Run the upstream IQ4_NL get_rows kernel on both paths. Source rows have
// deterministic finite binary16 scales and arbitrary packed 4-bit weights.
int main() {
    auto cache = std::make_unique<FixedRows>();
    constexpr int32_t nfile = 16385;
    std::mt19937 rng(123456);
    size_t batches = 0, checked = 0;
    ggml_cpu_init();
    auto *backend = ggml_backend_cpu_init();
    assert(backend);
    ggml_backend_cpu_set_n_threads(backend, 2);
    for (const int size : {1, 2, 8, 17, 127, 128, 255, 256}) {
        const int n = size * 16;
        ggml_init_params params{ 16u*1024u*1024u, nullptr, true };
        ggml_context *ctx = ggml_init(params);
        assert(ctx);
        auto *table = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ4_NL, 128, nfile);
        auto *small = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ4_NL, 128, n);
        auto *ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        auto *identity = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        assert(table->nb[1] == 72 && small->nb[1] == 72);
        ggml_set_input(small);
        ggml_set_input(ids);
        ggml_set_input(identity);
        auto *stock = ggml_get_rows(ctx, table, ids);
        auto *fixed = ggml_get_rows(ctx, small, identity);
        auto *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, stock);
        ggml_build_forward_expand(graph, fixed);
        auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(buffer);
        auto *data = static_cast<uint8_t *>(table->data);
        for (size_t j = 0; j < ggml_nbytes(table); ++j)
            data[j] = j%18 == 1 ? 0x38 : uint8_t(j*31u + j/72u);
        for (int iteration = 0; iteration < 16; ++iteration) {
            for (int j = 0; j < n; ++j) cache->ids[j] = rng() % (iteration%3 == 0 ? 56 : nfile);
            cache->gather(data, nfile, size_t(n), [](const int32_t *, size_t){});
            ggml_backend_tensor_set(ids,cache->ids,0,ggml_nbytes(ids));
            ggml_backend_tensor_set(identity,cache->identity,0,ggml_nbytes(identity));
            ggml_backend_tensor_set(small,cache->gathered,0,ggml_nbytes(small));
            ggml_backend_tensor_get(identity,cache->missing,0,ggml_nbytes(identity));
            ggml_backend_tensor_get(small,cache->gathered,0,ggml_nbytes(small));
            for (int i=0;i<n;++i) {
                assert(cache->missing[i] == i);
                assert(!std::memcmp(data + 72*size_t(cache->ids[i]),cache->gathered[i],72));
            }
            const auto status = ggml_backend_graph_compute(backend, graph);
            if (status != GGML_STATUS_SUCCESS || ggml_nbytes(stock) != ggml_nbytes(fixed) ||
                std::memcmp(stock->data, fixed->data, ggml_nbytes(stock))) {
                std::fprintf(stderr, "FAIL n_tokens=%d iteration=%d\n", size, iteration);
                return 2;
            }
            ++batches;
            checked += ggml_nbytes(fixed);
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
    std::printf("PASS upstream IQ4_NL get_rows batches=%zu rows=%zu identical_float_bytes=%zu\n",
                batches, checked / 512, checked);
}
