#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
struct llama_model;
struct q4_row_stats {
    uint64_t capacity, row_size, workspace_bytes, verify, configured;
    uint64_t batches, tokens, hits, misses, evictions, verified_rows;
    uint64_t prefetched_rows, advice_ranges, advice_bytes, advice_errors;
};
// Configure once after loading both verified shards, before creating the context.
// An explicit "verify" re-reads and compares every requested byte. Disable it for timing.
int q4_ple_configure(const struct llama_model *model, const char *second_part, int verify, uint64_t rss_limit_kib);
int q4_ple_snapshot(const struct llama_model *model, struct q4_row_stats *out);
#ifdef __cplusplus
}
#endif
