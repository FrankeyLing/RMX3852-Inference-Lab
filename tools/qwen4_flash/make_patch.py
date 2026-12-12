"""Stage and patch only the b13171 Qwen4exp loader and input path."""
from pathlib import Path
import difflib
import hashlib
import shutil
import os

root = Path(__file__).resolve().parent
os.chdir(root)
src = Path("upstream/src")
dst = Path("patched/src")
shutil.copytree(src, dst, dirs_exist_ok=True)
changes = []
def edit(name, edits):
    before = (src / name).read_text(encoding="utf8")
    after = before
    for old, new in edits:
        if after.count(old) != 1:
            raise ValueError(f"{name}: missing or ambiguous anchor {old!r}")
        after = after.replace(old, new)
    (dst / name).write_bytes(after.encode("utf8"))
    changes.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                        "a/src/" + name, "b/src/" + name))

model = "models/qwen4exp.cpp"
if hashlib.sha256((src/model).read_bytes()).hexdigest() != "1aab3acced6a2e2d5edb5187e101b2e9fb66a21360d20966cd4f0fc737a10620":
    raise ValueError("Qwen4 source mismatch")
edit("models/models.h", [
    ("    llama_model_qwen4exp(const struct llama_model_params & params)",
     "    std::shared_ptr<struct Q4Rows> q4_rows;\n    llama_model_qwen4exp(const struct llama_model_params & params)")
])
original = (src / model).read_text(encoding="utf8")
a = original.index("    {\n        ggml_tensor * ple = model.per_layer_tok_embd;")
b = original.index("\n}", a)
edit(model, [
    ('#include "models.h"', '''#include "models.h"
#include "q4_ple.hpp"

extern "C" int q4_ple_configure(const llama_model *model, const char *file, int verify, uint64_t limit) {
    const auto *m = dynamic_cast<const llama_model_qwen4exp *>(model);
    if (!m || !m->q4_rows || (verify != 0 && verify != 1)) return 0;
    auto &cache = *m->q4_rows;
    std::lock_guard<std::mutex> guard(cache.mutex);
    const ggml_tensor *table = m->get_tensor("per_layer_token_embd.weight");
    if (cache.totals.configured || !table || !table->buffer || !ggml_backend_buffer_is_host(table->buffer) ||
        !m->can_prefetch.count(table) || !cache.mapped(table->data, file, limit)) return 0;
    cache.totals.verify = verify;
    cache.totals.configured = 1;
    return 1;
}

extern "C" int q4_ple_snapshot(const llama_model *model, struct q4_row_stats *out) {
    const auto *m = dynamic_cast<const llama_model_qwen4exp *>(model);
    if (!out || !m || !m->q4_rows) return 0;
    auto &cache = *m->q4_rows;
    std::lock_guard<std::mutex> guard(cache.mutex);
    *out = cache.totals;
    return 1;
}
'''),
    ("    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);", '''    if (ml.load_mtp || ml.no_alloc || ml.check_tensors || !ml.use_mmap || ml.lazy.mode != LLAMA_LAZY_MODE_ON ||
        !llama_supports_mmap() || hparams.ple_n_heads != 16 || hparams.ple_ngram_size != 3 ||
        hparams.ple_head_dim != 128 || hparams.n_layer() != 40 || hparams.n_layer_nextn != 1)
        throw std::runtime_error("Q4 row cache requires the verified 40-layer model and explicit mapped row loading");
    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);'''),
    ("        // an FP8 table keeps its checkpoint bytes", '''        if (!per_layer_tok_embd || !ml.lazy.has(per_layer_tok_embd) ||
            per_layer_tok_embd->type != GGML_TYPE_IQ4_NL || per_layer_tok_embd->ne[1] != FixedRows::file_rows ||
            per_layer_tok_embd->nb[1] != FixedRows::row_bytes || !ggml_is_matrix(per_layer_tok_embd))
            throw std::runtime_error("Wrong Q4 row table");
        q4_rows = std::make_shared<Q4Rows>();
        // an FP8 table keeps its checkpoint bytes'''),
    ("    ggml_tensor * rows = nullptr;   // I32", "    ggml_tensor * compact = nullptr;\n    ggml_tensor * rows = nullptr;   // I32"),
    ("    // scratch, reused across set_input() calls\n    std::vector<llama_token> prev;\n", ""),
    ("    std::vector<int32_t> idx(n_heads * n_tokens);", '''    auto &cache = *static_cast<const llama_model_qwen4exp &>(model).q4_rows;
    std::lock_guard<std::mutex> guard(cache.mutex);
    GGML_ASSERT(cache.totals.configured && n_heads == 16 && n_tokens > 0 &&
                size_t(n_tokens) <= FixedRows::max_tokens && n_gram == 3);
    auto *idx = cache.ids;
    auto &prev = cache.prev_tokens;'''),
    ("        std::vector<int64_t> ctx(n_gram);", "        int64_t ctx[3]{};"),
    (original[a:b], '''    auto *table = model.per_layer_tok_embd;
    GGML_ASSERT(table->data && model.can_prefetch.count(table) && ggml_backend_buffer_is_host(table->buffer));
    const size_t n = size_t(n_tokens * n_heads);
    cache.gather(table->data, FixedRows::file_rows, n, [&](const int32_t *ids, size_t count) {
        cache.advise(table->data, ids, count);
    });
    GGML_ASSERT(ggml_nbytes(compact) == n * FixedRows::row_bytes);
    ggml_backend_tensor_set(compact, cache.gathered, 0, n * FixedRows::row_bytes);
    ggml_backend_tensor_set(rows, cache.identity, 0, n * sizeof(int32_t));
    if (cache.totals.verify) {
        // Read back both actual graph inputs before dispatch, including duplicate and evicted rows.
        // The preallocated scratch no longer holds live prefetch requests at this point.
        ggml_backend_tensor_get(rows, cache.missing, 0, n * sizeof(int32_t));
        ggml_backend_tensor_get(compact, cache.gathered, 0, n * FixedRows::row_bytes);
        for (size_t i=0; i<n; ++i) {
            const auto *p = static_cast<const uint8_t *>(table->data) + size_t(idx[i]) * FixedRows::row_bytes;
            GGML_ASSERT(cache.missing[i] == int32_t(i) && !std::memcmp(p, cache.gathered[i], FixedRows::row_bytes));
        }
        cache.totals.verified_rows += n;
    }
    ++cache.totals.batches;
    cache.totals.tokens += n_tokens;
    cache.totals.hits = cache.stats.hits;
    cache.totals.misses = cache.stats.misses;
    cache.totals.evictions = cache.stats.evictions;'''),
    ("    ggml_tensor * rows = ple_inp->rows;", '''    ggml_tensor * rows = ple_inp->rows;
    ggml_tensor * compact = ggml_new_tensor_2d(ctx0, model.per_layer_tok_embd->type, hparams.ple_head_dim, n_heads * n_tokens);
    ggml_set_input(compact);
    ple_inp->compact = compact;'''),
    ("ggml_get_rows(ctx0, model.per_layer_tok_embd, rows)", "ggml_get_rows(ctx0, compact, rows)"),
])
for name in ("fixed_rows.hpp", "q4_ple.hpp", "row_api.h"):
    contents = Path(name).read_text(encoding="utf8").splitlines(True)
    changes.extend(difflib.unified_diff([], contents, "/dev/null", "b/src/models/" + name))
    (dst/"models"/name).write_bytes("".join(contents).encode("utf8"))
Path("qwen4exp-fixed4096.patch").write_bytes("".join(changes).encode("utf8"))
(dst/"llama-version.h").write_bytes(b'#pragma once\n#define LLAMA_VERSION "b13171-flashprobe"\n#define LLAMA_COMMIT "88405c1a"\n')
print("Patched isolated b13171 copy")
