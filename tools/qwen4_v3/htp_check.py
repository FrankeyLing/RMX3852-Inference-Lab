"""Audit Qwen4-9B-A3B v3 / b13171 on the host. No device access.

Pass --source, --model and --layers. Include --log and --exit-code for an observed run.

Use a fresh complete stderr from one successful, non-warmup inference.
The logger must pass through all errors and all ' profile-op ' lines.
Choose GGML_HEXAGON_PROFILE=1, GGML_HEXAGON_VERBOSE=0 for diagnostics.
The layer IDs in the report are zero-based. A hit proves an operation,
not that the entire transformer block ran on the same device.
"""
from __future__ import annotations

import argparse
import codecs
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys

from verify import fingerprint, gg_info

DIGEST = "b9f1c8a464830004678bd7a3e6d87b0881f868803c452fdbd2d5859b904a7373"
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18),
         11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
         14: ("Q6_K", 256, 210), 30: ("BF16", 1, 2)}
BLOCK = re.compile(r"blk\.(\d+)\.")
EXPERT = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
MIB = 1024**2


def require(condition, why):
    if not condition:
        raise ValueError(why)


def source_info(source):
    htp = source / "ggml/src/ggml-hexagon"
    files = [source/"src/llama-model.cpp", source/"src/llama-arch.cpp",
             source/"src/models/qwen4exp.cpp", htp/"htp-kparams.cpp",
             htp/"htp-repack.h", htp/"htp/htp-tensor.h", htp/"ggml-hexagon.cpp",
             htp/"htp/main.c", htp/"htp-opnode.h"]
    model, arch, qwen, solver, repack, tiles, host, dsp, op = [
        p.read_text("utf8") for p in files]
    require("std::max(n_layer_all + 1 - n_gpu_layers, 0)" in model and
            "dev_output = get_layer_buft_list(n_layer_all)" in model, "offload semantics changed")
    require("pds[i].cycles_stop = prof.cycles_stop" in dsp and
            "rsp.status       = octx->status" in dsp and "profile-op OPBATCH|" in host and
            "HTP_OPFMT_PROF" in op, "profile format or status semantics changed")
    require("htp_tiled_row_size(t->type, ne0) * ne1 * ne2 * ne3" in host and
            "return std::max(tiled_size, ggml_nbytes(t))" in host and
            "HTP_TENSOR_TILE_SIZE_Q3_K / 32" in repack, "repack sizing changed")
    require("ggml_add(ctx0, alpha, model.layers[il].ssm_dt)" in qwen and
            "ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a)" in qwen,
            "Qwen elementwise operands changed")
    tile = {k:int(v) for k,v in re.findall(r"#define\s+HTP_TENSOR_TILE_SIZE_(Q[3456]_K)\s+(\d+)",tiles)}
    require(tile == {"Q3_K":512,"Q4_K":640,"Q5_K":768,"Q6_K":896}, "unexpected K tiles")
    names = defaultdict(list)
    for key, stem in re.findall(r'\{\s*(LLM_TENSOR_\w+)\s*,\s*"([^"]+)"\s*\}', arch):
        names[stem].append(key)
    ops = {k:(layer,op) for k,layer,op in re.findall(
        r"\{\s*(LLM_TENSOR_\w+)\s*,\s*\{\s*LLM_TENSOR_LAYER_(\w+),\s*GGML_OP_(\w+)\s*\}\s*\}",arch)}
    # These other architectures have duplicate tensor stems.
    names["output"] = ["LLM_TENSOR_OUTPUT"]
    names["blk.%d.ssm_a"] = ["LLM_TENSOR_SSM_A_NOSCAN"]
    mapped = {}
    for stem, keys in names.items():
        vals = {ops[k] for k in keys if k in ops}
        if len(vals) == 1:
            mapped[stem] = next(iter(vals))
    mapped["blk.%d.ssm_dt"] = ("REPEATING","ADD")
    check = solver.split("static bool htp_matmul_check_types(",1)[1].split("htp_opnode htp_mm_make_scale_opnode(",1)[0]
    parts = check.split("switch (src0->type)")
    require(len(parts) == 3 and "if (is_matmul_id)" in parts[0], "unknown matrix type gates")
    allowed = {op:set(re.findall(r"case GGML_TYPE_(\w+):",part)) for op,part in
               zip(["MUL_MAT_ID","MUL_MAT"],parts[1:])}
    rows = solver.split("static bool htp_kparams_solve_repeat_get_rows(",1)[1].split("return false;",1)[0]
    allowed["GET_ROWS"] = set(re.findall(r"src0->type != GGML_TYPE_(\w+)",rows))
    handlers = set(re.findall(r"case GGML_OP_(\w+):", solver.split("static bool htp_matmul_check_types(",1)[0]))
    return mapped, allowed, tile, handlers, {p.name:fingerprint(p) for p in files}


def footprint(shape, typ, tile):
    name, group, size = TYPES[typ]
    require(shape[0] % group == 0, "unaligned stored row")
    raw = math.prod(shape)//group*size
    packed = raw
    if shape[0] % 32 == 0 and len(shape) > 1 and (group > 1 or shape[1] > 1):
        row = shape[0]*tile[name]//1024 if name in tile else (
            2*shape[0] if group == 1 else shape[0]//group*size)
        packed = max(raw, row*((shape[1]+31)//32*32)*math.prod(shape[2:]))
    return raw, ((packed+127)//128)*128


def analyze(model, source, ngl):
    require(__debug__, "do not disable parser assertions")
    require(model.stat().st_size == 4554687616 and fingerprint(model) == DIGEST, "v3 weight digest mismatch")
    m, t, start = gg_info(model)
    blocks = m["qwen4exp.block_count"]
    require((m["general.architecture"],m["general.file_type"],blocks,
             m["qwen4exp.expert_count"],m["qwen4exp.expert_used_count"],len(t))
            == ("qwen4exp",12,40,48,8,882), "unexpected architecture")
    require(0 <= ngl <= blocks+1, "layers out of range")
    mapped, allowed, tile, handlers, hashes = source_info(source)
    begin = blocks+1-ngl
    selected = list(range(begin,blocks))
    index_layers = [i for i in selected if m["qwen4exp.attention.compress_ratios"][i]]
    by_op = defaultdict(Counter)
    by_choice = defaultdict(Counter)
    by_expert = defaultdict(Counter)
    excluded = {}
    sizes = Counter()
    param_count = 0
    by_name = {}
    for name,(shape,typ,off) in sorted(t.items(), key=lambda info:info[1][2]):
        require(off == sizes["all_storage"], "non-contiguous GGUF tensor data")
        raw, packed = footprint(shape, typ, tile)
        sizes["all_storage"] += (raw+31)//32*32
        param_count += math.prod(shape)
        stem = BLOCK.sub("blk.%d.",name).removesuffix(".weight").removesuffix(".bias")
        category, op = mapped[stem]
        by_name[name] = op
        kind = TYPES[typ][0]
        by_op[op][kind] += 1
        if op not in handlers or (op in allowed and kind not in allowed[op]):
            excluded[name] = op + "/" + kind
        blk = BLOCK.match(name)
        exp = EXPERT.fullmatch(name)
        if exp:
            require(op=="MUL_MAT_ID" and name not in excluded,"expert type gate rejected "+name)
            expect = [512,2048,48] if exp[2]=="down" else [2048,512,48]
            require(shape==expect, "unexpected expert shape")
            by_expert[exp[2]][kind] += 1
        if (category=="OUTPUT" and ngl>0) or (blk and int(blk[1]) >= begin):
            by_choice[op][kind] += 1
            sizes["raw_assigned"] += raw
            sizes["repacked_assigned"] += packed
            if exp:
                sizes["repacked_experts"] += packed
            if category=="OUTPUT":
                sizes["repacked_output"] += packed
    require(start+sizes["all_storage"]==model.stat().st_size and param_count==8999892096, "unexpected model length")
    require(sum(sum(c.values()) for c in by_expert.values())==120, "expert matrices missing")
    report = {
        "model_sha256": DIGEST, "architecture":"qwen4exp", "source_sha256":hashes,
        "tensor_count":len(t), "parameters":param_count,
        "experts_per_block":48, "experts_selected_per_token":8, "expert_weight_types":by_expert,
        "mapped_weight_ops_all":by_op, "mapped_weight_ops_selected":by_choice,
        "model_types_allowed_by_op":{k:sorted(v & {t[0] for t in TYPES.values()}) for k,v in allowed.items()},
        "unsupported_by_static_type_or_opcode":excluded,
        "additional_backend_handlers":sorted(handlers & {"GATED_DELTA_NET","SSM_CONV","FLASH_ATTN_EXT",
                   "LIGHTNING_INDEXER","GET_ROWS","SET_ROWS","TOP_K","CONV_2D_DW","IM2COL","SOFT_MAX"}),
        "n_gpu_layers":ngl, "output_assigned":ngl>0, "assigned_blocks":selected,
        "indexer_attention_blocks":index_layers, "recurrent_blocks":sorted(set(selected)-set(index_layers)),
        "estimate_MiB":{k:round(v/MIB,4) for k,v in sizes.items()},
        "scope":"Static type gates and RT_REPACK=1 per-weight allocations only. Runtime fallback, scratch, cache, queue and allocator overhead excluded.",
    }
    return report, t, by_name

PROFILE = re.compile(r"\bggml-hex:\s+(\S+)\s+profile-op\s+(.+)")
TIMING = re.compile(r"usec (\d+) cycles (\d+) start (\d+) mhz [0-9]+(?:\.[0-9]+)?(?: pmu \[[0-9,]+\])?")
PROBLEM = re.compile(r"dsp-rsp|dspqueue_(?:read|write) failed|dspcall\s*:\s*bad response|"
                     r"failed to enable profiling|GGML_ABORT|GGML_ASSERT|"
                     r"(?:ggml_graph_compute|graph_compute|llama_decode|decode|compute graph).{0,25}failed", re.I)
BENCH = re.compile(r"\bbench (start|ready|begin|prefill|sample|end) (-?\d+) -?\d+ \d+ \d+ \d+")
ALLOC = re.compile(r"session allocation accel_layers=(\d+)")
ASSIGN = re.compile(r"layer\s+(\d+) assigned to device (HTP\d+)")
DEVICE = re.compile(r"session memory device=(HTP\d+) buffer=(\S+) weight_bytes=(\d+) context_bytes=(\d+) compute_bytes=(\d+)")
MM = re.compile(r"^MUL_MAT(?:_ID)?(?:_NX(?:_[A-Z_]+)?)?(?:\+.*)?$")


def inputs(s):
    lhs, sep, _ = s.partition(" -> ")
    require(bool(sep), "missing input/output separator")
    return lhs.split(" x ")


def weight_input(s, tensors):
    for candidate in s.strip().split("#"):
        if candidate in tensors:
            return candidate
    return None


class Evidence:
    def __init__(self):
        self.ops = Counter()
        self.paths = Counter()
        self.matrix_hits = Counter()
        self.expert_hits = defaultdict(set)
        self.examples = {}
        self.output = Counter()
        self.expert_types = Counter()
        self.matrix_no_named_weight = 0

    def record(self, line, batch, device, fields, cycles, usec, tensors, by_name):
        op, names, shapes, dtypes, strides, kernel, _ = fields
        self.ops[op] += 1
        if not MM.fullmatch(op):
            return
        actual = "MUL_MAT_ID" if op.startswith("MUL_MAT_ID") else "MUL_MAT"
        path = kernel.split(" ")[0]
        self.paths[path] += 1
        names, shapes, dtypes, strides = map(inputs,(names,shapes,dtypes,strides))
        require(len(names)==len(shapes)==len(dtypes)==len(strides), f"inconsistent columns at line {line}")
        weights = set()
        for inp,shape,dtype in zip(names,shapes,dtypes):
            weight = weight_input(inp,tensors)
            if not weight or by_name[weight] != actual:
                continue
            dims, type_id, _ = tensors[weight]
            target = (dims + [1]*4)[:4]
            observed = list(map(int,shape.split(":")))
            require(len(observed) in (2,4) and (observed+[1]*4)[:4] == target,
                    f"wrong v3 dimensions at line {line}: {weight}")
            require(dtype.upper()==TYPES[type_id][0], f"wrong v3 type at line {line}: {weight}")
            weights.add(weight)
        if not weights:
            self.matrix_no_named_weight += 1
        layers = set()
        for weight in sorted(weights):
            blk = BLOCK.match(weight)
            if not blk:
                self.output[weight] += 1
                continue
            layer = int(blk[1])
            layers.add(layer)
            expert = EXPERT.fullmatch(weight)
            key = "matrix"
            if expert:
                key = expert[2]
                self.expert_hits[layer].add(key)
                self.expert_types[TYPES[tensors[weight][1]][0]] += 1
            self.examples.setdefault((layer,key),dict(
                layer=layer, op=op, device=device, tensor=weight, line=line,
                batch_line=batch, cycles=cycles, usec=usec, kernel=path))
        self.matrix_hits.update(layers)

    def summary(self):
        full = sorted(i for i,v in self.expert_hits.items() if v=={"gate","up","down"})
        layers = sorted(self.matrix_hits)
        return dict(weighted_matrix_layer_count=len(layers), weighted_matrix_layers=layers,
            expert_layer_count=len(self.expert_hits), expert_layers=sorted(self.expert_hits),
            expert_gate_up_down_layer_count=len(full), expert_gate_up_down_layers=full,
            output_weight_hits=self.output, matrix_kernels=self.paths, expert_input_types=self.expert_types,
            matrix_records_without_direct_weight=self.matrix_no_named_weight,
            positive_cycles_by_op=self.ops, matrix_op_hits_per_layer=self.matrix_hits,
            witness=[self.examples[k] for k in sorted(self.examples)])


def read_profile(log, exit_code, assigned, ngl, tensors, by_name):
    require(exit_code == 0, "nonzero inference exit code; cannot certify execution")
    digest = fingerprint(log)
    with log.open("rb") as f:
        prefix = f.read(4)
    encoding = "utf-16" if prefix.startswith((codecs.BOM_UTF16_LE,codecs.BOM_UTF16_BE)) else "utf-8-sig"
    sessions = {}
    counts = Counter()
    memory = []
    load = set()
    phase = None
    evidence = defaultdict(Evidence)
    batch_count = Counter()
    with log.open("rt", encoding=encoding) as f:
        for number, raw in enumerate(f,1):
            text = raw.rstrip()
            if PROBLEM.search(text):
                raise ValueError(f"backend or profiling failure at line {number}")
            alloc = ALLOC.search(text)
            if alloc:
                require(int(alloc[1])==ngl, f"configured layer count differs at line {number}")
            a = ASSIGN.search(text)
            if a:
                load.add(int(a[1]))
            m = DEVICE.search(text)
            if m:
                memory.append(dict(device=m[1],buffer=m[2],weights=int(m[3]),context=int(m[4]),compute=int(m[5])))
            marker = BENCH.search(text)
            if marker:
                what = marker[1]
                require(not any(rem for _,rem in sessions.values()),f"batch interrupted by {what} at line {number}")
                counts[what] += 1
                if what=="begin":
                    require(phase is None, f"unfinished generation at line {number}")
                    phase = "prefill"
                elif what=="sample":
                    require(bool(phase),f"sample outside generation at line {number}")
                    phase = "decode"
                elif what=="end":
                    require(phase=="decode" and int(marker[2])>0, f"missing output at line {number}")
                    phase = None
                elif what=="prefill":
                    require(phase=="prefill", f"unexpected prefill marker at line {number}")
                continue
            if " profile-op " not in text:
                continue
            match = PROFILE.search(text)
            require(match and match[1].startswith("HTP"), f"invalid device profile at line {number}")
            device, payload = match.groups()
            fields = payload.split("|")
            require(len(fields)==7, f"malformed or partial profile at line {number}")
            timing = TIMING.fullmatch(fields[-1])
            require(timing, f"missing timing data at line {number}")
            usec, cycles = int(timing[1]), int(timing[2])
            batch, remaining = sessions.get(device,(0,0))
            if fields[0]=="OPBATCH":
                n = re.fullmatch(r"n-ops (\d+)",fields[2])
                require(remaining==0 and n and int(n[1])>0 and cycles>0,
                        f"invalid/incomplete OPBATCH at line {number}")
                sessions[device] = (number,int(n[1]))
                batch_count[phase or "outside_generation"] += 1
                continue
            require(remaining>0, f"orphan operation at line {number}")
            sessions[device] = (batch,remaining-1)
            if not phase:
                counts["outside_generation_ops"] += 1
                continue
            if not cycles:
                counts["zero_cycle_ops"] += 1
                continue
            evidence[phase].record(number,batch,device,fields,cycles,usec,tensors,by_name)
    require(not any(rem for _,rem in sessions.values()),"truncated OPBATCH at end of log")
    require(phase is None and counts["begin"]==counts["end"]>0, "expected complete bench begin / sample / end")
    require(counts["start"]<=1 and counts["ready"]<=1, "multiple sessions in one log")
    require(bool(evidence),"no completed positive-cycle operations inside inference")
    require(digest==fingerprint(log),"log changed during analysis")
    observed = sorted({i for v in evidence.values() for i in v.matrix_hits})
    return dict(log_sha256=digest, exit_code=exit_code, counters=counts, batches=batch_count,
        device_allocations_bytes=memory,assigned_at_load_including_output=sorted(load),
        observed_matrix_blocks=observed, observed_matrix_block_count=len(observed),
        assigned_without_matrix_evidence=sorted(set(assigned)-set(observed)),
        additional_unassigned_matrix_blocks=sorted(set(observed)-set(assigned)),
        phases={k:v.summary() for k,v in evidence.items()},
        scope="Union over completed turns; counts refer to direct matched matrix operands, not whole-block execution. The output is separate.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--layers",type=int,required=True,help="n_gpu_layers including output")
    parser.add_argument("--log",type=Path,help="Complete unfiltered bench stderr with profile and all errors")
    parser.add_argument("--exit-code",type=int,help="Real process exit code, mandatory for --log")
    args = parser.parse_args()
    if bool(args.log) != (args.exit_code is not None):
        parser.error("--log and --exit-code must be used together")
    try:
        report, tensors, ops = analyze(args.model,args.source,args.layers)
        if args.log:
            report["execution"] = read_profile(args.log,args.exit_code,report["assigned_blocks"],
                                               args.layers,tensors,ops)
        print(json.dumps(report,indent=2))
    except (ValueError,AssertionError,KeyError,IndexError,OSError) as e:
        print("unsuitable model, source, or log: "+str(e),file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    sys.exit(main())
