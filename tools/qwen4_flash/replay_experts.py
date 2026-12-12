"""Replay an unmodified flashprobe diagnostic stream. Simulated misses are not device I/O."""
import argparse
import csv
import hashlib
import json
import struct
from bisect import bisect_left
from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import NamedTuple

BUDGETS = (0, 256, 512, 1024, 2048, 3072, 4096, 6144)
# File size, aligned header size and SHA-256 of the header including padding.
# Weight integrity is checked separately by verify.sh. No payload scan is needed here.
SHARDS = (
    (9752076384, 11006560, "51bc67a2e297ec894b5d26ebacdf1fde3a1ead666b13efc034bd6395a810a28e"),
    (11520258240, 192, "32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad"),
)
# b13171 ggml.h and ggml-common.h: (name, elements per block, bytes per block).
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34),
         12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 16: ("IQ2_XXS", 256, 66),
         17: ("IQ2_XS", 256, 74), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
         29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2)}
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Header:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def number(self, fmt):
        value, = struct.unpack_from("<" + fmt, self.data, self.pos)
        self.pos += struct.calcsize("<" + fmt)
        return value

    def text(self):
        n = self.number("Q")
        self.pos += n
        return self.data[self.pos-n:self.pos].decode("utf8")

    def metadata(self):
        result = {}
        for _ in range(self.number("Q")):
            key, kind = self.text(), self.number("I")
            if kind in SCALAR:
                result[key] = self.number(SCALAR[kind])
            elif kind == 8:
                result[key] = self.text()
            elif kind == 9:
                elem, n = self.number("I"), self.number("Q")
                if elem == 8:
                    for _ in range(n):
                        length = self.number("Q")
                        self.pos += length
                else:
                    self.pos += n * struct.calcsize("<" + SCALAR[elem])
            else:
                raise ValueError("Unsupported metadata")
        return result


def read_layout(folder):
    tensors = {}
    headers = []
    for index, (size, aligned, sha256) in enumerate(SHARDS):
        name = f"Qwen4-35B-A3B-UD-IQ1_S-{index+1:05d}-of-00002.gguf"
        path = folder / name
        require(path.stat().st_size == size, "Unexpected size for " + name)
        with path.open("rb") as f:
            data = f.read(aligned)
        require(hashlib.sha256(data).hexdigest() == sha256, "Unexpected header for " + name)
        h = Header(data)
        require(h.number("4s") == b"GGUF" and h.number("I") == 3, "Expected GGUF v3")
        count = h.number("Q")
        meta = h.metadata()
        require(meta["split.no"] == index and meta["split.count"] == 2, "Wrong split")
        if index == 0:
            require(meta["general.architecture"] == "qwen4exp" and meta["qwen4exp.block_count"] == 41
                    and meta["qwen4exp.expert_count"] == 256 and meta["qwen4exp.expert_used_count"] == 8,
                    "Wrong architecture")
        alignment = meta.get("general.alignment", 32)
        require(alignment > 0 and alignment & (alignment-1) == 0, "Bad alignment")
        cursor = 0
        for _ in range(count):
            key = h.text()
            shape = [h.number("Q") for _ in range(h.number("I"))]
            dtype, elements, block = TYPES[h.number("I")]
            offset = h.number("Q")
            require(key not in tensors and offset == cursor and shape[0] % elements == 0, "Bad tensor " + key)
            payload = prod(shape) // elements * block
            tensors[key] = dict(shard=index+1, offset=aligned+offset, shape=shape, type=dtype, size=payload)
            cursor += payload + (-payload % alignment)
        require(h.pos + (-h.pos % alignment) == aligned and aligned + cursor == size, "Bad aligned layout")
        headers.append(dict(name=name, header_bytes=h.pos, data_start=aligned, alignment=alignment,
                            header_sha256=sha256, file_bytes=size, tensors=count))
    require(len(tensors) == 912 and tensors["per_layer_token_embd.weight"]["shard"] == 2, "Wrong tensors")
    experts = []
    for layer in range(40):  # Exclude the auxiliary prediction layer 40 and shared experts.
        for part in ("gate", "up", "down"):
            key = f"blk.{layer}.ffn_{part}_exps.weight"
            item = tensors[key]
            shape = [512, 2048, 256] if part == "down" else [2048, 512, 256]
            require(item["shard"] == 1 and item["shape"] == shape and item["size"] % 256 == 0, key)
            experts.append(dict(name=key, layer=layer, part=part, stride=item["size"]//256, **item))
    return dict(shards=headers, expert_payload_bytes=sum(x["size"] for x in experts), tensors=experts)


class Event(NamedTuple):
    pos: int
    layer: int
    ids: tuple
    pages: int
    absent: int


class Token(NamedTuple):
    turn: int
    pos: int
    phase: str
    terminal: bool


def frames(path):
    with path.open("rb") as f:
        number = 0
        while line := f.readline(65537):
            number += 1
            require(len(line) <= 65536 and line.endswith(b"\n"), f"Truncated or excessive line {number}")
            tag, *fields = line.decode("ascii").split()
            require(tag in ("R", "B", "P", "T", "X", "D"), f"Bad frame {number}")
            values = {}
            for pair in fields:
                key, sep, value = pair.partition("=")
                require(sep and value and key not in values, f"Bad field on line {number}")
                values[key] = value
            yield tag, values, number


def read_trace(path):
    """Validate complete batches without reordering the recorded microbatch/layer traversal."""
    with closing(frames(path)) as stream:
        return validate(stream)


def validate(stream):
    tag, ready, _ = next(stream, (None, {}, 0))
    require(tag == "R" and ready["diag"] == "1" and int(ready["pos"]) == 0, "Need a fresh diagnostic run")
    page = int(ready["page_size"])
    require(page in (4096, 16384, 65536), "Unsupported page size")
    events, tokens = [], []
    turn = pos = 0
    active = False
    for tag, f, line in stream:
        issue = f"Invalid {tag} frame at line {line}"
        if tag == "B":
            require(not active and int(f["pos"]) == pos, issue)
            turn += 1
            active = True
            start, n, limit = pos, int(f["input"]), int(f["limit"])
            require(n > 0 and limit >= 0 and pos + n + limit <= 4096, issue)
            generated, end, eog = 0, start+n, False
            seen = [pos]*40
        require(active and int(f["turn"]) == turn, issue)
        if tag == "B":
            continue
        if tag == "X":
            layer, p = int(f["layer"]), int(f["pos"])
            ids = tuple(map(int, f["ids"].split(",")))
            pages, absent = int(f["pages"]), int(f["absent_pages"])
            require(0 <= layer < 40 and len(ids) == len(set(ids)) == 8 and min(ids) >= 0 and max(ids) < 256, issue)
            require((pages == absent == -1) or (pages > 0 and 0 <= absent <= pages), issue)
            require(pos <= p < (end if pos < end else end+generated), issue)
            if layer == 39:
                require(seen[layer] == pos and (p == end-1 if pos < end else p == pos), issue)
                seen[layer] = p+1
            else:
                require(p == seen[layer], issue)
                seen[layer] += 1
            events.append(Event(p, layer, ids, pages, absent))
            continue
        if tag == "P":
            stop = int(f["pos"])
            require(pos < stop <= end and stop-pos == int(f["n"]) and stop-start == int(f["done"]), issue)
            output = stop == end and limit > 0
            require(seen[:39] == [stop]*39 and seen[39] == (stop if output else pos), issue)
            tokens.extend(Token(turn, p, "prefill", False) for p in range(pos, stop))
            pos, seen = stop, [stop]*40
            continue
        require(pos >= end and tag in ("T", "D"), issue)
        if generated:
            terminal = eog or generated == limit
            require(seen[:39] == [pos+1]*39 and seen[39] == (pos if terminal else pos+1), issue)
            tokens.append(Token(turn, pos, "generation", terminal))
            pos += 1
            seen = [pos]*40
        require(int(f["pos"]) == pos, issue)
        if tag == "T":
            require(not eog and generated < limit and int(f["index"]) == generated+1 and f["eog"] in ("0","1"), issue)
            generated += 1
            eog = f["eog"] == "1"
        else:
            reason = "eog" if eog else ("limit" if limit else "prefill")
            require(f["committed"] == "1" and int(f["generated"]) == generated and (eog or generated == limit)
                    and f["reason"] == reason and int(f["input"]) == n, issue)
            active = False
    require(not active and pos == len(tokens) and turn > 0, "Incomplete diagnostic stream")
    return page, tokens, events


class LRU:
    """Exact whole-object LRU. Every access refreshes one item, without prefetch or pinning."""
    def __init__(self, capacity):
        self.cap, self.used = capacity, 0
        self.cache = OrderedDict()

    def touch(self, key, size):
        if key in self.cache:
            self.cache.move_to_end(key)
            return True
        while self.used + size > self.cap and self.cache:
            self.used -= self.cache.popitem(last=False)[1]
        if size <= self.cap:
            self.cache[key] = size
            self.used += size
        return False


def page_segments(layout, page):
    """Partition the file at every expert's first and past-last page. Never merge tensor gaps."""
    bounds = set()
    spans = [[] for _ in range(40*256)]
    sizes = [0] * len(spans)
    for t in layout["tensors"]:
        for expert in range(256):
            key = t["layer"]*256+expert
            offset = t["offset"] + t["stride"]*expert
            first, stop = offset//page, (offset+t["stride"]+page-1)//page
            sizes[key] += t["stride"]
            spans[key].append((first,stop))
            bounds.update((first,stop))
    cuts = sorted(bounds)
    # Every page in one segment has the same reuse distance because each reference
    # visits the entire segment in ascending order. A partial LRU tail cannot
    # yield a hit on the next ascending scan. Test against a page-by-page oracle.
    segments = []
    for ranges in spans:
        one = []
        for low, high in ranges:
            a, b = bisect_left(cuts,low), bisect_left(cuts,high)
            one.extend((cuts[i],cuts[i+1]-cuts[i]) for i in range(a,b))
        segments.append(one)
    return sizes, segments


@dataclass(slots=True)
class Stats:
    expert_requests: int = 0
    expert_hits: int = 0
    payload_bytes: int = 0
    payload_miss_bytes: int = 0
    page_requests: int = 0
    page_hits: int = 0

    def add(self, stat):
        for name in self.__slots__:
            setattr(self,name,getattr(self,name)+getattr(stat,name))

    def report(self, count, page):
        return dict(tokens=count, expert_requests=self.expert_requests, expert_hits=self.expert_hits,
                    expert_hit_pct=round(self.expert_hits*100/self.expert_requests,6),
                    payload_bytes=self.payload_bytes, payload_miss_bytes=self.payload_miss_bytes,
                    payload_miss_bytes_per_token=round(self.payload_miss_bytes/count,3),
                    page_requests=self.page_requests, page_hits=self.page_hits,
                    page_hit_pct=round(self.page_hits*100/self.page_requests,6),
                    page_miss_bytes=(self.page_requests-self.page_hits)*page,
                    page_miss_bytes_per_token=round((self.page_requests-self.page_hits)*page/count,3))


def replay(layout, page, tokens, events, budgets=BUDGETS):
    sizes, segments = page_segments(layout, page)
    # Two independent simulations at each budget, never a double allocation in the model.
    caches = [(LRU(mib << 20),LRU((mib << 20)//page)) for mib in budgets]
    results = [[Stats() for _ in tokens] for _ in budgets]
    for route in events:
        keys = [route.layer*256 + expert for expert in route.ids]
        payload = sum(sizes[k] for k in keys)
        # Match mincore coverage: each boundary page only once within this X record.
        pieces = dict(piece for k in keys for piece in segments[k])
        total = sum(pieces.values())
        require(route.pages == -1 or route.pages == total, f"Page geometry mismatch at {route.pos}/{route.layer}")
        for (whole,paged), by_token in zip(caches,results):
            s = by_token[route.pos]
            s.expert_requests += len(keys)
            s.payload_bytes += payload
            s.page_requests += total
            if not whole.cap:
                s.payload_miss_bytes += payload
                continue
            for key in keys:
                if whole.touch(key,sizes[key]):
                    s.expert_hits += 1
                else:
                    s.payload_miss_bytes += sizes[key]
            for block,length in pieces.items():
                if paged.touch(block,length):
                    s.page_hits += length
    return results


def reports(page, tokens, results, budgets=BUDGETS):
    by_token, summary = [], []
    for mib, series in zip(budgets,results):
        totals = {}
        for t, s in zip(tokens,series,strict=True):
            by_token.append(dict(mib=mib,turn=t.turn,phase=t.phase,pos=t.pos,terminal=int(t.terminal),**s.report(1,page)))
            phases = [t.phase,"all"]
            if t.phase == "generation":
                phases.append("terminal" if t.terminal else "decode")
            for turn in (t.turn,0):  # 0 denotes the whole stream, preserving the warm state.
                for phase in phases:
                    key = (turn,phase)
                    if key not in totals:
                        totals[key] = [Stats(),0,0.0,0.0]
                    totals[key][0].add(s)
                    totals[key][1] += 1
                    totals[key][2] += s.expert_hits / s.expert_requests
                    totals[key][3] += s.page_hits / s.page_requests
        for (turn,phase),(s,n,expert_pct,page_pct) in sorted(totals.items()):
            summary.append(dict(mib=mib,turn=turn,phase=phase,**s.report(n,page),
                                mean_token_expert_hit_pct=round(100*expert_pct/n,6),
                                mean_token_page_hit_pct=round(100*page_pct/n,6)))
    return by_token, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--models",type=Path,required=True)
    ap.add_argument("--trace",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    require(not args.out.exists(), "Specify a new output directory")
    page,tokens,events = read_trace(args.trace)
    layout = read_layout(args.models)
    results = replay(layout,page,tokens,events)
    per_token,summary = reports(page,tokens,results)
    with args.trace.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    layout.update(page_size=page, trace_sha256=digest, tokens=len(tokens), routes=len(events),
                  simulated_only=True, budgets_mib=BUDGETS)
    args.out.mkdir(parents=True)
    (args.out/"layout.json").write_text(json.dumps(layout,indent=2)+"\n",encoding="utf8")
    for name,rows in [("tokens.csv",per_token),("summary.csv",summary)]:
        with (args.out/name).open("w",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print("Offline simulation only:",len(tokens),"tokens,",len(events),"X records,",page,"bytes per page")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, struct.error) as exc:
        raise SystemExit("Replay failed: " + str(exc))
