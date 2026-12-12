"""Synthetic protocol, exact page oracle, and optional tests on the real split headers."""
import argparse
from collections import OrderedDict
from pathlib import Path
import random
import tempfile
import unittest

import replay_experts as r

MODELS = None


def sample():
    """Two-token prefill, limit, prefill-only continuation, then an early stop."""
    lines = ["R diag=1 page_size=4096 turn=0 pos=0"]

    def block(turn, start, n, output):
        def route(layer, pos):
            lines.append(f"X turn={turn} pos={pos} layer={layer} ids=0,1,2,3,4,5,6,7 pages=-1 absent_pages=-1")
        # Layer-major traversal within a microbatch, never sorted by the replayer.
        for layer in range(39):
            for pos in range(start,start+n):
                route(layer,pos)
        if output:
            route(39,start+n-1)

    lines.append("B turn=1 pos=0 input=2 limit=2")
    block(1,0,2,True)
    lines.extend(["P turn=1 pos=2 n=2 done=2", "T turn=1 pos=2 index=1 eog=0"])
    block(1,2,1,True)
    lines.append("T turn=1 pos=3 index=2 eog=0")
    block(1,3,1,False)
    lines.extend(["D turn=1 pos=4 generated=2 input=2 reason=limit committed=1", "B turn=2 pos=4 input=1 limit=0"])
    block(2,4,1,False)
    lines.extend(["P turn=2 pos=5 n=1 done=1", "D turn=2 pos=5 generated=0 input=1 reason=prefill committed=1",
                  "B turn=3 pos=5 input=1 limit=2"])
    block(3,5,1,True)
    lines.extend(["P turn=3 pos=6 n=1 done=1", "T turn=3 pos=6 index=1 eog=1"])
    block(3,6,1,False)
    lines.append("D turn=3 pos=7 generated=1 input=1 reason=eog committed=1")
    return "\n".join(lines)+"\n"


def trace(text):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/"synthetic.trace"
        path.write_bytes(text.encode("ascii"))
        return r.read_trace(path)


def direct_pages(layout, page, layer, ids):
    result = {}
    for expert in ids:
        for t in layout["tensors"]:
            if t["layer"] != layer:
                continue
            first = t["offset"] + expert*t["stride"]
            end = first+t["stride"]
            for p in range(first//page,(end-1)//page+1):
                result[p] = None
    return list(result)


class ReplayTest(unittest.TestCase):
    def test_protocol(self):
        page,tokens,events = trace(sample())
        self.assertEqual(page,4096)
        self.assertEqual([t.turn for t in tokens],[1,1,1,1,2,3,3])
        self.assertEqual([t.pos for t in tokens if t.terminal],[3,6])
        self.assertEqual([e.pos for e in events if e.layer == 39],[1,2,5])
        self.assertEqual([e.pos for e in events[:4]],[0,1,0,1])
        self.assertEqual(len(events),7*39+3)

    def test_reject_partial_or_changed_routes(self):
        for source,change in [
            ("diag=1","diag=0"), ("page_size=4096","page_size=4000"), ("ids=0,","ids=1,"),
            ("ids=0,","ids=256,"), ("pages=-1","pages=1"), ("X turn=1","X turn=2"),
            ("pos=0 layer=1","pos=0 layer=2"), ("pos=1 layer=39","pos=0 layer=39"),
            ("input=2 limit=2","input=2 limit=0"), ("committed=1","committed=0"),
            ("generated=2","generated=3"), ("reason=eog","reason=limit"),
            ("X turn=1 pos=0 layer=0 ids=0,1,2,3,4,5,6,7 pages=-1 absent_pages=-1\n","")
        ]:
            with self.subTest(change=(source,change)), self.assertRaises(ValueError):
                trace(sample().replace(source,change,1))
        for bad in (sample()[:-1],sample().rsplit("D ",1)[0],sample()+"X turn=3\n"):
            with self.assertRaises(ValueError):
                trace(bad)

    def test_page_order_against_naive_individual_pages(self):
        # All three components are misaligned. Adjacent experts and tensors share pages.
        rng = random.Random(1947)
        sizes = [202752, 233472, 303104]
        layout = {"tensors":[]}
        offset = 608
        for width in sizes:
            layout["tensors"].append({"layer":0,"offset":offset,"stride":width})
            offset += 256*width
        for page in (4096,16384):
            _,segments = r.page_segments(layout,page)
            for capacity in (0,1,7,81,400,2512):
                oracle,fast = OrderedDict(),r.LRU(capacity)
                for _ in range(60):
                    ids = rng.sample(range(27),8)
                    pieces = dict(piece for k in ids for piece in segments[k])
                    expected = direct_pages(layout,page,0,ids)
                    self.assertEqual(expected,[p for k,n in pieces.items() for p in range(k,k+n)])
                    hits = 0
                    for p in expected:
                        if p in oracle:
                            hits += 1
                            oracle.move_to_end(p)
                        else:
                            oracle[p] = None
                            if len(oracle)>capacity:
                                oracle.popitem(last=False)
                    self.assertEqual(hits,sum(n for k,n in pieces.items() if fast.touch(k,n)))
                    self.assertLessEqual(fast.used,capacity)

    def test_byte_budget_and_recency(self):
        cache = r.LRU(100)
        self.assertEqual([cache.touch(k,w) for k,w in [("a",30),("b",40),("a",30),("c",70),("a",30),("b",40)]],
                         [False,False,True,False,True,False])
        self.assertEqual(cache.used,70)

    def test_recorded_pages_checked(self):
        layout = {"tensors":[dict(layer=0,offset=608,stride=4096)]}
        tokens = [r.Token(1,0,"generation",False)]
        event = r.Event(0,0,tuple(range(8)),9,1)
        result = r.replay(layout,4096,tokens,[event],(0,))
        self.assertEqual(result[0][0].page_requests,9)
        with self.assertRaises(ValueError):
            r.replay(layout,4096,tokens,[event._replace(pages=8)],(0,))

    def test_actual_files(self):
        if MODELS is None:
            self.skipTest("Supply --models DIR for both local headers")
        layout = r.read_layout(MODELS)
        self.assertEqual([s["data_start"] for s in layout["shards"]],[11006560,192])
        self.assertEqual(layout["expert_payload_bytes"],7398752256)
        self.assertEqual(len(layout["tensors"]),120)
        sizes,_ = r.page_segments(layout,4096)
        self.assertEqual(sizes,[679936]*(24*256)+[729088]*(8*256)+[843776]*(8*256))
        page,tokens,events = trace(sample())
        for length,counts in [(4096,[1331,1427,1651]),(16384,[335,359,415])]:
            _,segments = r.page_segments(layout,length)
            for layer,n in zip((0,24,39),counts):
                ids = range(8)
                pieces = dict(piece for k in ids for piece in segments[layer*256+k])
                self.assertEqual(sum(pieces.values()),n)
                self.assertEqual([p for k,w in pieces.items() for p in range(k,k+w)],direct_pages(layout,length,layer,ids))
        rows,summary = r.reports(page,tokens,r.replay(layout,page,tokens,events))
        for item in rows:
            self.assertEqual(item["expert_requests"],320 if item["pos"] in (1,2,5) else 312)
            if item["mib"] == 0:
                self.assertEqual(item["expert_hit_pct"],0)
                self.assertEqual(item["payload_miss_bytes"],item["payload_bytes"])
            elif item["pos"] >= 2:  # The repeated 320 experts fit in 256 MiB, even across turns.
                self.assertEqual(item["expert_hit_pct"],100)
                self.assertEqual(item["page_miss_bytes"],0)
        self.assertEqual({s["mib"] for s in summary},set(r.BUDGETS))
        for row in summary:
            if row["phase"] == "all" and row["turn"] == 0 and row["mib"]:
                self.assertEqual(row["tokens"],7)
                self.assertEqual(row["payload_miss_bytes"],7398752256//32)
                self.assertAlmostEqual(row["mean_token_expert_hit_pct"],100*(5+312/320)/7,places=5)
                self.assertNotEqual(row["mean_token_expert_hit_pct"],row["expert_hit_pct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--models",type=Path)
    MODELS = parser.parse_args().models
    unittest.main(argv=["test_replay_experts"],verbosity=2)
