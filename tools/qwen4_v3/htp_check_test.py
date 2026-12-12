"""Host-only fixtures for the b13171 batch parser. Contains no captured device data."""
from pathlib import Path
import tempfile
from htp_check import read_profile

def test():
    tensors = {"output.weight": ([2048,248320],14,0)}
    for layer in range(22,26):
        tensors[f"blk.{layer}.ffn_gate_exps.weight"] = ([2048,512,48],11,0)
        tensors[f"blk.{layer}.ffn_up_exps.weight"] = ([2048,512,48],11,0)
        tensors[f"blk.{layer}.ffn_down_exps.weight"] = ([512,2048,48],12,0)
    ops = {k:"MUL_MAT" if k=="output.weight" else "MUL_MAT_ID" for k in tensors}

    def packet(n, device="HTP0"):
        return f"ggml-hex: {device} profile-op OPBATCH|----|n-ops {n}|----|----|----|usec 132 cycles 1234 start 777 mhz 200.2"
    def bench(name, n=1):
        return f"bench {name} {n} -1 4444567 999 9000"
    def op(weights, device="HTP0", code="MUL_MAT_ID", cycles=432):
        names=[]; cols=[]; types=[]; steps=[]
        for w in weights:
            wt=w.removeprefix("HTP0#").removesuffix("#0")
            shape,dt,_ = tensors[wt]
            names.append(w)
            cols.append(":".join(map(str,shape+([1] if len(shape)==3 else []))))
            types.append({11:"q3_K",12:"q4_K",13:"q5_K",14:"q6_K",0:"f32"}[dt])
            steps.append("110:128")
        return (f"ggml-hex: {device} profile-op {code}|{' x '.join(names)} x inputs -> result|"
                f"{' x '.join(cols)} x 2048:2 -> 512:2|{' x '.join(types)} x f32 -> f32|"
                f"{' x '.join(steps)} x 4:8192 -> 4:2048|hvx-tiled nhvx 4 vtcm 1024|"
                f"usec 0 cycles {cycles} start 1 mhz 0.0")
    prefix = [bench("start"),"session allocation accel_layers=19 safe_host=1",
              "load_tensors: layer  23 assigned to device HTP0, is_swa = 0",
              "load_tensors: layer  40 assigned to device HTP0, is_swa = 0",
              packet(1),op(["blk.25.ffn_up_exps.weight"]),bench("ready"),bench("begin")]
    w = "blk.22.ffn_gate_exps.weight"
    frames = [packet(4),op([w]),op([w]),op(["blk.24.ffn_up_exps.weight"],cycles=0),
              op(["blk.23.ffn_gate_exps.weight"],code="GET_ROWS"),
              bench("prefill"),bench("sample"),
              packet(2),packet(1,"HTP1"),
              op(["HTP0#"+w+"#0","blk.22.ffn_up_exps.weight"],code="MUL_MAT_ID_NX"),
              op(["blk.22.ffn_down_exps.weight"],"HTP1"),
              op(["output.weight"],code="MUL_MAT"),bench("end")]
    with tempfile.TemporaryDirectory() as temp:
        p = Path(temp)/"fixture.log"
        def run(lines, exit_code=0, codec="utf-8"):
            p.write_text("\n".join(lines)+"\n",encoding=codec)
            return read_profile(p,exit_code,list(range(22,40)),19,tensors,ops)
        for codec in ("utf-8","utf-16"):
            doc = run(prefix+frames,codec=codec)
            assert doc["observed_matrix_blocks"]==[22]
            assert doc["counters"]["zero_cycle_ops"]==1
            assert doc["counters"]["outside_generation_ops"]==1
            assert doc["phases"]["prefill"]["matrix_op_hits_per_layer"]=={22:2}
            assert doc["phases"]["prefill"]["expert_gate_up_down_layers"]==[]
            assert doc["phases"]["decode"]["expert_gate_up_down_layers"]==[22]
            assert doc["phases"]["decode"]["output_weight_hits"]=={"output.weight":1}
        bad = [
            (prefix+frames,1),
            (prefix+frames[:-1],0),
            (prefix+frames+["ggml-hex: HTP0 dspcall : dsp-rsp ERROR"],0),
            (prefix+frames+["ggml-hex: HTP0 profile-op broken"],0),
            (prefix+frames+[packet(2),op([w])],0),
            (prefix+frames+[op([w])],0),
            (prefix+[packet(1),op([w]).replace("q3_K","q4_K")]+frames,0),
            (prefix+[packet(1),op([w]).replace("2048:512","2048:1024")]+frames,0),
            (prefix+[op([w]).replace("profile-op","supports-op"),bench("sample"),bench("end")],0),
            (prefix+[op([w]).replace("profile-op","execute-op"),bench("sample"),bench("end")],0),
            (prefix+[packet(1),op([w],cycles=0),bench("sample"),bench("end")],0),
            (prefix+[packet(2),op([w]),bench("sample"),bench("end")],0),
            (prefix+frames+prefix+frames,0),
        ]
        for i,(lines,code) in enumerate(bad):
            try: run(lines,code)
            except ValueError: pass
            else: raise AssertionError(f"failed to reject invalid fixture {i}")
    print("PASS: 2 encodings +",len(bad),"rejection cases")

if __name__=="__main__":
    test()
