"""Source-only command line wrapper. The certification core is unchanged."""
import argparse, gzip, hashlib, json, os, sys
from pathlib import Path
from mode_b import mode_b_source_only

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--evaluator",type=Path,required=True)
    p.add_argument("--rule",choices=["bbox053","bbox","explicit"],default="bbox053")
    p.add_argument("--supports",type=Path,help="complete GT-ID to target-support JSON for explicit rule")
    p.add_argument("--K",type=int,default=4)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();inputs={a.source.resolve(),a.evaluator.resolve()}
    if a.supports:inputs.add(a.supports.resolve())
    out=a.output.resolve();out.parent.mkdir(parents=True,exist_ok=True)
    def guard(event,args):
        if event!="open":return
        raw,mode,flags=args
        if isinstance(raw,int):return
        path=Path(os.fsdecode(raw)).resolve()
        writing=(isinstance(mode,str) and any(c in mode for c in "wax+")) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR))
        if path not in ({out} if writing else inputs):raise PermissionError("source-only input guard")
    sys.addaudithook(guard)
    blob=a.source.read_bytes();data=json.loads(gzip.decompress(blob) if a.source.suffix==".gz" else blob)
    f=json.loads(a.evaluator.read_text())
    # Anonymous transports omit the host-bound descriptor; restore only with the exact supplied F.
    if data.get("transport_schema")=="supportscope-anonymous-source-transport-v1":
        if f["F_sha256"]!=data["original_F_identifier"]:raise ValueError("historical evaluator descriptor required")
        original=data;data=original["source_bundle"]
        data["source_contract"]["source_evaluator_F"]=f
        reconstructed=json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        if hashlib.sha256(reconstructed).hexdigest()!=original["original_uncompressed_sha256"]:raise ValueError("restored cache content hash mismatch")
    kw={"target_evaluator_F":f};rule="bbox053/scored/target-support"
    if a.rule!="bbox053":
        rule="explicit"
        if a.rule=="explicit":
            if not a.supports:p.error("--supports is required with explicit")
            target=json.loads(a.supports.read_text())
        else:
            target={k:float(g["bbox"][2])*float(g["bbox"][3]) if g["num_keypoints"]>0 and not g["iscrowd"] else float(g["area"]) for k,g in data["gt_metadata"].items()}
        kw["target_supports"]=target
    try:
        result=mode_b_source_only(data,a.K,rule,**kw)
    except Exception as exc:
        out.write_text(json.dumps({"status":"no_certificate","error_type":type(exc).__name__,"reason":str(exc)},indent=2)+"\n")
        print("No certificate: "+str(exc),file=sys.stderr);return 2
    result["input_sha256"]=hashlib.sha256(blob).hexdigest()
    out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(result["aggregates"],sort_keys=True));return 0
