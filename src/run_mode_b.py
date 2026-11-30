"""Isolated source-only CLI. Only bundle, K, destination are accepted."""
import argparse, gzip, hashlib, json, os, sys
from pathlib import Path
from mode_b import mode_b_source_only

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--output',type=Path,required=True)
    a.add_argument('--target-F',type=Path,required=True,help='Explicit declared target evaluator descriptor F')
    a.add_argument('--K',type=int,default=4)
    a=a.parse_args()
    source=a.source.resolve();output=a.output.resolve();target_F_path=a.target_F.resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    reads=[];denied=[]
    # Imports complete. After this point ALL Python file opens must be source input,
    # its gzip wrapper, the declared output or this access report. No history paths.
    access=output.with_suffix('.access.json')
    def audit(event,args):
        if event!='open':return
        raw,mode,flags=args
        if isinstance(raw,int):return
        path=Path(os.fsdecode(raw)).resolve()
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR))
        allowed=path in ({output,access} if writing else {source,target_F_path})
        if not allowed:
            denied.append(str(path))
            raise PermissionError('source-only I/O guard rejected '+str(path))
        if not writing:reads.append(str(path))
    sys.addaudithook(audit)
    # An executable negative test of the guard, using a path that cannot be an input.
    try:
        open(source.parent/'FORBIDDEN_raw_predictions.jsonl','rb')
    except PermissionError:pass
    else:raise AssertionError('source-only guard did not enforce isolation')
    blob=source.read_bytes();bundle=json.loads(gzip.decompress(blob))
    target_F=json.loads(target_F_path.read_text())
    result=mode_b_source_only(bundle,a.K,target_evaluator_F=target_F)
    result['source_bundle_sha256']=hashlib.sha256(blob).hexdigest()
    output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    access.write_text(json.dumps(dict(guard='Python audit-hook allowlist; no native untrusted code executed',
       reads=reads,denied_probe=denied,only_source_read=set(reads)=={str(source),str(target_F_path)},allowed_inputs=[str(source),str(target_F_path)]),indent=2)+'\n')
    print(json.dumps(dict(model=bundle['model'],K=a.K,aggregates=result['aggregates'])),flush=True)

if __name__=='__main__':main()
