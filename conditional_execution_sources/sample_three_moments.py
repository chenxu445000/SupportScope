from pathlib import Path
import csv,gzip,json,math,sys,time
from fractions import Fraction as F
import numpy as np
from scipy.optimize import least_squares
from scipy.special import logsumexp
from mpmath import mp,iv
ROOT=Path(__file__).resolve().parents[2];W=Path(__file__).resolve().parent;PRE=ROOT/'work/review_response_20261112';OUT=ROOT/'outputs/SupportScope_Review_Response_Completed_20261112'
sys.path.insert(0,str(PRE));from setup_task import S,sha
sys.path.insert(0,S['core']);from sketch_enclosure import exact_exponents,_iv
from safe_numeric import fraction_bounds
from build_cache_from_coco import load_predictions
dest=OUT/'RESULTS/C3';assert not (dest/'N3_SAMPLE_RESULTS.csv').exists()
mp.dps=80;iv.prec=192;rng=np.random.default_rng(20261112);eligible=[]
for model in S['models']:
    path=PRE/'RECORDS_PRIVATE/coco'/model/'second-derivative.record.json.gz'
    record=json.loads(gzip.decompress(path.read_bytes()))
    for ci,c in enumerate(record['source_certificate']['categories']):
        for ii,im in enumerate(c['images']):
            for gi,g in enumerate(im['gts']):
                gt=record['gt_metadata'][str(g['id'])]
                if sum(float(v)>0 for v in gt['keypoints'][2::3])==3:
                    eligible.extend((model,ci,ii,sd,gi) for sd in im['pair_statistics'])
    del record
selected=rng.choice(len(eligible),size=min(32,len(eligible)),replace=False);samples=[eligible[int(i)] for i in selected]
def logmom(x):
    x=np.asarray(x);lx=np.log(np.maximum(x,np.finfo(float).tiny))
    return np.asarray([logsumexp(-x)-math.log(3),logsumexp(lx-x)-math.log(3),logsumexp(2*lx-x)-math.log(3)])
def moment_enclosures(x):
    ee=[_iv(F(float(a))) for a in x];terms=[iv.exp(-e) for e in ee]
    return [fraction_bounds(sum((t if k==0 else e**k*t for e,t in zip(ee,terms)),iv.mpf(0))/3) for k in range(3)]
rows=[];private=[];cache={};start=time.monotonic()
for no,(model,ci,ii,sd,gi) in enumerate(samples,1):
    if model not in cache:
        path=PRE/'RECORDS_PRIVATE/coco'/model/'second-derivative.record.json.gz';rec=json.loads(gzip.decompress(path.read_bytes()))
        cfg=S['input_config']['coco_predictions'][model];assert sha(cfg['path'])==cfg['sha256'];pred=load_predictions(Path(cfg['path']));cache[model]=rec,pred
    rec,pred=cache[model];cat=rec['source_certificate']['categories'][ci];im=cat['images'][ii];g=im['gts'][gi];gt=rec['gt_metadata'][str(g['id'])];dt=im['dts'][int(sd)];p=pred[dt['id']-1]
    assert p['image_id']==im['image_id'] and float(p['score'])==float(dt['score'])
    exact=exact_exponents(p['keypoints'],gt,float(g['source_support']));assert len(exact)==3
    ref=np.sort(np.asarray([float(e) for e in exact]));em=[mp.mpf(e.numerator)/e.denominator for e in exact]
    mm=[sum((mp.exp(-e) if k==0 else e**k*mp.exp(-e) for e in em))/3 for k in range(3)]
    target=np.asarray([float(mp.log(m)) if m>0 else math.log(np.finfo(float).tiny) for m in mm]);scale=1+np.abs(target)
    entry=im['pair_statistics'][sd][gi];stored=[(max(F(0),F(entry[0])-F(entry[1])),min(F(1),F(entry[0])+F(entry[1]))),(F(entry[2]),F(entry[3])),(F(entry[4]),F(entry[5]))]
    upper=max(1000.,4*float(np.max(ref))+1);base=max(1e-10,-float(target[0]));bases=[np.asarray([base*.25,base,base*3]),np.asarray([0.,base,base*2]),np.full(3,base),np.asarray([base*.5,base*2,min(upper*.9,base*5)])]
    bases += [10.**rng.uniform(-8,math.log10(upper),3) for _ in range(12)]
    fit=compatible=distinct=0;residuals=[];maxdisp=0.;details=[]
    for index,x0 in enumerate(bases):
        opt=least_squares(lambda x:(logmom(x)-target)/scale,np.clip(x0,0,upper*.999999),bounds=(0,upper),max_nfev=2000,xtol=1e-13,ftol=1e-13,gtol=1e-13)
        x=np.sort(opt.x);res=float(np.max(np.abs((logmom(x)-target)/scale)));residuals.append(res);fitted=res<=1e-10;fit+=fitted
        encl=moment_enclosures(x);ok=all(a<=lo<=hi<=b for (lo,hi),(a,b) in zip(encl,stored));compatible+=ok
        displacement=float(np.max(np.abs(x-ref)/(1+np.abs(ref))));different=displacement>1e-4
        distinct+=bool(ok and different);maxdisp=max(maxdisp,displacement if ok else 0.)
        details.append(dict(start=index,solution=x.tolist(),normalized_residual=res,record_compatible=ok,relative_displacement=displacement,solver_success=bool(opt.success)))
    row=dict(sample=no,dataset='coco',model=model,visible_joints=3,starts=16,numerical_fits=fit,record_compatible_candidates=compatible,distinct_record_compatible_candidates=distinct,min_normalized_residual=min(residuals),max_normalized_residual=max(residuals),max_compatible_relative_displacement=maxdisp,uniqueness='not established by numerical search')
    rows.append(row);private.append(dict(sample=no,reference_errors=ref.tolist(),solver_details=details));print(json.dumps(row),flush=True)
with (dest/'N3_SAMPLE_RESULTS.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(W/'N3_SOLVER_VECTORS_PRIVATE.json').write_text(json.dumps(private,indent=2)+'\n')
status=dict(status='PASS',samples=len(rows),eligible_pairs=len(eligible),starts_per_sample=16,seed=20261112,samples_with_distinct_record_compatible_alternatives=sum(r['distinct_record_compatible_candidates']>0 for r in rows),samples_with_any_record_compatible_candidate=sum(r['record_compatible_candidates']>0 for r in rows),samples_without_an_alternative='no uniqueness inference',exact_moment_uniqueness='NOT proved or disproved by approximate fitting',record_compatibility='192-bit interval moments contained with zero tolerance',seconds=time.monotonic()-start,plan_sha256=sha(OUT/'PLANS/C3_N3_NUMERICAL_DETAILS.txt'),private_solver_vectors='retained locally; no annotation IDs or coordinates released')
(dest/'N3_SAMPLE_STATUS.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status),flush=True)
