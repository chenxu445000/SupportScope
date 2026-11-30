"""Batched outward binary64 candidate enclosures; truth is validation-only."""
from fractions import Fraction as F
from collections import Counter
import math,time
import numpy as np
from record_design_bounds import float_down,float_up

NEG=-np.inf;POS=np.inf
def down(x):return np.nextafter(x,NEG)
def up(x):return np.nextafter(x,POS)
def point(x):return np.asarray(x),np.asarray(x)
def exact(x):return np.asarray(float_down(x)),np.asarray(float_up(x))
def add(a,b):return down(a[0]+b[0]),up(a[1]+b[1])
def sub(a,b):return down(a[0]-b[1]),up(a[1]-b[0])
def mul(a,b):
    t=np.stack(np.broadcast_arrays(a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]))
    return down(np.min(t,axis=0)),up(np.max(t,axis=0))
def square(a):
    p=a[0]*a[0];q=a[1]*a[1]
    return np.maximum(0.,np.where((a[0]<=0)&(a[1]>=0),0.,down(np.minimum(p,q)))),up(np.maximum(p,q))
def sqrt(a):return np.maximum(0.,down(np.sqrt(np.maximum(0.,a[0])))),up(np.sqrt(np.maximum(0.,a[1])))
def summarized(v):
    if not v:return dict(count=0,median=None,p95=None,max=None)
    a=np.asarray(v);return dict(count=len(v),median=float(np.median(a)),p95=float(np.quantile(a,.95)),max=float(np.max(a)))
def rr(ee,factor):
    lo=np.asarray(ee)[:,:,0];hi=np.asarray(ee)[:,:,1]
    a=mul((lo,hi),exact(factor));return np.maximum(0.,a[0]),a[1]
def filter_boxes(boxes,valid,centers,radii):
    for g,r in zip(centers,radii):
        dx=sub((boxes[0],boxes[1]),point(g[0]));dy=sub((boxes[2],boxes[3]),point(g[1]));dd=add(square(dx),square(dy))
        ok=np.any((dd[1][:,:,None]>=r[0][:,None,:])&(dd[0][:,:,None]<=r[1][:,None,:]),axis=2)
        valid &= ok
    return valid

def batch_locations(centers,radii):
    nd=radii[0][0].shape[0];g0=centers[0]
    index=max(range(len(centers)),key=lambda j:(F(centers[j][0])-F(g0[0]))**2+(F(centers[j][1])-F(g0[1]))**2)
    g1=centers[index];vx=F(g1[0])-F(g0[0]);vy=F(g1[1])-F(g0[1]);d2=vx*vx+vy*vy
    if not d2:return None
    r0=radii[0];r1=radii[index]
    a=r0[0][:,:,None],r0[1][:,:,None];b=r1[0][:,None,:],r1[1][:,None,:]
    t=mul(add(sub(a,b),exact(d2)),exact(F(1)/(2*d2)))
    h2=sub(mul(a,exact(1/d2)),square(t));h=sqrt(h2)
    bx=add(point(g0[0]),mul(t,exact(vx)));by=add(point(g0[1]),mul(t,exact(vy)))
    xx=[];yy=[]
    for sign in [-1,1]:
        xx.append(add(bx,mul(h,exact(-sign*vy))));yy.append(add(by,mul(h,exact(sign*vx))))
    shape=(nd,-1)
    boxes=[np.concatenate([x[k].reshape(shape) for x in xx],axis=1) for k in [0,1]]+[np.concatenate([y[k].reshape(shape) for y in yy],axis=1) for k in [0,1]]
    valid=np.concatenate([(h2[1]>=0).reshape(shape)]*2,axis=1)
    valid=filter_boxes(boxes,valid,centers,radii)
    return boxes,valid

def analyze(record,predictions,vars_,limited=False,progress=None):
    counts=Counter();checks=Counter();errors={k:[] for k in ['one_candidate','two_candidates','more_than_two_candidates']};diams=[];start=time.monotonic();ni=0
    for cat in record['source_certificate']['categories']:
        for im in cat['images']:
            ids=list(im['pair_statistics']);nd=len(ids)
            if not nd:
                ni+=1
                continue
            gt=[]
            for gi,g in enumerate(im['gts']):
                m=record['gt_metadata'][str(g['id'])];vis=[j for j in range(17) if float(m['keypoints'][3*j+2])>0]
                if not vis or (limited and len(vis)>3):continue
                es=np.asarray([im['pair_statistics'][sd][gi][1] for sd in ids],dtype=float)
                gt.append((gi,g,m,vis,es))
            # Entire record-only reconstruction is done before validation points.
            reconstructed=[]
            for j in range(17):
                anchors=[x for x in gt if j in x[3]]
                if not anchors:reconstructed.append(('none',None));continue
                centers=[(float(x[2]['keypoints'][3*j]),float(x[2]['keypoints'][3*j+1])) for x in anchors]
                radii=[rr(x[4],2*vars_[j]*(F(float(x[1]['source_support']))+F(1,2**52))) for x in anchors]
                result=batch_locations(centers,radii) if len(anchors)>=2 else None
                if result is None:reconstructed.append(('circle',(centers,radii)))
                else:reconstructed.append(('finite',result))
            original=[]
            for sd in ids:
                d=im['dts'][int(sd)];p=predictions[d['id']-1]
                assert p['image_id']==im['image_id'] and p['category_id']==cat['category_id'] and float(p['score'])==float(d['score'])
                original.append(np.asarray(p['keypoints'],dtype=float).reshape(17,3)[:,:2])
            truth=np.asarray(original);counts['detections']+=nd;counts['joints']+=17*nd;checks['detection_identities_verified']+=nd
            for j,(kind,result) in enumerate(reconstructed):
                if kind=='none':counts['no_bounded_localization']+=nd;continue
                if kind=='circle':
                    centers,radii=result
                    # Zero-radius degeneracy only when every raw radius upper
                    # endpoint is zero; all other unions remain continuous.
                    counts['circle_or_continuum']+=nd
                    continue
                boxes,valid=result
                for d in range(nd):
                    b=np.stack([x[d,valid[d]] for x in boxes],axis=1)
                    b=np.unique(b,axis=0)
                    assert len(b),'All multiset location candidates rejected'
                    catname='one_candidate' if len(b)==1 else 'two_candidates' if len(b)==2 else 'more_than_two_candidates'
                    counts[catname]+=1;p=truth[d,j]
                    enclosed=(b[:,0]<=p[0])&(p[0]<=b[:,1])&(b[:,2]<=p[1])&(p[1]<=b[:,3])
                    assert np.any(enclosed),'True point outside every multiset candidate enclosure'
                    checks['finite_joint_truth_enclosed']+=1
                    mx=b[:,0]/2+b[:,1]/2;my=b[:,2]/2+b[:,3]/2
                    errors[catname].append(float(np.min(np.hypot(mx-p[0],my-p[1]))))
                    if len(b)==1:diams.append(float(np.hypot(b[0,1]-b[0,0],b[0,3]-b[0,2])))
            ni+=1
            if progress and ni%500==0:progress(dict(images=ni,joints=counts['joints']))
    cats=['one_candidate','two_candidates','more_than_two_candidates','circle_or_continuum','no_bounded_localization']
    for c in cats:counts[c]+=0
    assert sum(counts[c] for c in cats)==counts['joints']
    return dict(counts=dict(counts),percentages={c:100*counts[c]/counts['joints'] for c in cats},checks=dict(checks),errors_pixels={c:summarized(v) for c,v in errors.items()},one_candidate_diameter_pixels=summarized(diams),zero_tolerance_validation=True,elapsed_seconds=time.monotonic()-start,scope='per-joint radius-union attack; outward binary64 enclosures, both circle intersections, all remaining anchors; oracle-granted multiset for n<=3 only' if limited else 'per-joint unlabeled multiset attack; outward binary64 enclosures, both circle intersections, all remaining anchors')
