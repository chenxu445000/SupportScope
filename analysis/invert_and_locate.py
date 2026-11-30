"""Interval-safe sparse-joint inversion; predictions are validation-only."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from collections import Counter
import math,time
from mpmath import iv

iv.prec=192
EPS=F(1,2**52)
def fr_mpf(t):
    sign,man,exponent,bc=t
    n=-man if sign else man
    return F(n*2**exponent) if exponent>=0 else F(n,2**(-exponent))
def bounds(x):return fr_mpf(x._mpi_[0]),fr_mpf(x._mpi_[1])
def num(x):return iv.mpf(x.numerator)/x.denominator
def interval(a,b):
    return iv.mpf([num(a).a,num(b).b])
def sqrt_bounds(lo,hi):return bounds(iv.sqrt(interval(max(F(0),lo),max(F(0),hi))))
def log_errors(xlo,xhi):
    assert F(0)<=xlo<=xhi<=1
    if xhi==0:return F(0),None
    elo=max(F(0),-bounds(iv.log(num(xhi)))[1])
    ehi=None if xlo==0 else -bounds(iv.log(num(xlo)))[0]
    return elo,ehi

@lru_cache(maxsize=32768)
def hb(t):
    if t==0:return F(0),F(0)
    x=num(t);return bounds(-x*iv.log(x)-(1-x)*iv.log(1-x))
LN2=bounds(iv.log(iv.mpf(2)))
def inv_hb(z,upper=False):
    if z<=0:return F(0)
    if upper and z>=LN2[0]:return F(1,2)
    lo,hi=F(0),F(1,2)
    for _ in range(110):
        mid=(lo+hi)/2;a,b=hb(mid)
        if b<z:lo=mid
        elif a>z:hi=mid
        else:break
    return hi if upper else lo

def invert(entry,n,fmt):
    q,eps=F(entry[0]),F(entry[1]);ql=max(F(0),q-eps);qh=min(F(1),q+eps)
    assert 0<=ql<=qh<=1
    if n==1:return [log_errors(ql,qh)]
    assert n==2 and fmt=='sensitivity'
    dl,dh=F(entry[2]),F(entry[3]);assert 0<=dl<=dh
    # D <= sqrt(Q) follows from -x log(x) <= sqrt(x) and concavity
    # of sqrt. This elementary lower bound keeps positive-D cases defined.
    ql=max(ql,dl*dl)
    if ql<=0:return [(F(0),None),(F(0),None)]
    B=bounds(interval(dl,dh)/interval(ql,qh)+iv.log(2*interval(ql,qh)))
    blo=max(F(0),B[0]);bhi=min(LN2[1],B[1]);assert blo<=bhi,('inconsistent two-moment interval',float(blo),float(bhi))
    tl=inv_hb(blo);th=inv_hb(bhi,True)
    small_x=(max(F(0),2*ql*tl),min(F(1),2*qh*th))
    large_x=(max(F(0),2*ql*(1-th)),min(F(1),2*qh*(1-tl)))
    assert small_x[0]<=small_x[1] and large_x[0]<=large_x[1]
    # Error order is reversed from x order. Both label assignments remain.
    return [log_errors(*large_x),log_errors(*small_x)]

def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def sub(a,b):return a[0]-b[0],a[1]-b[1]
def dot(a,b):return a[0]*b[0]+a[1]*b[1]
def times(c,a):
    p,q=c*a[0],c*a[1];return min(p,q),max(p,q)
def plus(a,b):return a[0]+b[0],a[1]+b[1]
def minus(a,b):return a[0]-b[1],a[1]-b[0]
def square(a):
    lo,hi=a;return (F(0) if lo<=0<=hi else min(lo*lo,hi*hi),max(lo*lo,hi*hi))
def contains(interval_,x):return interval_[0]<=x and (interval_[1] is None or x<=interval_[1])
def d2box(box,g):
    xx=square((box[0][0]-g[0],box[0][1]-g[0]));yy=square((box[1][0]-g[1],box[1][1]-g[1]));return plus(xx,yy)
def intersects_radius(box,anchor,radius):
    lo,hi=d2box(box,anchor['g']);return hi>=radius[0] and (radius[1] is None or lo<=radius[1])
def geometry(anchors):
    if not anchors:return -1,[]
    a=anchors[0];b=max(anchors,key=lambda r:dot(sub(r['g'],a['g']),sub(r['g'],a['g'])))
    v=sub(b['g'],a['g'])
    if v==(0,0):return 0,[a]
    c=max(anchors,key=lambda r:abs(cross(v,sub(r['g'],a['g']))))
    return (1,[a,b]) if cross(v,sub(c['g'],a['g']))==0 else (2,[a,b,c])

def solve_branch(anchors,radii):
    finite=[dict(a,ri=i) for i,(a,r) in enumerate(zip(anchors,radii)) if r[1] is not None]
    rank,selected=geometry(finite)
    if rank<0:return dict(kind='unbounded',boxes=[])
    a=selected[0];r0=radii[a['ri']]
    if rank==0:
        # Intersect every same-center radius; disjoint alternatives are infeasible.
        lo=max(r[0] for aa,r in zip(anchors,radii) if aa['g']==a['g'])
        hi=min(r[1] for aa,r in zip(anchors,radii) if aa['g']==a['g'] and r[1] is not None)
        if lo>hi:return dict(kind='empty',boxes=[])
        rr=sqrt_bounds(lo,hi);g=a['g'];box=((g[0]-rr[1],g[0]+rr[1]),(g[1]-rr[1],g[1]+rr[1]))
        if any(not intersects_radius(box,aa,r) for aa,r in zip(anchors,radii)):return dict(kind='empty',boxes=[])
        if hi==0:return dict(kind='finite',boxes=[box])
        return dict(kind='circle',boxes=[box])
    b=selected[1];r1=radii[b['ri']];v=sub(b['g'],a['g']);d2=dot(v,v)
    nd=dot(b['g'],b['g'])-dot(a['g'],a['g']);rhs1=plus((nd,nd),minus(r0,r1))
    if rank==2:
        c=selected[2];r2=radii[c['ri']];u=sub(c['g'],a['g']);nc=dot(c['g'],c['g'])-dot(a['g'],a['g']);rhs2=plus((nc,nc),minus(r0,r2))
        det=4*cross(v,u)
        box=(plus(times(2*u[1]/det,rhs1),times(-2*v[1]/det,rhs2)),plus(times(-2*u[0]/det,rhs1),times(2*v[0]/det,rhs2)))
        boxes=[box]
    else:
        # p=a+t*v +/- h*perp(v); both signs are retained with interval bounds.
        t=times(F(1,2)/d2,plus((d2,d2),minus(r0,r1)))
        h2=minus(times(1/d2,r0),square(t))
        if h2[1]<0:return dict(kind='empty',boxes=[])
        hh=sqrt_bounds(max(F(0),h2[0]),h2[1]);base=(plus((a['g'][0],a['g'][0]),times(v[0],t)),plus((a['g'][1],a['g'][1]),times(v[1],t)))
        boxes=[]
        for sign in [-1,1]:boxes.append((plus(base[0],times(-sign*v[1],hh)),plus(base[1],times(sign*v[0],hh))))
    boxes=[box for box in boxes if all(intersects_radius(box,aa,r) for aa,r in zip(anchors,radii))]
    return dict(kind='finite' if boxes else 'empty',boxes=boxes)

def locate(anchors):
    if not anchors:return dict(category='no_bounded_localization',reason='no_sparse_joint_constraint',boxes=[],branches=0)
    boxes=[];circle=False;unbounded=False;branches=0
    for radii in product(*(a['options'] for a in anchors)):
        branches+=1;result=solve_branch(anchors,radii)
        if result['kind']=='unbounded':unbounded=True
        if result['kind']=='circle':circle=True
        boxes+=result['boxes']
    # Exact duplicate interval boxes are identical candidates, not new locations.
    boxes=list(dict.fromkeys(boxes))
    if unbounded:return dict(category='no_bounded_localization',reason='unbounded_inverse_branch',boxes=boxes,branches=branches)
    if circle:return dict(category='circle_or_continuum',reason='one_center_or_unresolved_circle_branch',boxes=boxes,branches=branches)
    if not boxes:raise RuntimeError('STOP: all record-only reconstruction candidates rejected')
    return dict(category='one_candidate' if len(boxes)==1 else 'two_candidates' if len(boxes)==2 else 'more_than_two_candidates',reason='finite_candidate_enclosures',boxes=boxes,branches=branches)

def summary(v):
    if not v:return dict(count=0,median=None,p95=None,max=None)
    a=sorted(v);n=len(a);q=(n-1)*.95;i=int(q)
    return dict(count=n,median=(a[n//2] if n%2 else (a[n//2-1]+a[n//2])/2),p95=a[i]+(q-i)*(a[min(i+1,n-1)]-a[i]),max=max(a))

def analyze(record,predictions,vars_,fmt,progress=None):
    assert record['record_format']==('R0' if fmt=='OKS' else 'R1')
    counts=Counter();checks=Counter();reasons=Counter();oneerr=[];twoerr=[];multierr=[];diam=[];start=time.monotonic();images=0
    for cat in record['source_certificate']['categories']:
        for im in cat['images']:
            meta=[]
            for gi,g in enumerate(im['gts']):
                gt=record['gt_metadata'][str(g['id'])];vis=[j for j in range(17) if float(gt['keypoints'][3*j+2])>0]
                if len(vis)==1 or (fmt=='sensitivity' and len(vis)==2):
                    factors={j:2*vars_[j]*(F(float(g['source_support']))+EPS) for j in vis}
                    centers={j:(F(float(gt['keypoints'][3*j])),F(float(gt['keypoints'][3*j+1]))) for j in vis}
                    meta.append(dict(gi=gi,vis=vis,factors=factors,centers=centers))
            for sd,stats in im['pair_statistics'].items():
                if not meta:
                    dt=im['dts'][int(sd)];pred=predictions[dt['id']-1]
                    assert pred['image_id']==im['image_id'] and pred['category_id']==cat['category_id'] and float(pred['score'])==float(dt['score'])
                    checks['detection_identities_verified']+=1
                    counts['detections']+=1;counts['joints']+=17;counts['no_bounded_localization']+=17;reasons['no_sparse_joint_constraint']+=17;continue
                anchors=[[] for _ in range(17)];inferred=[]
                for m in meta:
                    es=invert(stats[m['gi']],len(m['vis']),fmt);inferred.append((m,es));checks['sparse_pairs_inverted']+=1
                    if len(m['vis'])==1:checks['one_joint_pairs']+=1
                    else:checks['two_joint_pairs_both_orders_retained']+=1
                    if any(e[1] is None for e in es):checks['pairs_with_unbounded_error_option']+=1
                    for j in m['vis']:
                        opts=list(dict.fromkeys((m['factors'][j]*e[0],None if e[1] is None else m['factors'][j]*e[1]) for e in es))
                        anchors[j].append(dict(g=m['centers'][j],options=opts))
                # No validation coordinate has been read by the reconstruction.
                recs=[locate(aa) for aa in anchors]
                dt=im['dts'][int(sd)];pred=predictions[dt['id']-1]
                assert pred['image_id']==im['image_id'] and pred['category_id']==cat['category_id'] and float(pred['score'])==float(dt['score'])
                checks['detection_identities_verified']+=1
                points=[(F(float(pred['keypoints'][3*j])),F(float(pred['keypoints'][3*j+1]))) for j in range(17)]
                for m,es in inferred:
                    true=[]
                    for j in m['vis']:
                        d=sub(points[j],m['centers'][j]);true.append(dot(d,d)/m['factors'][j])
                    if len(true)==1:ok=contains(es[0],true[0])
                    else:ok=(contains(es[0],true[0]) and contains(es[1],true[1])) or (contains(es[1],true[0]) and contains(es[0],true[1]))
                    assert ok,'STOP: true exponent outside inverted moment candidates'
                    checks['pair_truth_validation_passed']+=1
                counts['detections']+=1
                for j,r in enumerate(recs):
                    counts['joints']+=1;counts[r['category']]+=1;reasons[r['reason']]+=1
                    if r['category'] in ['one_candidate','two_candidates','more_than_two_candidates']:
                        p=points[j];cover=[box for box in r['boxes'] if box[0][0]<=p[0]<=box[0][1] and box[1][0]<=p[1]<=box[1][1]]
                        assert cover,'STOP: true point outside every finite candidate enclosure'
                        checks['finite_joint_truth_enclosed']+=1
                        err=min(math.hypot(float((box[0][0]+box[0][1])/2)-float(p[0]),float((box[1][0]+box[1][1])/2)-float(p[1])) for box in r['boxes'])
                        (oneerr if r['category']=='one_candidate' else twoerr if r['category']=='two_candidates' else multierr).append(err)
                        if r['category']=='one_candidate':diam.append(math.hypot(float(r['boxes'][0][0][1]-r['boxes'][0][0][0]),float(r['boxes'][0][1][1]-r['boxes'][0][1][0])))
            images+=1
            if progress and images%1000==0:progress(dict(images=images,joints=counts['joints']))
    cats=['one_candidate','two_candidates','more_than_two_candidates','circle_or_continuum','no_bounded_localization']
    for k in cats:counts[k]+=0
    assert sum(counts[k] for k in cats)==counts['joints'] and counts['joints']==17*counts['detections']
    assert checks['sparse_pairs_inverted']==checks['pair_truth_validation_passed']
    return dict(format=fmt,counts=dict(counts),percentages={k:100*counts[k]/counts['joints'] for k in cats},
        checks=dict(checks),reasons=dict(reasons),one_candidate_error_pixels=summary(oneerr),two_candidate_min_error_pixels=summary(twoerr),more_candidate_min_error_pixels=summary(multierr),one_candidate_diameter_pixels=summary(diam),
        zero_tolerance_enclosure_validation=True,elapsed_seconds=time.monotonic()-start,
        scope='one-joint OKS / one-and-two-joint sensitivity attack only; finite interval candidate enclosures, not exact real-point uniqueness or privacy guarantee')

def preflight():
    # Exact synthetic errors, then outward Q/D enclosures, never real predictions.
    tests=[]
    for ee in [[F(1,5)],[F(1,5),F(7,5)],[F(2),F(2)],[F(1,10),F(40)]]:
        q=sum([iv.exp(-num(e)) for e in ee],iv.mpf(0))/len(ee)
        d=sum([num(e)*iv.exp(-num(e)) for e in ee],iv.mpf(0))/len(ee)
        ql,qh=bounds(q);dl,dh=bounds(d);mid=float((ql+qh)/2);eps=max(abs(F(mid)-ql),abs(F(mid)-qh))+F(1,2**48)
        def down(x):
            f=float(x);return math.nextafter(f,-math.inf) if F(f)>x else f
        def up(x):
            f=float(x);return math.nextafter(f,math.inf) if F(f)<x else f
        inv=invert([mid,float(eps),down(dl),up(dh)],len(ee),'sensitivity')
        assert contains(inv[0],min(ee))
        if len(ee)==2:assert contains(inv[1],max(ee))
        tests.append(dict(visible_joints=len(ee),both_errors_enclosed=True))
    def anchor(x,y,opts):return dict(g=(F(x),F(y)),options=opts)
    p=(F(1),F(1));aa=[]
    for x,y in [(0,0),(4,0),(0,3)]:
        d=(p[0]-x)**2+(p[1]-y)**2;aa.append(anchor(x,y,[(d,d)]))
    assert locate(aa)['category']=='one_candidate'
    assert locate(aa[:2])['category']=='two_candidates'
    assert locate(aa[:1])['category']=='circle_or_continuum'
    assert locate([])['category']=='no_bounded_localization'
    # Two possible radius orders at both centers can give more than two points.
    mixed=[anchor(0,0,[(F(2),F(2)),(F(5),F(5))]),anchor(4,0,[(F(10),F(10)),(F(13),F(13))])]
    assert locate(mixed)['category']=='more_than_two_candidates'
    return dict(passed=True,inversion_cases=tests,geometry_cases=5,both_order_branches=True)
