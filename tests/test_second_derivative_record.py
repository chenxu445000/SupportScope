"""The single planned deterministic 100000-case Taylor-bound check."""
import json,math,time,unittest
from fractions import Fraction as F
import numpy as np
from mpmath import iv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
from record_design_bounds import second_interval,float_down,float_up,fraction_bounds
from sketch_enclosure import _iv

def random_check():
    rng=np.random.default_rng(20261112);failed=[];failure_count=0;start=time.monotonic();N=100000
    for i in range(N):
        n=int(rng.integers(1,18));es=10.**rng.uniform(-12,3,n);a=float(10.**rng.uniform(-2,2))
        if i%101==0:a=1.
        if i%103==0:es[:]=0.
        elif i%107==0:es[:]=es[0]
        elif i%109==0:es[-1]=1000.
        ee=[_iv(F(float(e))) for e in es]
        terms=[iv.exp(-e) for e in ee]
        q=sum(terms,iv.mpf(0))/n;d=sum((e*t for e,t in zip(ee,terms)),iv.mpf(0))/n;dd=sum((e*e*t for e,t in zip(ee,terms)),iv.mpf(0))/n
        ql,qh=fraction_bounds(q);qhat=float((ql+qh)/2);eps=float_up(max(abs(F(qhat)-ql),abs(F(qhat)-qh)))
        dl,dh=fraction_bounds(d);ddl,ddh=fraction_bounds(dd)
        bounds=second_interval(qhat,eps,[float_down(dl),float_up(dh)],[float_down(ddl),float_up(ddh)],F(a))
        tl,th=fraction_bounds(sum((iv.exp(-_iv(F(a))*e) for e in ee),iv.mpf(0))/n)
        ok=F(bounds[0])<=tl and th<=F(bounds[1])
        if not ok:
            failure_count+=1
            if len(failed)<20:failed.append(dict(index=i,n=n,alpha=a,exponents=es.tolist(),computed_interval=bounds,truth_interval=[str(tl),str(th)]))
        if (i+1)%5000==0:print(json.dumps(dict(event='C2_RANDOM_PROGRESS',completed=i+1,failures=failure_count)),flush=True)
    result=dict(status='PASS' if failure_count==0 else 'BLOCKED',fixtures=N,seed=20261112,failures=failure_count,first_failures=failed,zero_tolerance=True,interval_precision_bits=iv.prec,seconds=time.monotonic()-start)
    return result

class SecondDerivativeBoundTest(unittest.TestCase):
    def test_signed_taylor_bound_100000_fixtures(self):
        result=random_check();self.assertEqual(result['failures'],0)

if __name__=='__main__':unittest.main(verbosity=2)
