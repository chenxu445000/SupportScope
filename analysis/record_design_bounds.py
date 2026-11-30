from fractions import Fraction as F
import math
from mpmath import iv
from safe_numeric import fraction_bounds
from sketch_enclosure import float_down,float_up
import supportscope_cert as core
iv.prec=192
EXP_NEG_THREE_UPPER=fraction_bounds(iv.exp(-iv.mpf(3)))[1]

def second_interval(q,eps,d,dd,alpha,delta=0,outward=0):
    h=alpha-1;beta=min(F(1),alpha)
    ql=max(F(0),F(q)-F(eps));qh=min(F(1),F(q)+F(eps))
    dl,dh=map(F,d);ddl,ddh=map(F,dd)
    lo=ql-h*(dh if h>=0 else dl)+(h*h/2)*ddl
    hi=qh-h*(dl if h>=0 else dh)+(h*h/2)*ddh
    mhi=EXP_NEG_THREE_UPPER*F(27)/beta**3
    rem=abs(h)**3*mhi/6
    if h>=0:lo-=rem
    else:hi+=rem
    lo=max(F(0),lo-F(delta));hi=min(F(1),hi+F(delta))
    low=float_down(lo);high=float_up(hi)
    if outward:
        low=max(0.,core._outward(low,-math.inf,outward));high=min(1.,core._outward(high,math.inf,outward))
    assert 0<=low<=high<=1
    return low,high
