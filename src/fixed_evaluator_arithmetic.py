"""Replay F's binary64 AP arithmetic in H; no new certification algorithm.

NumPy 2.5.4 contiguous double mean uses the pairwise tree with block size 128.
Python float operations below are separately rounded binary64 operations.
"""
import bisect, math

MEAN_SEMANTICS='numpy-contiguous-float64-pairwise128'

def _sum(v,start,n):
    if n<8:
        s=-0.
        for i in range(start,start+n):s=s+v[i]
        return s
    if n<=128:
        r=list(v[start:start+8]);i=8
        while i<n-n%8:
            for j in range(8):r[j]=r[j]+v[start+i+j]
            i+=8
        s=((r[0]+r[1])+(r[2]+r[3]))+((r[4]+r[5])+(r[6]+r[7]))
        while i<n:s=s+v[start+i];i+=1
        return s
    half=n//2;half-=half%8
    return _sum(v,start,half)+_sum(v,start+half,n-half)

def evaluator_mean(values):
    values=list(map(float,values))
    if not values:raise ValueError('empty AP reduction')
    # NumPy reduce starts from +0 identity; positive AP values have identical bits.
    return (0.+_sum(values,0,len(values)))/len(values)

def precision_points(tp,fp,npig,recall_thresholds):
    if not tp:return [0.]*len(recall_thresholds)
    if max([npig,*tp,*fp])+max([0,*tp,*fp])>=2**53:
        raise ValueError('counts exceed exact integer AP domain')
    rc=[float(a)/npig for a in tp]
    pr=[float(a)/((float(b)+float(a))+2**-52) for a,b in zip(tp,fp)]
    for i in range(len(pr)-1,0,-1):
        if pr[i]>pr[i-1]:pr[i-1]=pr[i]
    result=[]
    for t in recall_thresholds:
        i=bisect.bisect_left(rc,t);result.append(pr[i] if i<len(pr) else 0.)
    return result
