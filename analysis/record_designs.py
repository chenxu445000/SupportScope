"""Conditional certificate replay with explicitly supplied original records.

This module never creates or edits an evaluator description. The caller must
provide the original permitted reference descriptor matching the source record.
K=4 is the tested setting. A record retains all schema-required metadata.
"""
from pathlib import Path
import json,gzip,math,copy
from fractions import Fraction as F
from mpmath import iv
import supportscope_cert as core
from mode_b import prepare_mode_b
from sketch_enclosure import float_down,float_up,_iv
from safe_numeric import fraction_bounds
from record_design_bounds import second_interval
iv.prec=192
def restore(path,fmt):
    r=json.loads(gzip.decompress(path.read_bytes()));assert r.pop('record_format')==fmt
    extras={}
    for cat in r['source_certificate']['categories']:
        for im in cat['images']:
            stats=im.pop('pair_statistics');matrix=[[0.]*len(im['gts']) for _ in im['dts']];d={}
            for sd,row in stats.items():
                d[sd]=[]
                for gi,x in enumerate(row):
                    matrix[int(sd)][gi]=x[0]
                    if fmt=='second-derivative':d[sd].append(x[2:4])
            im['cached_oks']=matrix
            if fmt=='second-derivative':im['sketch_s1_d']=d
            extras[cat['category_id'],im['image_id']]=stats
    return r,extras

def certify_record(path,fmt,reference_descriptor,target_rule='bbox053/scored/target-support',target_supports=None):
    path=Path(path);r,extras=restore(path,fmt)
    payload,domain=prepare_mode_b(r,4,target_rule,target_supports=target_supports,target_evaluator_F=reference_descriptor)
    if fmt=='error-multiset':payload.pop('sketch_mode',None)
    bounds={};changed=unchanged=0
    for cat in payload['categories']:
        for im in cat['images']:
            erows=extras[cat['category_id'],im['image_id']];rows={}
            for di in core._stable_detection_order(im,payload['max_dets']):
                row=[]
                for gi,g in enumerate(im['gts']):
                    x=erows[str(di)][gi]
                    if core.same_support_bits(g['source_support'],g['target_support']):lo=hi=x[0];unchanged+=1
                    else:
                        alpha=core.support_alpha(g['source_support'],g['target_support']);delta=F(float(g['_mode_b_target_error']))
                        if fmt=='error-multiset':
                            es=x[1];assert es
                            v=sum((iv.exp(-_iv(alpha)*iv.mpf([lo,hi])) for lo,hi in es),iv.mpf(0))/len(es)
                            loq,hiq=fraction_bounds(v)
                            lo=float_down(max(F(0),loq-delta));hi=float_up(min(F(1),hiq+delta))
                            lo=max(0.,core._outward(lo,-math.inf,payload['outward_steps']));hi=min(1.,core._outward(hi,math.inf,payload['outward_steps']))
                        else:lo,hi=second_interval(x[0],x[1],x[2:4],x[4:6],alpha,delta,payload['outward_steps'])
                        changed+=1
                    row.append((lo,hi))
                rows[di]=row
            bounds[id(im)]=rows
    original=core._prepared_image;memo={}
    def prepared(image,area_rng,max_det,cached_abs_error,outward_steps,target_abs_error=0.,exact_identity=False,compute_intervals=True):
        key=id(image),tuple(area_rng),compute_intervals
        if key not in memo:
            p=original(image,area_rng,max_det,cached_abs_error,outward_steps,target_abs_error,exact_identity,compute_intervals and fmt=='second-derivative')
            if compute_intervals:
                intervals=[]
                for i,di in enumerate(p['d_order']):
                    row=[]
                    for j,gi in enumerate(p['g_order']):
                        lo,hi=bounds[id(image)][di][gi]
                        if fmt=='second-derivative':
                            a,b=p['intervals'][i][j];lo=max(lo,a);hi=min(hi,b)
                        assert lo<=hi,'Empty second-order intersection'
                        row.append((lo,hi))
                    intervals.append(row)
                p['intervals']=intervals
            memo[key]=p
        return memo[key]
    core._prepared_image=prepared
    try:result=core.certify_dataset(payload,strict=True)
    finally:core._prepared_image=original
    for x in list(result['aggregates'].values())+result['slices']:
        assert x.get('available') and math.isfinite(x['width']),'Unavailable/nonfinite certificate'
    return dict(K=4,format=fmt,result=result,pair_bounds=dict(changed=changed,unchanged=unchanged))

def unlabeled_from_labeled(record):
    """Return a sorted-error record from an existing outward labeled record."""
    result=copy.deepcopy(record)
    if result['record_format']!='R2':raise ValueError('Expected the legacy labeled-error schema')
    for category in result['source_certificate']['categories']:
        for image in category['images']:
            for row in image['pair_statistics'].values():
                for entry in row:entry[1]=sorted(entry[1],key=lambda e:(e[0],e[1]))
    result['record_format']='error-multiset'
    return result

def second_from_sensitivity(sensitivity,labeled):
    """Add outward derivative intervals, preserving Q/D and all metadata."""
    result=copy.deepcopy(sensitivity)
    if result['record_format']!='R1' or labeled['record_format']!='R2':raise ValueError('Expected existing legacy record schemas')
    assert result['source_contract']==labeled['source_contract']
    assert result['gt_metadata']==labeled['gt_metadata']
    for c,ec in zip(result['source_certificate']['categories'],labeled['source_certificate']['categories']):
        assert c['category_id']==ec['category_id']
        for image,ei in zip(c['images'],ec['images']):
            assert image['image_id']==ei['image_id'] and image['gts']==ei['gts']
            assert set(image['pair_statistics'])==set(ei['pair_statistics'])
            for sd,row in image['pair_statistics'].items():
                for entry,other in zip(row,ei['pair_statistics'][sd]):
                    assert entry[0]==other[0]
                    es=other[1];value=iv.mpf(0)
                    for lo,hi in es:
                        e=iv.mpf([lo,hi]);value+=e*e*iv.exp(-e)
                    if es:value/=len(es)
                    lo,hi=fraction_bounds(value);entry.extend([float_down(lo),float_up(hi)])
    result['record_format']='second-derivative'
    return result
