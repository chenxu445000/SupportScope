"""Rebuild record-design tables and verify released numerical containment."""
from pathlib import Path
import csv,json
root=Path(__file__).resolve().parent
records=json.loads((root/'results/AP_CERTIFICATES.json').read_text())
refs=json.loads((root/'results/REFERENCE_AP_NUMERIC_PROJECTION.json').read_text())
measure={(r['setting'],r['model'],r['format']):r for r in csv.DictReader((root/'results/RECORD_MEASUREMENTS.csv').open())}
direction=lambda lo,hi,source:'increase' if lo>source else 'decrease' if hi<source else 'unresolved'
rows=[];checks=dict(slices=0,aggregates=0,precision_cells=0)
for item in records:
    ref=refs[item['setting']+'.'+item['model']];target=ref['target'];source=ref['source'];res=item['result']
    sl={(x['area'],x['threshold'],x['category_id']):x for x in source['slices']};tl={(x['area'],x['threshold'],x['category_id']):x for x in target['slices']};decided=0
    for x in res['slices']:
        key=x['area'],x['threshold'],x['category_id'];y=tl[key]
        assert x['available'] and x['ap_lower']<=y['ap']<=x['ap_upper']
        assert len(x['precision_lower'])==len(y['precision'])==len(x['precision_upper'])==101
        assert all(lo<=v<=hi for lo,v,hi in zip(x['precision_lower'],y['precision'],x['precision_upper']))
        decided+=direction(x['ap_lower'],x['ap_upper'],sl[key]['ap'])!='unresolved';checks['slices']+=1;checks['precision_cells']+=101
    for name,x in res['aggregates'].items():
        assert x['available'] and x['ap_lower']<=target['aggregates'][name]<=x['ap_upper'];checks['aggregates']+=1
    x=res['aggregates']['all'];m=measure[item['setting'],item['model'],item['format']]
    rows.append(dict(setting=item['setting'],model=item['model'],format=item['format'],pairs=int(m['pairs']),numbers=float(m['numeric_slots_per_pair']),MiB=float(m['record_MiB']),width=x['width']*100,direction=direction(x['ap_lower'],x['ap_upper'],source['aggregates']['all']),slices=decided))
summary=[]
for setting in ['COCO053','COCOFULL','OCH053']:
    for fmt in ['OKS','SupportScope','labeled errors','error-multiset','second-derivative']:
        rr=[r for r in rows if r['setting']==setting and r['format']==fmt];assert len(rr)==4
        summary.append(dict(setting=setting,format=fmt,numbers_per_pair=sum(r['numbers']*r['pairs'] for r in rr)/sum(r['pairs'] for r in rr),mean_record_MiB=sum(r['MiB'] for r in rr)/4,mean_AP_width_points=sum(r['width'] for r in rr)/4,models=sum(r['direction']!='unresolved' for r in rr),slices=sum(r['slices'] for r in rr)))
with (root/'REBUILT_MAIN_TABLE.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
print(json.dumps(dict(status='PASS',records=len(records),summary_rows=len(summary),zero_tolerance_checks=checks,scope='released numerical reconstruction; original empirical inputs not supplied'),indent=2))

import sys
sys.path.insert(0,str(root))
from verify_reconstruction import verify
print(json.dumps(verify(root/"results/C3"),indent=2))
