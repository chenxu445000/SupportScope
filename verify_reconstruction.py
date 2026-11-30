from pathlib import Path
import csv,hashlib,json
def verify(folder):
    d=Path(folder);rows=list(csv.DictReader((d/'COMPARISON_PER_MODEL.csv').open()));summary=list(csv.DictReader((d/'COMPARISON_SUMMARY.csv').open()))
    cats=['one_candidate','two_candidates','more_than_two_candidates','circle_or_continuum','no_bounded_localization'];assert len(rows)==40 and len(summary)==10
    for r in rows:assert sum(int(r[c]) for c in cats)==int(r['joints'])==17*int(r['detections'])
    for s in summary:
        rr=[r for r in rows if r['dataset']==s['dataset'] and r['format']==s['format']];assert len(rr)==4;n=sum(int(r['joints']) for r in rr);assert n==int(s['joints'])
        for c in cats:
            k=sum(int(r[c]) for r in rr);assert k==int(s[c]);assert float(s[c+'_pooled_percent'])==100*k/n
    finite=one=0
    for fmt in ['error-multiset','second-derivative-oracle']:
        for f in d.glob('*.'+fmt+'.json'):
            r=json.loads(f.read_text());count=sum(r['counts'][c] for c in cats[:3]);assert count==r['checks'].get('finite_joint_truth_enclosed',0);assert r['zero_tolerance_validation']
            finite+=count;one+=r['counts']['one_candidate']
            for c in cats[:3]:
                e=r['errors_pixels'][c];assert e['count']==r['counts'][c]
                if not e['count']:assert all(e[k] is None for k in ['median','p95','max'])
    status=json.loads((d/'N3_SAMPLE_STATUS.json').read_text());sample=list(csv.DictReader((d/'N3_SAMPLE_RESULTS.csv').open()))
    assert len(sample)==status['samples']==32
    assert sum(int(r['distinct_record_compatible_candidates'])>0 for r in sample)==status['samples_with_distinct_record_compatible_alternatives']==8
    return dict(status='PASS',comparison_rows=40,pooled_rows=10,finite_candidate_unions_truth_validated=finite,single_enclosure_cases=one,n3_samples=32,n3_samples_with_distinct_compatible_triples=8,accuracy_for_empty_groups='null',scope='released counts and reported validation counters, not coordinate-level replay without original inputs')
if __name__=='__main__':
    import sys
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
