import contextlib,copy,gzip,hashlib,io,json,math,unittest
from pathlib import Path
import numpy as np
from functools import lru_cache
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from mode_b import prepare_mode_b,mode_b_source_only
from environment_contract import fingerprint_F,assert_certificate_applies
from semantic_contract import id_inventory,safe_id,same_support_bits,binary64_support
from fixed_evaluator_arithmetic import evaluator_mean

ROOT=Path(__file__).resolve().parents[1]

def official(gid=1,dids=(1,2),crowd=False,ignore=False,evaluator=COCOeval):
    """Direct COCO dataset preserves chosen effective IDs; loadRes would overwrite them."""
    cats=[dict(id=1,name='person',keypoints=[str(j) for j in range(17)],skeleton=[])]
    ann=dict(id=gid,image_id=1,category_id=1,keypoints=[0.,0.,0. if ignore else 2.]*17,
        num_keypoints=0 if ignore else 17,iscrowd=int(crowd),area=100.,bbox=[0.,0.,10.,10.])
    anns=[ann]
    if crowd or ignore:
        anns.append(dict(id=100,image_id=1,category_id=1,keypoints=[1000.,1000.,2.]*17,
            num_keypoints=17,iscrowd=0,area=100.,bbox=[999.,999.,1.,1.]))
    dts=[dict(id=d,image_id=1,category_id=1,keypoints=[0.,0.,1.]*17,score=1.-i*.1,area=0.) for i,d in enumerate(dids)]
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO();gt.dataset=dict(info={},images=[dict(id=1)],categories=cats,annotations=anns);gt.createIndex()
        dt=COCO();dt.dataset=dict(info={},images=[dict(id=1)],categories=cats,annotations=dts);dt.createIndex()
        ev=evaluator(gt,dt,'keypoints');ev.evaluate();ev.accumulate();ev.summarize()
    row=next(x for x in ev.evalImgs if x is not None)
    return dict(AP=float(ev.stats[0]),dtMatches=row['dtMatches'][0].tolist(),
        gtMatches=row['gtMatches'][0].tolist(),dtIgnore=row['dtIgnore'][0].tolist())

@lru_cache(1)
def _base():
    return json.loads(gzip.decompress((ROOT/'source_bundle/torchvision_keypointrcnn.source.json.gz').read_bytes()))

def fixture():
    base=_base()
    p=copy.deepcopy({k:v for k,v in base['source_certificate'].items() if k!='categories'});p['cached_oks_abs_error']=0.
    a=dict(id=1,image_id=1,category_id=1,keypoints=[0.,0.,2.]*17,num_keypoints=17,iscrowd=0,area=100.,bbox=[0.,0.,10.,10.])
    p['categories']=[dict(category_id=1,images=[dict(image_id=1,gts=[dict(id=1,iscrowd=0,num_keypoints=17,source_support=100.,term_count=17)],
        dts=[dict(id=1,score=1.,area=0.),dict(id=2,score=.9,area=0.)],cached_oks=[[1.],[1.]],sketch_s1_d={'0':[[0.,0.]],'1':[[0.,0.]]})])]
    b=dict(schema=base['schema'],model='synthetic_revision',source_certificate=p,gt_metadata={'1':a},source_contract=copy.deepcopy(base['source_contract']))
    b['source_contract']['id_validation']=id_inventory(p,b['gt_metadata'])
    b['source_contract']['official_source_replay']=dict(bitwise_equal=True,edges=2)
    b['source_contract']['source_export_provenance']['source_Q_replay_edges']=2
    return b

class RevisionContracts(unittest.TestCase):
    def test_official_zero_GT_original_counterexample(self):
        self.assertEqual(official(0,(1,))['AP'],0.)
        self.assertGreater(official(1,(1,))['AP'],.999)

    def test_official_nonpositive_detection_occupancy(self):
        for did in [0,-1]:
            self.assertEqual(official(1,(did,2))['dtMatches'],[1.,1.])
        self.assertEqual(official(1,(1,2))['dtMatches'],[1.,0.])

    def test_official_crowd_and_ignore_occupancy(self):
        for did in [0,-1,1]:
            self.assertEqual(official(1,(did,2),crowd=True)['dtIgnore'],[True,True])
        self.assertEqual(official(1,(0,2),ignore=True)['dtIgnore'],[True,True])
        self.assertEqual(official(1,(1,2),ignore=True)['dtIgnore'],[True,False])

    def test_GT_ID_domain_fail_closed(self):
        for v in [0,-1,True,1.,'1',None,2**53,2**53+1,10**1000,np.int64(1)]:
            b=fixture();b['source_certificate']['categories'][0]['images'][0]['gts'][0]['id']=v
            with self.assertRaises(ValueError):prepare_mode_b(b)

    def test_detection_ID_domain_fail_closed(self):
        for v in [0,-1,False,1.,'1',None,2**53,2**53+1,10**1000,np.int64(1)]:
            b=fixture();b['source_certificate']['categories'][0]['images'][0]['dts'][0]['id']=v
            with self.assertRaises(ValueError):prepare_mode_b(b)

    def test_duplicate_IDs_fail_closed(self):
        for kind in ['dts','gts']:
            b=fixture();im=b['source_certificate']['categories'][0]['images'][0]
            im[kind].append(copy.deepcopy(im[kind][0]))
            with self.assertRaisesRegex(ValueError,'duplicate'):prepare_mode_b(b)

    def test_ids_checked_beyond_maxDets_and_ignored(self):
        b=fixture();im=b['source_certificate']['categories'][0]['images'][0]
        im['dts'] += [dict(id=i,score=.01,area=0.) for i in range(3,22)];im['dts'][-1]['id']=0
        with self.assertRaises(ValueError):prepare_mode_b(b)
        for field in ['iscrowd','num_keypoints']:
            b=fixture();im=b['source_certificate']['categories'][0]['images'][0]
            im['gts'][0][field]=1 if field=='iscrowd' else 0;im['gts'][0]['id']=0
            with self.assertRaises(ValueError):prepare_mode_b(b)

    def test_safe_ID_boundary_and_limited_renaming(self):
        for gt_id,dt_ids in [(1,(1,2)),(2**53-1,(2**53-2,2**53-1))]:
            b=fixture();im=b['source_certificate']['categories'][0]['images'][0]
            im['gts'][0]['id']=gt_id
            for d,i in zip(im['dts'],dt_ids):d['id']=i
            a=b['gt_metadata'].pop('1');a['id']=gt_id;b['gt_metadata'][str(gt_id)]=a
            b['source_contract']['id_validation']=id_inventory(b['source_certificate'],b['gt_metadata'])
            r=mode_b_source_only(b,4,'explicit',target_supports={str(gt_id):100.})
            ap=official(gt_id,dt_ids)['AP'];a=r['aggregates']['all']
            self.assertLessEqual(a['ap_lower'],ap);self.assertGreaterEqual(a['ap_upper'],ap)

    def test_cache_ID_provenance_tamper_rejected(self):
        b=fixture();b['source_contract']['id_validation']['Detection_records_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'provenance'):prepare_mode_b(b)

    def test_target_F_mismatch_rejected_even_same_H(self):
        b=fixture();f=copy.deepcopy(b['source_contract']['source_evaluator_F'])
        f['runtime_record']['platform']='different-target-platform'
        f['legacy_runtime_sha256']=hashlib.sha256(json.dumps(f['runtime_record'],sort_keys=True).encode()).hexdigest()
        f['F_sha256']=fingerprint_F(f)
        with self.assertRaisesRegex(ValueError,'target F differs'):prepare_mode_b(b,target_evaluator_F=f)

    def test_F_square_semantics_mutation_rejected(self):
        b=fixture();f=copy.deepcopy(b['source_contract']['source_evaluator_F'])
        f['semantics']['square']='unspecified power operation';f['F_sha256']=fingerprint_F(f)
        with self.assertRaisesRegex(ValueError,'unsupported'):prepare_mode_b(b,target_evaluator_F=f)

    def test_certificate_explicit_F_and_applicability(self):
        b=fixture();r=mode_b_source_only(b);f=b['source_contract']['source_evaluator_F']
        self.assertEqual(r['target_evaluator_F']['F_sha256'],f['F_sha256'])
        self.assertTrue(assert_certificate_applies(r,f));r['target_evaluator_F']=copy.deepcopy(f);r['target_evaluator_F']['F_sha256']='0'*64
        with self.assertRaises(ValueError):assert_certificate_applies(r,f)

    def test_support_bits_identity_and_one_ulp(self):
        b=fixture();p,report=prepare_mode_b(b,4,'explicit',target_supports={'1':100.})
        self.assertEqual(report['identity'],1)
        p,report=prepare_mode_b(b,4,'explicit',target_supports={'1':math.nextafter(100.,math.inf)})
        self.assertEqual(report['identity'],0);self.assertEqual(report['changed_visible'],1)

    def test_support_invalid_values_before_identity(self):
        for v in [-0.,math.nan,math.inf,-math.inf,-1.,True,'100']:
            with self.assertRaises(ValueError):binary64_support(v)
            with self.assertRaises(ValueError):prepare_mode_b(fixture(),4,'explicit',target_supports={'1':v})
        with self.assertRaises(ValueError):same_support_bits(0.,-0.)

    def test_support_different_float_types_normalized(self):
        self.assertTrue(same_support_bits(np.float32(100),100.))
        self.assertTrue(same_support_bits(np.float64(100),100.))
        self.assertFalse(same_support_bits(np.float32(1.1),1.1))
        if np.dtype(np.longdouble).itemsize>8:
            with self.assertRaises(ValueError):binary64_support(np.longdouble('100'))
        else:self.assertEqual(binary64_support(np.longdouble('100')),100.)

    def test_support_zero_bits_identity_replay(self):
        b=fixture();b['gt_metadata']['1']['area']=0.;b['source_certificate']['categories'][0]['images'][0]['gts'][0]['source_support']=0.
        p,report=prepare_mode_b(b,4,'explicit',target_supports={'1':0.})
        self.assertEqual(report['identity'],1)
        with self.assertRaises(ValueError):prepare_mode_b(b,4,'explicit',target_supports={'1':-0.})

    def test_host_independent_F_mean_exact_bits(self):
        rng=np.random.default_rng(43)
        for n in [1,7,8,17,101,127,128,129,255,256,1010,4097]:
            x=rng.uniform(0,1,n);self.assertEqual(evaluator_mean(x).hex(),float(np.mean(x)).hex())

if __name__=='__main__':unittest.main()
