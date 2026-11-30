import copy, gzip, json, math, unittest
from fractions import Fraction
from pathlib import Path
import numpy as np
from mpmath import iv
from apriori_float_bound import visible_kernel_bound, visible_kernel_bound_exact, validate_visible_gt, VARS
from mode_b import prepare_mode_b, validate_source_schema
from sketch_enclosure import exact_exponents, real_q_enclosure, source_statistics, s1_interval_exact
from supportscope_cert import moment_interval, _prepared_image
from safe_numeric import fraction_bounds

class ModeBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/'source_bundle/torchvision_keypointrcnn.source.json.gz'
        cls.bundle=json.loads(gzip.decompress(p.read_bytes()))

    def test_bound_exact_upward_and_K_monotonic(self):
        for n in range(1,18):
            for k in [1,4,16]:
                self.assertGreaterEqual(Fraction(visible_kernel_bound(n,k)),visible_kernel_bound_exact(n,k))
            self.assertLess(visible_kernel_bound(n,1),visible_kernel_bound(n,4))

    def test_invalid_count_K(self):
        for n,k in [(0,1),(18,1),(1,0),(1,-1),(True,1),(1,1.5),(1,2**30)]:
            with self.assertRaises(ValueError):visible_kernel_bound(n,k)

    def test_boundary_visible_error_against_exact_rational_intervals(self):
        cases=[(2048.,-2048.),(2048.,math.nextafter(2048.,0.)),
               (0.,2**-1074),(0.,2**-537),(2**-511,0.),(1.,2**-1074),(0.,0.)]
        for p,g in cases:
            for a in [1.,700.,2**40]:
                gt=dict(id=1,keypoints=[g,g,2]*17,bbox=[0.,0.,10.,10.])
                ex=exact_exponents([p,p,1.]*17,gt,a)
                e=((np.array([p]*17)-g)**2*2)/VARS/(a+np.spacing(1))/2
                with np.errstate(under='ignore'):q=float(np.sum(np.exp(-e))/17)
                lo,hi=real_q_enclosure(ex)
                err=max(abs(Fraction(q)-lo),abs(Fraction(q)-hi))
                self.assertLessEqual(err,Fraction(visible_kernel_bound(17,1)))

    def test_tiny_huge_nan_inf_supports_fail_closed(self):
        gt=dict(id=9,keypoints=[0,0,2]*17)
        for a in [0.,2**-1074,.5,2**41,math.inf,math.nan]:
            with self.assertRaises(ValueError):validate_visible_gt(gt,a)

    def test_nonfinite_and_overflow_coordinates_rejected(self):
        for x in [2049.,1e300,math.inf,math.nan]:
            gt=dict(id=9,keypoints=[x,0,2]*17)
            with self.assertRaises(ValueError):validate_visible_gt(gt,1000.)

    def test_zero_visible_and_inconsistent_num_keypoints_rejected(self):
        b=copy.deepcopy(self.bundle)
        for a in b['gt_metadata'].values():
            if a['num_keypoints']>0 and not a['iscrowd']:
                a['keypoints'][2::3]=[0]*17
                for im in b['source_certificate']['categories'][0]['images']:
                    for g in im['gts']:
                        if g['id']==a['id']:g['term_count']=17
                bad=a['id'];break
        with self.assertRaisesRegex(ValueError,f'GT {bad}'):prepare_mode_b(b)

    def test_source_schema_rejects_target_margin_or_oracle(self):
        for key in ['target_oks_abs_error','target_oracle','target_oks_exact','exact_identity_edges']:
            b=copy.deepcopy(self.bundle);b['source_certificate'][key]=0
            with self.assertRaises(ValueError):prepare_mode_b(b)

    def test_source_schema_rejects_detection_coordinates(self):
        b=copy.deepcopy(self.bundle)
        for im in b['source_certificate']['categories'][0]['images']:
            if im['dts']:
                im['dts'][0]['keypoints']=[0]*51;break
        with self.assertRaises(ValueError):prepare_mode_b(b)

    def test_source_domain_attestation_rejected(self):
        b=copy.deepcopy(self.bundle);b['source_contract']['runtime_sha256']='mismatched'
        with self.assertRaises(ValueError):prepare_mode_b(b)
        for x in [2049.,math.inf,math.nan]:
            b=copy.deepcopy(self.bundle);b['source_contract']['max_abs_detection_coordinate']=x
            with self.assertRaises(ValueError):prepare_mode_b(b)

    def test_identity_reuses_official_Q_bitwise(self):
        p,r=prepare_mode_b(self.bundle,4)
        self.assertEqual(r['changed_zero_visible'],0)
        count=0
        for im in p['categories'][0]['images']:
            if not im['dts'] or not im['gts']:continue
            prep=_prepared_image(im,[0,1e10],20,p['cached_oks_abs_error'],4,0,True)
            for di,d in enumerate(prep['d_order']):
                for gi,g in enumerate(prep['g_order']):
                    gt=im['gts'][g]
                    if __import__('semantic_contract').same_support_bits(gt['source_support'],gt['target_support']):
                        self.assertEqual(prep['intervals'][di][gi],(im['cached_oks'][d][g],)*2);count+=1
            if count>100:break
        self.assertGreater(count,100)

    def test_extreme_exponent_P1(self):
        for e in [10**300,Fraction(10**300),Fraction(1,10**300),0]:
            s=source_statistics([e])
            self.assertLessEqual(s['q'][0],s['q'][1])
            self.assertTrue(all(math.isfinite(x) for x in s['d']))
        lo,hi=fraction_bounds(iv.exp(-iv.mpf('1e300')))
        self.assertEqual(lo,0);self.assertEqual(hi,Fraction(1,2**1074))

    def test_nonfinite_interval_and_negative_exponent_fail_closed(self):
        for x in [iv.mpf('inf'),iv.mpf('nan')]:
            with self.assertRaises(ValueError):fraction_bounds(x)
        with self.assertRaises(ValueError):source_statistics([Fraction(-1)])

    def test_rational_resource_limits_and_error_inputs_fail_closed(self):
        with self.assertRaises(ValueError):s1_interval_exact(.5,0,.1,.2,Fraction(2**20000),0)
        with self.assertRaises(ValueError):moment_interval(.5,7,iv.mpf([1,2]))
        with self.assertRaises(ValueError):moment_interval(.5,7,2**20000)
        for e in [math.nan,math.inf,-1.]:
            with self.assertRaises(ValueError):moment_interval(.5,7,.5,cached_abs_error=e)

    def test_extreme_alpha_and_near_identity(self):
        for a in [Fraction(1,10**1000),Fraction(10**1000),Fraction(2**53-1,2**53),Fraction(2**53+1,2**53)]:
            lo,hi=s1_interval_exact(.5,1e-14,.1,.2,a,visible_kernel_bound(17,4))
            self.assertLessEqual(lo,hi)

    def test_m1d_npz_contains_no_full_term(self):
        for p in (Path(__file__).resolve().parents[1]/'source_bundle').glob('*.npz'):
            with np.load(p) as x:
                self.assertEqual(set(x.files),{'edge_image','edge_detection','edge_gt','d_lo','d_hi'})

    def test_gradual_underflow_and_exp_range_probes(self):
        eta=np.nextafter(np.float64(0),np.float64(1))
        self.assertNotEqual(eta*np.float64(2),0)
        x=np.exp(np.array([0.,-1.,-708.,-744.,-745.,-1e9]))
        self.assertTrue(np.all((0<=x)&(x<=1)))

    def test_posthoc_explicit_supports_and_changed_zero_visible(self):
        supports={k:float(a['area']) for k,a in self.bundle['gt_metadata'].items()}
        p,r=prepare_mode_b(self.bundle,4,'explicit',target_supports=supports)
        self.assertEqual(r['changed_visible'],0)
        for k,a in self.bundle['gt_metadata'].items():
            if not any(v>0 for v in a['keypoints'][2::3]):
                supports[k]=max(1.,supports[k]*2);bad=k;break
        with self.assertRaisesRegex(ValueError,f'GT {bad}'):
            prepare_mode_b(self.bundle,4,'explicit',target_supports=supports)

    def test_mode_b_synthetic_same_scores_maxdets_gt_ties_image_order(self):
        from test_official_oracle import CATS, official
        from build_cache_from_coco import build_payload
        from mode_b import mode_b_source_only
        for hit in [0,20]:
            anns=[dict(id=i,image_id=im,category_id=1,keypoints=[10.,10.,2]*17,
                 num_keypoints=17,area=10000.,bbox=[0,0,100,100],iscrowd=0)
                 for i,im in [(1,7),(2,7),(3,2)]]
            gd=dict(info={},images=[dict(id=7),dict(id=2)],categories=CATS,annotations=anns)
            preds=[dict(id=i+1,image_id=7,category_id=1,score=.5,
                        keypoints=([10.,10.,1]*17 if i==hit else [1000.,1000.,1]*17)) for i in range(25)]
            payload=build_payload(gd,copy.deepcopy(preds),1,'area','area','scored','target-support')
            payload.pop('target_oks_abs_error');payload.pop('exact_identity_edges')
            prov=payload['cache_provenance']
            payload['cache_provenance']={k:prov[k] for k in ['oks_source','pycocotools_version','float_error_bound_method','environment','source_support']}
            payload['cache_provenance']['source_float_error_provenance']='synthetic source-only proof'
            for im in payload['categories'][0]['images']:
                im.pop('target_oks_exact',None);im['sketch_s1_d']={}
                for g in im['gts']:g.pop('target_support');g.pop('target_eval_area')
                for j,d in enumerate(im['dts'][:20]):
                    im['sketch_s1_d'][str(j)]=[list(source_statistics(exact_exponents(preds[j]['keypoints'],anns[g-1],10000.))['d']) for g in [1,2]]
            b=dict(schema='supportscope-mode-b-source-v2',model='synthetic',source_certificate=payload,
                   gt_metadata={str(a['id']):a for a in anns},source_contract=copy.deepcopy(self.bundle['source_contract']))
            from semantic_contract import id_inventory
            b['source_contract']['id_validation']=id_inventory(payload,b['gt_metadata'])
            edges=sum(min(20,len(im['dts']))*len(im['gts']) for im in payload['categories'][0]['images'])
            b['source_contract']['official_source_replay']['edges']=edges
            b['source_contract']['source_export_provenance']['source_Q_replay_edges']=edges
            result=mode_b_source_only(b,4)
            off,_=official(gd,preds,lambda a:.53*(a['bbox'][2]*a['bbox'][3]))
            for s in result['slices']:
                if s['available']:
                    i=list(result['settings']['iou_thresholds']).index(s['threshold'])
                    self.assertLessEqual(s['ap_lower'],off[(s['area'],i)])
                    self.assertGreaterEqual(s['ap_upper'],off[(s['area'],i)])

if __name__=='__main__':unittest.main()
