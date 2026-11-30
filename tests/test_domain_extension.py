"""Numerical-domain preparation regressions. Constructed/legacy fixtures only, no OCHuman input."""
import copy,importlib.util,math,subprocess,sys,unittest
from pathlib import Path
from fractions import Fraction
import numpy as np
from numerical_domain import EXTENDED_SCHEMA,EXTENDED_PROFILE,EXTENDED_LIMIT,LEGACY_LIMIT,coordinate_limit,check_declared_limit,validate_raw_GT_array
from apriori_float_bound import validate_visible_gt,visible_kernel_bound_exact,visible_kernel_bound
from mode_b import validate_source_schema,prepare_mode_b,mode_b_source_only
from test_revision_contracts import fixture
from safe_numeric import fraction_bounds,MAX_BITS
from sketch_enclosure import exact_exponents,source_statistics
ROOT=Path(__file__).resolve().parents[1]

def extended():
 b=fixture();b['schema']=EXTENDED_SCHEMA;b['numerical_domain_profile']=EXTENDED_PROFILE;b['source_contract']['coordinate_limit']=EXTENDED_LIMIT;b['source_contract']['float64_subtraction_exact_inputs']=True
 return b

def high_gt(x):return dict(id=1,keypoints=[x,x,2]*17)

class DomainExtensionTests(unittest.TestCase):
 def test_legacy_default_retains_2048(self):
  self.assertEqual(LEGACY_LIMIT,2048.)
  validate_visible_gt(high_gt(2048.),1.)
  with self.assertRaises(ValueError):validate_visible_gt(high_gt(math.nextafter(2048.,math.inf)),1.)
 def test_new_coordinate_endpoints_inclusive(self):
  for x in [-EXTENDED_LIMIT,EXTENDED_LIMIT,math.nextafter(EXTENDED_LIMIT,0.)]:validate_visible_gt(high_gt(x),1.,coordinate_limit=EXTENDED_LIMIT)
 def test_one_ulp_outside_new_bound_rejected(self):
  for x in [math.nextafter(EXTENDED_LIMIT,math.inf),-math.nextafter(EXTENDED_LIMIT,math.inf)]:
   with self.assertRaises(ValueError):validate_visible_gt(high_gt(x),1.,coordinate_limit=EXTENDED_LIMIT)
 def test_nonfinite_coordinate_rejected(self):
  for x in [math.inf,-math.inf,math.nan]:
   with self.assertRaises(ValueError):validate_visible_gt(high_gt(x),1.,coordinate_limit=EXTENDED_LIMIT)
 def test_arbitrary_limit_cannot_bypass_proof(self):
  for x in [0,2**505,2**503,1e100,True,math.inf,math.nan,'extended']:
   with self.assertRaises(ValueError):check_declared_limit(x)
 def test_exact_int64_GT_promotion_is_accepted_without_modification(self):
  kp=[16384,0,2]*17;before=list(kp);self.assertEqual(validate_raw_GT_array(kp),'int64');self.assertEqual(kp,before)
  dt=np.array([16384.,0.,1.]*17);diff=dt[0::3]-np.array(kp)[0::3];self.assertEqual(diff.dtype,np.dtype('float64'));self.assertTrue(np.all(diff==0))
 def test_unmodified_official_kernel_mixed_int64_GT_matches_float64_GT_bits(self):
  import contextlib,io,struct
  from pycocotools.coco import COCO
  from pycocotools.cocoeval import COCOeval
  def q(gx,as_float):
   kp=([float(gx),0.,2.]*17 if as_float else [gx,0,2]*17)
   self.assertEqual(np.array(kp).dtype,np.dtype('float64' if as_float else 'int64'))
   data=dict(info={},images=[dict(id=1)],categories=[dict(id=1,name='person')],annotations=[dict(id=1,image_id=1,category_id=1,keypoints=kp,num_keypoints=17,iscrowd=0,area=700.,bbox=[0.,0.,10.,10.])])
   preds=[dict(image_id=1,category_id=1,keypoints=[math.nextafter(float(gx),math.inf),0.,1.]*17,score=.9)]
   with contextlib.redirect_stdout(io.StringIO()):
    gt=COCO();gt.dataset=data;gt.createIndex();dt=gt.loadRes(preds);ev=COCOeval(gt,dt,'keypoints');ev._prepare();value=float(ev.computeOks(1,1)[0,0])
   return struct.pack('>d',value)
  for gx in [0,1,16384,2**60]:self.assertEqual(q(gx,False),q(gx,True))
 def test_inexact_int64_object_and_nonfinite_GT_arrays_rejected(self):
  for kp in [[2**53+1,0,2]*17,[2**100,0,2]*17,[math.nan,0.,2.]*17,['0','0','2']*17]:
   with self.assertRaises(ValueError):validate_raw_GT_array(kp)
 def test_target_support_limits_retained(self):
  for a in [1.,float(2**40)]:validate_visible_gt(high_gt(EXTENDED_LIMIT),a,coordinate_limit=EXTENDED_LIMIT)
  for a in [0.,-0.,math.nextafter(1.,0.),math.nextafter(float(2**40),math.inf),math.inf,math.nan,True]:
   with self.assertRaises(ValueError):validate_visible_gt(high_gt(0.),a,coordinate_limit=EXTENDED_LIMIT)
 def test_zero_visible_rejected_in_new_profile(self):
  g=high_gt(0.);g['keypoints'][2::3]=[0]*17
  with self.assertRaisesRegex(ValueError,'zero-visible'):validate_visible_gt(g,1.,coordinate_limit=EXTENDED_LIMIT)
 def test_visibility_and_shape_still_checked(self):
  for kp in [[0.,0.,2.]*16,[0.,0.,math.nan]*17]:
   with self.assertRaises(ValueError):validate_visible_gt(dict(id=1,keypoints=kp),1.,coordinate_limit=EXTENDED_LIMIT)
 def test_new_schema_requires_exact_profile(self):
  for name in [None,'','visible-binary64-c505-v1']:
   b=extended();b['numerical_domain_profile']=name
   with self.assertRaises(ValueError):validate_source_schema(b)
 def test_extended_dtype_attestation_is_required(self):
  for value in [None,False,1,'float64']:
   b=extended();b['source_contract']['float64_subtraction_exact_inputs']=value
   with self.assertRaises(ValueError):validate_source_schema(b)
 def test_legacy_cannot_smuggle_new_dtype_attestation(self):
  b=fixture();b['source_contract']['float64_subtraction_exact_inputs']=True
  with self.assertRaises(ValueError):validate_source_schema(b)
 def test_legacy_cannot_claim_new_limit_or_profile(self):
  b=fixture();b['source_contract']['coordinate_limit']=EXTENDED_LIMIT
  with self.assertRaises(ValueError):validate_source_schema(b)
  b=fixture();b['numerical_domain_profile']=EXTENDED_PROFILE
  with self.assertRaises(ValueError):validate_source_schema(b)
 def test_profile_limit_mismatch_rejected(self):
  for val in [2048,2**505,True,math.nan,math.inf]:
   b=extended();b['source_contract']['coordinate_limit']=val
   with self.assertRaises(ValueError):validate_source_schema(b)
 def test_source_coordinate_attestation_endpoints_and_rejection(self):
  for v in [0.,EXTENDED_LIMIT]:
   b=extended();b['source_contract']['max_abs_detection_coordinate']=v;validate_source_schema(b)
  for v in [-1.,math.nextafter(EXTENDED_LIMIT,math.inf),math.nan,math.inf]:
   b=extended();b['source_contract']['max_abs_detection_coordinate']=v
   with self.assertRaises(ValueError):validate_source_schema(b)
 def test_new_profile_does_not_launder_detection_coordinates(self):
  b=extended();b['source_certificate']['categories'][0]['images'][0]['dts'][0]['keypoints']=[0.]*51
  with self.assertRaises(ValueError):validate_source_schema(b)
 def test_new_profile_rejects_oracle_or_target_margin(self):
  for key in ['target_oks_abs_error','target_oracle','target_oks_exact']:
   b=extended();b['source_certificate'][key]=0.
   with self.assertRaises(ValueError):validate_source_schema(b)
 def test_ID_and_F_checks_retained(self):
  b=extended();b['source_certificate']['categories'][0]['images'][0]['dts'][0]['id']=0
  with self.assertRaises(ValueError):validate_source_schema(b)
  b=extended();b['source_contract']['source_evaluator_F']['semantics']['square']='other'
  with self.assertRaises(ValueError):validate_source_schema(b)
 def test_metadata_binding_retained(self):
  b=extended();b['gt_metadata']['1']['area']=101.
  with self.assertRaises(ValueError):prepare_mode_b(b)
 def test_high_GT_passes_changed_visible_path(self):
  b=extended();b['gt_metadata']['1']['keypoints']=[EXTENDED_LIMIT,EXTENDED_LIMIT,2.]*17;b['source_contract']['max_abs_detection_coordinate']=EXTENDED_LIMIT
  p,r=prepare_mode_b(b);self.assertEqual(r['changed_visible'],1)
  self.assertEqual(p['categories'][0]['images'][0]['gts'][0]['_mode_b_target_error'],visible_kernel_bound(17,4))
 def test_out_of_range_GT_rejected_before_changed_kernel(self):
  b=extended();b['gt_metadata']['1']['keypoints'][0]=math.nextafter(EXTENDED_LIMIT,math.inf)
  with self.assertRaises(ValueError):prepare_mode_b(b)
 def test_identity_still_reuses_exact_Q(self):
  b=extended();p,r=prepare_mode_b(b,4,'explicit',target_supports={'1':100.});self.assertEqual(r['identity'],1);self.assertEqual(r['changed_visible'],0)
  self.assertEqual(p['categories'][0]['images'][0]['gts'][0]['_mode_b_target_error'],0.)
 def test_delta_exact_and_serialized_bits_unchanged(self):
  u=Fraction(1,2**53);eta=Fraction(1,2**1074);r=8*u/(1-8*u)
  for n in range(1,18):
   for k in [1,4,16,2**20]:
    q=r/(1-r)+2**17*eta+k*(2*u+eta)+n*u/(1-n*u)+2*n*eta
    self.assertEqual(q,visible_kernel_bound_exact(n,k));self.assertGreaterEqual(Fraction(visible_kernel_bound(n,k)),q)
 def test_candidate_v2_matches_original_core_on_constructed_fixture(self):
  path=ROOT/'legacy_reference/mode_b.py';spec=importlib.util.spec_from_file_location('original_reviewed_mode_b',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  a=fixture();self.assertEqual(mode_b_source_only(copy.deepcopy(a)),mod.mode_b_source_only(copy.deepcopy(a)))
  with self.assertRaises(ValueError):mod.validate_source_schema(extended())
 def test_new_certificate_explicitly_records_profile_and_exp_range(self):
  r=mode_b_source_only(extended());self.assertEqual(r['numerical_domain_profile'],EXTENDED_PROFILE)
  self.assertIn('2^1022',r['numerical_assumptions']['exp_reachable_argument_range'])
 def test_high_exponent_source_QD_enclosures_remain_finite(self):
  gt=dict(keypoints=[-EXTENDED_LIMIT,-EXTENDED_LIMIT,2.]*17,bbox=[0.,0.,10.,10.]);kp=[EXTENDED_LIMIT,EXTENDED_LIMIT,1.]*17
  es=exact_exponents(kp,gt,1.);self.assertTrue(all(max(e.numerator.bit_length(),e.denominator.bit_length())<MAX_BITS for e in es))
  st=source_statistics(es);self.assertTrue(all(math.isfinite(x) for x in st['q']+st['d']));self.assertGreaterEqual(st['q'][0],0.);self.assertLessEqual(st['q'][1],2**-1074)
 def test_primitive_worst_case_no_overflow(self):
  with np.errstate(over='raise',invalid='raise',under='ignore'):
   d=np.array([EXTENDED_LIMIT])-np.array([-EXTENDED_LIMIT]);s=d**2+d**2;v=s/(2**-12);e=v/(1.+2**-52)/2
  self.assertEqual(v[0],float(2**1023));self.assertTrue(np.isfinite(e[0]))
 def test_math_envelope_deliberately_rejects_next_dyadic_power(self):
  # A genuine overflow is a negative control outside the sufficient domain,
  # with the retained abstract v>=2^-12 class, not a changed COCO variance.
  with np.errstate(over='raise',invalid='raise',under='ignore'):
   c=float(2**505);d=np.array([c])-np.array([-c]);s=d**2+d**2
   with self.assertRaises(FloatingPointError):s/(2**-12)

if __name__=='__main__':unittest.main()
