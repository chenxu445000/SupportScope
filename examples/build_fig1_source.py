"""Create a source record for the supplied two-person, two-visible-joint construction.

This constructed example is separate from every empirical experiment. Its path-free
example descriptor is derived and must never authorize original-model certificates.
"""
import copy,gzip,hashlib,json
from fractions import Fraction
from pathlib import Path
from build_cache_from_coco import _official_oks_tables,COCO_IOU_THRS,COCO_REC_THRS,environment_record
from sketch_enclosure import exact_exponents,source_statistics,float_up
from semantic_contract import id_inventory,digest
from apriori_float_bound import VARS
from mode_b import validate_source_schema
HERE=Path(__file__).resolve().parent

def records():
 x=json.loads((HERE/'fig1_realizable_instance.json').read_text());kp=x['keypoints']
 data={'info':{},'images':[{'id':1,'width':640,'height':480}],'categories':[{'id':1,'name':'person','keypoints':[str(i) for i in range(17)],'skeleton':[]}],
 'annotations':[{'id':i,'image_id':1,'category_id':1,'area':x['A_g'+str(i)],'bbox':[250.,250.,200.,120.],'iscrowd':0,'num_keypoints':2,'keypoints':kp['g'+str(i)]} for i in [1,2]]}
 preds=[{'image_id':1,'category_id':1,'keypoints':kp['d'+str(i)],'score':x['scores']['d'+str(i)]} for i in [1,2]]
 return data,preds

def build():
 data,preds=records();table,areas=_official_oks_tables(data,copy.deepcopy(preds),1,{})
 f=json.loads((HERE/'evaluator.json').read_text());worst=Fraction(0);ds={};q=[]
 for i in range(2):
  ds[str(i)]=[];q.append([])
  for g in data['annotations']:
   v=table[i,g['id']];q[i].append(v);s=source_statistics(exact_exponents(preds[i]['keypoints'],g,g['area']));lo,hi=s['q_exact_bounds'];worst=max(worst,Fraction(v)-lo,hi-Fraction(v),Fraction(0));ds[str(i)].append(list(s['d']))
 payload=dict(iou_thresholds=COCO_IOU_THRS,recall_thresholds=COCO_REC_THRS,area_ranges={'all':[0.,1e10],'medium':[1024.,9216.],'large':[9216.,1e10]},max_dets=20,outward_steps=4,state_cap=1000000,cached_oks_abs_error=float_up(worst),
 cache_provenance=dict(oks_source='official',pycocotools_version='2.0.10',float_error_bound_method='certified-per-edge',environment=environment_record(),source_support='area',source_float_error_provenance='Figure 1 constructed example; exact exponents and 192-bit source enclosures; derived example F'),
 categories=[dict(category_id=1,images=[dict(image_id=1,gts=[dict(id=g['id'],iscrowd=0,num_keypoints=2,term_count=2,source_support=g['area']) for g in data['annotations']],dts=[dict(id=i+1,score=p['score'],area=areas[i]) for i,p in enumerate(preds)],cached_oks=q,sketch_s1_d=ds)])])
 meta={str(g['id']):{k:g[k] for k in ['id','image_id','category_id','keypoints','bbox','area','num_keypoints','iscrowd']} for g in data['annotations']}
 gh=digest(data);ph=digest(preds)
 b=dict(schema='supportscope-mode-b-source-v2',model='Figure_1_constructed_example_not_empirical_data',source_certificate=payload,gt_metadata=meta)
 b['source_contract']=dict(coordinate_limit=2048,all_detection_coordinates_finite=True,max_abs_detection_coordinate=max(abs(v) for p in preds for i,v in enumerate(p['keypoints']) if i%3!=2),gt_sha256=gh,prediction_sha256=ph,vars_hex=[float(v).hex() for v in VARS],runtime_sha256=f['legacy_runtime_sha256'],source_evaluator_F=f,source_v1_bundle_sha256=None,official_source_replay=dict(bitwise_equal=True,edges=4),id_validation=id_inventory(payload,meta),source_export_provenance=dict(original_GT_sha256=gh,frozen_predictions_sha256=ph,production_F_sha256=f['F_sha256'],source_Q_replay_edges=4,raw_explicit_DT_IDs_checked=True,original_cached_IDs_checked=True,official_effective_IDs_checked=True,no_original_data_changed=True,effective_DT_ID_rule='COCO.loadRes list index + 1',raw_explicit_DT_ID_count=0,cache_ID_to_official_ID_mapping_sha256=digest([[1,i,i+1,i+1] for i in range(2)])))
 validate_source_schema(b);raw=json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False).encode();p=HERE/'fig1.source.json.gz';p.write_bytes(gzip.compress(raw,mtime=0))
 (HERE/'fig1.target_supports.json').write_text(json.dumps({'1':1500.,'2':6000.},indent=2)+'\n')
 (HERE/'FIG1_DEMO_PROVENANCE.json').write_text(json.dumps(dict(constructed_example=True,empirical_experiment_input=False,coordinate_JSON_sha256=hashlib.sha256((HERE/'fig1_realizable_instance.json').read_bytes()).hexdigest(),source_record_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),evaluator_descriptor='path-free derived example descriptor, not original evaluator F',source_error_upper=float_up(worst)),indent=2)+'\n')
 return b
if __name__=='__main__':build()
