"""Metadata compatibility and supplied geometric counterexample regressions."""
import contextlib,copy,hashlib,io,json,sys,unittest
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
from build_fig1_source import records
from mode_b import mode_b_source_only
import gzip

def official(data,preds):
 with contextlib.redirect_stdout(io.StringIO()):
  gt=COCO();gt.dataset=copy.deepcopy(data);gt.createIndex();dt=gt.loadRes(copy.deepcopy(preds));e=COCOeval(gt,dt,'keypoints');e.evaluate();e.accumulate();e.summarize()
 return e

class MetadataAndFigure1(unittest.TestCase):
 def test_missing_info_failure_and_repair_preserves_all_eval_bits(self):
  data,preds=records();a=official(data,preds);del data['info']
  with self.assertRaises(KeyError):official(data,preds)
  before=copy.deepcopy(data);data['info']={};b=official(data,preds)
  for k in ['precision','recall','scores']:
   self.assertTrue(np.array_equal(a.eval[k].view('u8'),b.eval[k].view('u8')))
  self.assertTrue(np.array_equal(a.stats.view('u8'),b.stats.view('u8')))
  self.assertEqual(before,{k:v for k,v in data.items() if k!='info'})
 def test_existing_info_is_preserved_and_irrelevant_to_AP(self):
  data,preds=records();data['info']={'description':'metadata regression'};a=official(data,preds)
  repaired=copy.deepcopy(data)
  if 'info' not in repaired:repaired['info']={}
  self.assertEqual(repaired['info'],data['info']);b=official(repaired,preds)
  self.assertTrue(np.array_equal(a.stats.view('u8'),b.stats.view('u8')))
 def test_figure1_official_AP_and_preference_switch(self):
  data,preds=records();a=official(data,preds)
  for g in data['annotations']:g['area']*=1.5
  b=official(data,preds)
  self.assertEqual(float(a.stats[1]).hex(),float(1.).hex())
  self.assertEqual(float(b.stats[1]).hex(),float(0.5049504950495048).hex())
  qa=a.ious[1,1];qb=b.ious[1,1]
  self.assertTrue(np.all(qb>qa));self.assertEqual(int(np.argmax(qa[0])),0);self.assertEqual(int(np.argmax(qb[0])),1)
 def test_figure1_source_only_certificate_contains_official_cells(self):
  here=Path(__file__).resolve().parents[1]/'examples';b=json.loads(gzip.decompress((here/'fig1.source.json.gz').read_bytes()));f=json.loads((here/'evaluator.json').read_text())
  r=mode_b_source_only(b,4,'explicit',target_supports={'1':1500.,'2':6000.},target_evaluator_F=f)
  data,preds=records()
  for g in data['annotations']:g['area']*=1.5
  e=official(data,preds)
  for s in r['slices']:
   if s['available']:
    ai=list(e.params.areaRngLbl).index(s['area']);ti=list(e.params.iouThrs).index(s['threshold']);v=e.eval['precision'][ti,:,0,ai,0]
    self.assertTrue(all(lo<=x<=hi for lo,x,hi in zip(s['precision_lower'],v,s['precision_upper'])))
if __name__=='__main__':unittest.main()
