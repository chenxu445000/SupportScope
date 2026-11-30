# Is the Figure 1(a) toy geometrically realizable? Build real 2D keypoints and run unmodified pycocotools.
import math, contextlib, io, numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
SIG = np.array([.26,.25,.25,.35,.35,.79,.79,.72,.72,.62,.62,1.07,1.07,.87,.87,.89,.89])/10.0
VARS = (SIG*2)**2
E = {("d1","g1"):[0.0,2.5], ("d1","g2"):[0.7,0.7], ("d2","g1"):[3.0,3.0], ("d2","g2"):[0.1,0.1]}
A1, A2 = 1000.0, 4000.0          # g2 four times larger than g1 (needs 2.25 <= A2/A1 <= 11 for joint 1)
J = [0, 5]                        # two visible joints: nose, left shoulder
r = lambda d,g,j,k: math.sqrt(E[(d,g)][k]*2*VARS[j]*((A1 if g=="g1" else A2)+np.spacing(1)))
pts = {n: [0.0]*51 for n in ("d1","d2","g1","g2")}
for k,j in enumerate(J):
    base = np.array([300.0+80*k, 300.0])
    g1 = base; d1 = g1 + np.array([r("d1","g1",j,k),0.0])
    found=False
    for th in np.linspace(0, 2*math.pi, 3600, endpoint=False):
        g2 = d1 + r("d1","g2",j,k)*np.array([math.cos(th), math.sin(th)])
        R1, R2, D = r("d2","g1",j,k), r("d2","g2",j,k), np.linalg.norm(g2-g1)
        if abs(R1-R2) <= D <= R1+R2 and D>0:
            a=(R1**2-R2**2+D**2)/(2*D); h=math.sqrt(max(R1**2-a**2,0)); u=(g2-g1)/D
            d2 = g1 + a*u + h*np.array([-u[1],u[0]]); found=True; break
    assert found, f"joint {j} not realizable"
    for n,p in (("g1",g1),("g2",g2),("d1",d1),("d2",d2)):
        pts[n][3*j:3*j+3] = [float(p[0]), float(p[1]), 2 if n.startswith("g") else 1]
def ap50(scale):
    anns=[{"id":i+1,"image_id":1,"category_id":1,"keypoints":pts[n],"num_keypoints":2,"iscrowd":0,
           "area":A*scale,"bbox":[250,250,200,120]} for i,(n,A) in enumerate((("g1",A1),("g2",A2)))]
    gd={"info":{},"licenses":[],"images":[{"id":1,"width":800,"height":800}],"annotations":anns,
        "categories":[{"id":1,"name":"person","supercategory":"person","keypoints":[str(i) for i in range(17)],"skeleton":[]}]}
    dts=[{"image_id":1,"category_id":1,"keypoints":pts["d1"],"score":0.9},{"image_id":1,"category_id":1,"keypoints":pts["d2"],"score":0.8}]
    with contextlib.redirect_stdout(io.StringIO()):
        g=COCO(); g.dataset=gd; g.createIndex(); d=g.loadRes(dts)
        e=COCOeval(g,d,"keypoints"); e.evaluate(); e.accumulate(); e.summarize()
    oks = e.ious[(1,1)]
    return e.stats[1], oks
for s in (1.0, 1.5):
    ap, oks = ap50(s); print(f"support x{s}: AP@0.5 = {ap:.4f}; OKS rows d1,d2 / cols g1,g2:\n{np.round(oks,4)}")
