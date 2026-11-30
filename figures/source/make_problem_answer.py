"""Figure 1 from the unchanged COCO rows used in the earlier three-rule plot."""
from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT=Path(__file__).resolve().parents[1]
with (OUT/'data/record_model_results.csv').open(encoding='utf-8-sig') as f:
    rows={(r['model'],r['format']):r for r in csv.DictReader(f) if r['setting']=='COCO053'}
models=[('detrpose_s','DETRPose-S'),('torchvision_keypointrcnn','Keypoint R-CNN'),('vitpose_plus_small','ViTPose+ Small'),('yolo11n_pose','YOLO11n-Pose')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,(a,b)=plt.subplots(1,2,figsize=(6.3,2.95),sharey=True,gridspec_kw={'width_ratios':[1.12,1]})
fig.subplots_adjust(left=.19,right=.98,bottom=.25,top=.85,wspace=.25)
data=[]
for y,(key,name) in enumerate(models):
    r0=rows[key,'OKS record'];r1=rows[key,'sensitivity record']
    source,target=float(r1['source_AP']),float(r1['official_target_AP'])
    lo0,hi0=float(r0['AP_lower'])-source,float(r0['AP_upper'])-source
    lo1,hi1=float(r1['AP_lower'])-source,float(r1['AP_upper'])-source
    assert lo0<0<hi0 and 0<lo1<=hi1
    a.plot([source,target],[y,y],color='#b5b5b5',lw=1.3,zorder=1)
    a.scatter([source],[y],color='#0072B2',marker='o',s=22,zorder=3)
    a.scatter([target],[y],color='#D55E00',marker='s',s=20,zorder=3)
    a.annotate(f'{source:.4f}',(source,y),xytext=(-2,9),textcoords='offset points',ha='center',fontsize=7)
    a.annotate(f'{target:.4f}',(target,y),xytext=(2,-14),textcoords='offset points',ha='center',fontsize=7)
    b.plot([lo0,hi0],[y,y],color='#C8C8C8',lw=7,solid_capstyle='butt',zorder=1)
    b.plot([lo1,hi1],[y,y],color='#009E73',lw=3,solid_capstyle='butt',zorder=2)
    b.scatter([target-source],[y],color='#222222',s=12,zorder=3)
    data.append(dict(model=key,source_AP=source,target_AP=target,OKS_lower_change=lo0,OKS_upper_change=hi0,SupportScope_lower_change=lo1,SupportScope_upper_change=hi1))
a.set_yticks(range(len(models)),[name for key,name in models]);a.set_ylim(3.55,-.55)
a.set_xlim(41.5,75);a.set_xticks([]);a.set_xlabel('AP (points)')
b.axvline(0,color='#E69F00',lw=.9,ls='--',zorder=0);b.set_xlim(-2.2,4.15);b.set_xticks([-2,0,2,4]);b.set_xlabel('AP change (points)');b.tick_params(axis='y',left=False)
a.set_title('(a) Same predictions, different AP',pad=12);b.set_title('(b) Sensitivity certifies an increase',pad=12)
for ax in [a,b]:
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
a.legend(handles=[Line2D([],[],color='#0072B2',marker='o',lw=0,label='COCO annotated area'),Line2D([],[],color='#D55E00',marker='s',lw=0,label='xtcocotools 0.53 × box')],loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,fontsize=6.9,ncol=1,handletextpad=.4,labelspacing=.3)
b.legend(handles=[Line2D([],[],color='#C8C8C8',lw=5,label='OKS only'),Line2D([],[],color='#009E73',lw=3,label='SupportScope')],loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,fontsize=7,ncol=1,handlelength=1.5,labelspacing=.3)
fig.savefig(OUT/'fig1_problem_answer.pdf',bbox_inches='tight',pad_inches=.025,metadata={'Creator':'Matplotlib','Author':'','CreationDate':None,'ModDate':None})
fig.savefig(OUT/'fig1_problem_answer.png',bbox_inches='tight',pad_inches=.025,dpi=200)
print(json.dumps({'source':'unchanged record_model_results.csv, COCO053 OKS/sensitivity rows','observations':data,'new_empirical_results':False},indent=2))
