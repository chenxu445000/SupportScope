"""Keep the existing full-box/OCHuman panels, with unchanged input values."""
from pathlib import Path
import csv,json,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
F=Path(__file__).resolve().parents[1]
W=F
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,'xtick.labelsize':8,'ytick.labelsize':8.5,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42})
with (F/'data/record_model_results.csv').open(encoding='utf-8-sig') as f:data={(r['setting'],r['model'],r['format']):r for r in csv.DictReader(f)}
models=['detrpose_s','torchvision_keypointrcnn','vitpose_plus_small','yolo11n_pose'];labels=['DETRPose-S','Keypoint R-CNN','ViTPose+ Small','YOLO11n-Pose']
fig,axes=plt.subplots(1,2,figsize=(6.5,2.15),sharey=True);fig.subplots_adjust(wspace=.15,left=.155,right=.99,top=.84,bottom=.30)
evidence=[]
for ax,setting,title,limits in zip(axes,['COCOFULL','OCH053'],['COCO, full box','OCHuman, 0.53 × box'],[(-1.,19.),(-14.5,1.5)]):
    for y,model in zip(range(3,-1,-1),models):
        a=data[setting,model,'OKS record'];b=data[setting,model,'sensitivity record'];source=float(b['source_AP'])
        vals={k:float(b[k]) for k in ['source_AP','official_target_AP','AP_lower','AP_upper']};vals.update(OKS_lower=float(a['AP_lower']),OKS_upper=float(a['AP_upper']),model=model,setting=setting);evidence.append(vals)
        ax.plot([float(a['AP_lower'])-source,float(a['AP_upper'])-source],[y,y],color='#C8C8C8',lw=6.5,solid_capstyle='butt')
        ax.plot([float(b['AP_lower'])-source,float(b['AP_upper'])-source],[y,y],color='#009E73',lw=3.2,solid_capstyle='butt')
        ax.plot(float(b['official_target_AP'])-source,y,'o',ms=4.2,color='#222222')
    ax.axvline(0,color='#D55E00',lw=.9,ls=(0,(4,2)));ax.set_title(title,pad=4);ax.set_yticks(range(3,-1,-1));ax.set_yticklabels(labels);ax.set_ylim(-.6,3.6);ax.set_xlim(*limits);ax.set_xticks([0,5,10,15] if setting=='COCOFULL' else [-10,-5,0]);ax.grid(axis='x',color='#EEEEEE',lw=.6);ax.set_xlabel('AP change (points)')
axes[1].spines['left'].set_visible(False);axes[1].tick_params(axis='y',length=0)
h=[Line2D([],[],color='#C8C8C8',lw=6.5,label='OKS-only bound'),Line2D([],[],color='#009E73',lw=3.2,label='SupportScope bound'),Line2D([],[],color='#222222',marker='o',ms=4.2,lw=0,label='true change'),Line2D([],[],color='#D55E00',lw=.9,ls=(0,(4,2)),label='no change')]
fig.legend(handles=h,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.57,-.03),handlelength=2.,columnspacing=1.6)
fig.savefig(F/'fig_results_three_rules.pdf',bbox_inches='tight',pad_inches=.02,metadata={'CreationDate':None,'ModDate':None,'Author':'','Creator':'Matplotlib'})
fig.savefig(W/'new_figure4.png',dpi=150,bbox_inches='tight');plt.close(fig)
