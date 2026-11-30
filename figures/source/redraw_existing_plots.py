"""Restyle existing exported plot data; no predictions or source production."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
GREY='#8C8C8C';GREEN='#009E73';ORANGE='#E69F00';NEG='#D55E00'

def width_plot():
 rows=list(csv.DictReader((ROOT/'data/area_change_bins.csv').open()));x=np.array([float(r['mid']) for r in rows])
 fig,(a,b)=plt.subplots(1,2,figsize=(6.5,2.05),gridspec_kw={'wspace':.4})
 for key,col,label in [('B1',GREY,'OKS-only'),('S1',ORANGE,'Sensitivity bound'),('both',GREEN,'SupportScope')]:
  vals={q:np.array([float(r[key+'_'+q]) for r in rows]) for q in ['q25','median','q75']}
  a.plot(x,vals['median'],color=col,lw=1.5,label=label);a.fill_between(x,vals['q25'],vals['q75'],color=col,alpha=.18,lw=0)
 a.set_xscale('log');a.set_yscale('log');a.set_xlabel(r'Normalizing-area change $|\log\alpha|$');a.set_ylabel('Target OKS interval width');a.set_title('(a) Pairwise interval width');a.legend(frameon=False)
 for key,col,label in [('B1',GREY,'OKS-only'),('both',GREEN,'SupportScope')]:b.plot(x,[float(r[key+'_unresolved']) for r in rows],color=col,lw=1.5,marker='o',ms=2.5,label=label)
 b.set_xscale('log');b.set_xlabel(r'Normalizing-area change $|\log\alpha|$');b.set_ylabel('Unresolved threshold decisions');b.set_title('(b) Intervals crossing a threshold');b.legend(frameon=False)
 fig.savefig(ROOT/'fig3_edge_width.pdf',bbox_inches='tight',pad_inches=.02,metadata={'Creator':'Matplotlib','Author':'','CreationDate':None,'ModDate':None});plt.close(fig)

def slices_plot():
 models=['detrpose_s','torchvision_keypointrcnn','vitpose_plus_small','yolo11n_pose'];labels=['DETRPose-S','Keypoint R-CNN','ViTPose+ Small','YOLO11n-Pose'];areas=['all','medium','large'];thresholds=[.5+.05*i for i in range(10)]
 rows=[r for r in csv.DictReader((ROOT/'data/slice_outcomes.csv').open()) if r['K']=='4'];lookup={(r['model'],r['area'],round(float(r['threshold']),2)):r for r in rows}
 fig,axes=plt.subplots(1,3,figsize=(6.5,2.4),sharey=True,gridspec_kw={'wspace':.08})
 for ai,area in enumerate(areas):
  grid=[];ys=[]
  for model,label in zip(models,labels):
   for kind,kindlabel in [('b1','OKS-only'),('mode_b','SupportScope')]:
    values=[]
    for t in thresholds:
     r=lookup[model,area,round(t,2)];lo=float(r[kind+'_lower']);hi=float(r[kind+'_upper']);c=float(r['canonical_ap']);values.append(1 if lo>c else -1 if hi<c else 0)
    grid.append(values);ys.append(label+' / '+kindlabel)
  ax=axes[ai];ax.imshow(np.array(grid),cmap=ListedColormap([NEG,'#DDDDDD',GREEN]),vmin=-1,vmax=1,aspect='auto',interpolation='nearest');ax.set_xticks(range(10));ax.set_xticklabels([f'{t:.2f}' for t in thresholds],rotation=90);ax.set_title('Area: '+area);ax.set_xlabel('OKS threshold');ax.set_yticks(range(len(ys)));ax.set_yticklabels(ys,fontsize=7.5)
  for y in range(1,len(grid),2):ax.axhline(y+.5,color='white',lw=1.5)
  for y,row in enumerate(grid):
   for x,value in enumerate(row):
    if value==-1:ax.add_patch(Rectangle((x-.5,y-.5),1,1,fill=False,ec='black',lw=1))
 fig.legend(handles=[Patch(color=GREEN,label='Certified increase'),Patch(color=NEG,label='Certified decrease'),Patch(color='#DDDDDD',label='Unresolved')],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.55,1.07))
 fig.savefig(ROOT/'fig4_slice_heatmap.pdf',bbox_inches='tight',pad_inches=.02,metadata={'Creator':'Matplotlib','Author':'','CreationDate':None,'ModDate':None});plt.close(fig)
if __name__=='__main__':width_plot();slices_plot()
