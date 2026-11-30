"""Constructed illustration only; no benchmark inputs or experimental results.

Run: python3 make_triangulation_example.py --output-dir output
All proof checks use fractions.Fraction. Matplotlib is used only for drawing.
The COCO variance is the existing released joint-zero binary64 value.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse,json,math

def exact_example():
    p=(F(1),F(1));centers=[(F(0),F(0)),(F(4),F(0)),(F(0),F(3))]
    area=F(100);epsilon=F(1,2**52)
    variance_hex='0x1.626b2f23033a6p-9'
    assert ((2*(0.26/10))**2).hex()==variance_hex
    variance=F.from_float(float.fromhex(variance_hex))
    r2=[sum((a-b)**2 for a,b in zip(p,g)) for g in centers]
    errors=[r/(2*variance*(area+epsilon)) for r in r2]
    recovered_r2=[e*2*variance*(area+epsilon) for e in errors]
    assert recovered_r2==r2
    # Subtract the first circle equation from each of the other two.
    g0=centers[0];norm=lambda g:sum(x*x for x in g)
    rows=[tuple(2*(a-b) for a,b in zip(g,g0)) for g in centers[1:]]
    rhs=[norm(g)-norm(g0)+r2[0]-r for g,r in zip(centers[1:],r2[1:])]
    (a,b),(c,d)=rows;det=a*d-b*c;assert det!=0
    recovered=((rhs[0]*d-b*rhs[1])/det,(a*rhs[1]-rhs[0]*c)/det)
    assert recovered==p
    residuals=[sum((a-b)**2 for a,b in zip(recovered,g))-r for g,r in zip(centers,r2)]
    assert residuals==[0,0,0]
    # Any common point must solve this nonsingular linear system, hence is p.
    encode=lambda v:{'numerator':v.numerator,'denominator':v.denominator}
    result=dict(kind='constructed illustration, not an experiment',status='PASS',
        equation='e_i = squared_distance / (2 v_i (A_s + epsilon))',
        COCO_joint_index=0,variance_binary64_hex=variance_hex,variance=encode(variance),
        area=encode(area),epsilon=encode(epsilon),
        ground_truth=[[encode(x) for x in g] for g in centers],
        prediction=[encode(x) for x in p],
        errors=[encode(e) for e in errors],
        squared_radii=[encode(r) for r in r2],
        recovered_squared_radii=[encode(r) for r in recovered_r2],
        linear_rows=[[encode(x) for x in row] for row in rows],
        linear_rhs=[encode(x) for x in rhs],determinant=encode(det),
        recovered_prediction=[encode(x) for x in recovered],
        circle_residuals=[encode(x) for x in residuals],
        exact_common_point_unique=True,all_checks='exact rational equality; no tolerance',
        numerical_experiment_results_changed=False)
    return result,p,centers,r2

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,default=Path('output'));args=ap.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    result,p,centers,r2=exact_example()
    (args.output_dir/'triangulation_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    fig,ax=plt.subplots(figsize=(4.2,3.6))
    colors=['#7b8490','#517897','#a3aaa9']
    offsets=[(-18,-20),(12,-20),(-18,11)]
    for j,(g,r,color,off) in enumerate(zip(centers,r2,colors,offsets),1):
        x,y=map(float,g);ax.add_patch(Circle((x,y),math.sqrt(float(r)),fill=False,color=color,lw=1.5))
        ax.scatter([x],[y],s=36,c=color,zorder=5)
        ax.annotate(r'$g_'+str(j)+r'$'+' ('+str(int(x))+', '+str(int(y))+')',(x,y),xytext=off,textcoords='offset points')
        ax.plot([x,float(p[0])],[y,float(p[1])],color=color,ls='--',lw=1)
    ax.scatter([float(p[0])],[float(p[1])],s=65,c='#009e73',zorder=7)
    ax.annotate(r'$p=(1,1)$',(1,1),xytext=(30,20),textcoords='offset points',color='#007d5c',weight='bold',arrowprops={'arrowstyle':'-','color':'#007d5c'})
    ax.set(xlim=(-2.6,7.6),ylim=(-3.6,5.6));ax.set_aspect('equal');ax.axis('off')
    fig.tight_layout(pad=.15)
    fig.savefig(args.output_dir/'fig_joint_triangulation.pdf',bbox_inches='tight',metadata={'Title':'Constructed joint-location example','Author':'','Creator':'Anonymous example script','CreationDate':None,'ModDate':None})
    fig.savefig(args.output_dir/'fig_joint_triangulation.png',dpi=200,bbox_inches='tight')
    plt.close(fig)
    (args.output_dir/'triangulation_verification.log').write_text('PASS: equation (1) yields the stored rational errors.\nPASS: all squared radii are recovered exactly.\nPASS: the circle-difference system has nonzero determinant.\nPASS: the recovered prediction equals the chosen prediction exactly.\nPASS: all three circle residuals equal zero.\nPASS: any common point must equal this unique solution.\nConstructed example only. No benchmark experiment was run.\n')
    print('PASS: exact rational example verified; figure generated.')

if __name__=='__main__':main()
