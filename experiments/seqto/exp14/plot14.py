"""Private figure of two observed choices and the matched outcomes."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from report14 import HERE, evaluate, load
from diagnostics14 import diagnose

bg='#0b1827'
panel='#122539'
fg='#f2f6fa'
gray='#b7c8d8'
blue='#89bfff'
mint='#50e4bc'
gold='#ffc470'
ink='#081521'


def plot(work,out):
    pairs,report=evaluate(HERE/'results')
    extra=diagnose(HERE/'results')
    native=load(work/'paired.csv')
    def mask(i):
        return np.unpackbits(np.frombuffer(bytes.fromhex(native[i-1]['key']),dtype=np.uint8))[:630].reshape(18,35).astype(int)
    fig=plt.figure(figsize=(11.6,13.2),facecolor=bg)
    def label(x,y,s,pt=13,color=fg,bold=False,align='left'):
        fig.text(x,y,s,fontsize=pt,color=color,fontweight='bold' if bold else 'normal',
                 ha=align,va='center',family='DejaVu Sans')
    def box(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,fc=c,ec='none',transform=fig.transFigure,zorder=-2))
    label(.05,.961,'SEQTO     /     EXPERIMENT 14                                      625 AT     •     200 FEMM SOLVES',12,mint,True)
    label(.05,.914,'Field direction helped choose repairs',27,fg,True)
    label(.05,.875,'Both models could move one iron cell or stay. They agreed on 20 of 28 starts.',14,gray)
    box(.05,.763,.9,.082,panel)
    for x,val,desc in [(.073,'+1.007 N','Mean edge over scalar'),(.378,'7 of 8','Disagreements won'),(.67,'73.35566 N','Best fresh design')]:
        label(x,.817,val,19,mint if x<.65 else fg,True)
        label(x,.786,desc,12,gray)
    label(.05,.728,'Mean gain over each starting design',17,fg,True)
    label(.948,.728,'Best choice¹',11,gray,True,'right')
    data=report['policies']
    for j,(name,k,color) in enumerate([('Geometry only','topology',gray),('Scalar field','scalar',blue),('Field direction','direction',mint),('Simple rule²','rule',gold),('Best in hindsight','oracle',fg)]):
        y=.683-.037*j
        row=extra['heuristic'] if k=='rule' else report['oracle'] if k=='oracle' else data[k]
        label(.05,y,name,12.5,color,k=='direction')
        v=row['mean_N']
        box(.275,y-.006,.417,.012,panel)
        box(.275,y-.006,.417*v/8,.012,color)
        label(.805,y,f'+{v:.3f} N',12.5,color,True,'right')
        label(.946,y,str(row.get('oracle_ties',28))+' / 28',12.5,color,False,'right')
    label(.05,.496,'¹ Best of four edits and staying. Two starts account for 76% of the directional advantage.',11.6,gray)
    label(.05,.471,'² After reviewing results, we tried moving iron from the lower-field donor to the higher-field vacancy.',11.2,gold)
    for j,i in enumerate([13,28]):
        x=.05+.465*j
        r=pairs[i-1]
        box(x,.112,.435,.322,panel)
        label(x+.018,.409,['13    Same donor, different vacancy','28    Same vacancy, different donor'][j],12.1,fg,True)
        label(x+.018,.385,f"Starting force   {r['start_N']:.3f} N",11,gray)
        ax=fig.add_axes([x+.018,.179,.399,.186],facecolor=panel)
        ax.set_aspect('equal')
        p=mask(i)
        B=np.load(work/'flux'/f'{i:03d}.npy')
        # Horizontal axis y, vertical axis x, matching the array with row zero at bottom.
        for a,b in np.argwhere(p):
            ax.add_patch(Rectangle((b-.49,a-.49),.98,.98,fc='#315472',ec='none'))
        mag=np.linalg.norm(B,axis=-1)
        a,b=np.where((p==1)&(mag>.02))
        ax.quiver(b,a,B[a,b,1],B[a,b,0],angles='xy',scale_units='xy',scale=2.50,
                  width=.0052,headwidth=3.6,headlength=3.6,pivot='middle',color='#d3e8fc',minlength=0)
        ds=mask(r['direction_call'])-p
        ss=mask(r['scalar_call'])-p
        for a,b in np.argwhere((ds!=0)|(ss!=0)):
            shared=ds[a,b]==ss[a,b]
            color=fg if shared else mint if ds[a,b] else blue
            ax.scatter([b],[a],s=175,edgecolor=ink,linewidth=1.1,c=[color],zorder=4)
            ax.text(b,a,'+' if max(ds[a,b],ss[a,b])>0 else '−',fontsize=12,color=ink,
                    ha='center',va='center',zorder=5,fontweight='bold')
        ax.set(xlim=(4,26),ylim=(-1,15))
        ax.axis('off')
        label(x+.018,.150,'Scalar',11.5,blue,True)
        label(x+.191,.150,f"{r['scalar_N']:+.3f} N".replace('-','−'),11.5,blue,True,'right')
        label(x+.208,.150,'Direction',11.5,mint,True)
        label(x+.420,.150,f"{r['direction_N']:+.3f} N",11.5,mint,True,'right')
        label(x+.018,.127,['Filling the notch recovered 14.19 N more.','Changing the donor turned a loss into a gain.'][j],10.5,gray)
    label(.05,.086,'Arrows show the starting field in iron.  + adds a cell,  − removes one. White marks the shared cell.',11.4,gray)
    label(.05,.052,'The confirmed record remains 73.79337 N. No starting design exceeded 70.65 N.',12.3,fg,True)
    fig.savefig(out,dpi=170,facecolor=bg)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    plot(a.work,a.out)
