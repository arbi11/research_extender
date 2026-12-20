"""Plot the three measured designs and both mesh comparisons, using private masks."""
import argparse
from pathlib import Path
from solve7 import read,cells
from verify7 import public


def plot(work,results,out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    measured=read(results/'calls.csv')
    tables=public(measured)
    initial=read(work/'initial.csv')
    final=read(work/'final.csv')
    keys=[initial[0]['key'],initial[1]['key'],final[1]['key']]
    masks=[cells(k) for k in keys]
    forces=[[float(x['force_N']) for x in group] for group in
            (initial[::2],initial[1::2],final[1::2])]
    bg='#0e1a29'
    panel='#15283b'
    vacant='#273f54'
    iron='#bdcfe0'
    plus='#60e9c0'
    minus='#ffb36b'
    ink='#f4f8fb'
    muted='#acc4d7'
    fig=plt.figure(figsize=(14,8.5),dpi=125,facecolor=bg)
    def txt(x,y,s,size=13,color=ink,bold=False,align='left'):
        fig.text(x,y,s,ha=align,va='center',color=color,fontsize=size,
                 family='DejaVu Sans',weight='bold' if bold else 'normal')
    def rect(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,facecolor=c,edgecolor='none',zorder=0))
    txt(.04,.952,'C-CORE     /     EXPERIMENT 7     /     625 AT     /     180 IRON CELLS',12,muted,True)
    txt(.04,.88,'Does the same design lead on finer meshes?',26,ink,True)
    labels=['Previous best','Incumbent','Best new design']
    for i,mask in enumerate(masks):
        left=.04+i*.313
        rect(left,.37,.295,.45,panel)
        txt(left+.014,.787,labels[i],15,ink,True)
        txt(left+.014,.739,f'{forces[i][0]:.5f} N',18,plus if forces[i][0]==max(v[0] for v in forces) else ink,True)
        ax=fig.add_axes([left+.014,.412,.267,.30])
        ax.set(xlim=(5,26),ylim=(15,0),aspect='equal')
        ax.axis('off')
        # The reference in each changed panel is the layout immediately to its left.
        reference=masks[max(i-1,0)]
        for r in range(15):
            for c in range(5,26):
                if r<9 and 11<=c<=13:
                    continue
                z=(r,c)
                color=iron if z in mask else vacant
                sign=''
                if z in mask-reference:
                    color=plus
                    sign='+'
                elif z in reference-mask:
                    color=minus
                    sign='−'
                ax.add_patch(Rectangle((c,r),1,1,facecolor=color,edgecolor=panel,linewidth=.8))
                if sign:
                    ax.text(c+.5,r+.5,sign,ha='center',va='center',fontsize=13,color=bg,weight='bold')
        if not i:
            desc='Original mesh force shown above'
        else:
            source,=reference-mask
            target,=mask-reference
            desc=f'{source}  →  {target}'
        txt(left+.014,.394,desc,11,muted)
    txt(.04,.332,'Each move is relative to the design on its left. Coordinates are zero-based (row, column).',12,muted)
    headers=['Air-gap triangles','Previous best','Incumbent','Best new design']
    cols=[.04,.468,.699,.946]
    for j,(x,h) in enumerate(zip(cols,headers)):
        txt(x,.262,h,13,muted,True,'right' if j else 'left')
    for i in range(3):
        y=.208-i*.055
        rect(.04,y+.028,.9,.0012,vacant)
        txt(cols[0],y,f"{tables['mesh'][i]['gap_triangles']:,}",13)
        best=max(a[i] for a in forces)
        for x,vals in zip(cols[1:],forces):
            win=vals[i]==best
            txt(x,y,f'{vals[i]:.5f} N',14,plus if win else ink,win,'right')
    txt(.04,.035,'FEMM 5   •   188 new layouts and 12 verification solves   •   Half-model armature force',11,muted)
    fig.savefig(out,facecolor=bg)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('work','results','out'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    plot(a.work,a.results,a.out)
