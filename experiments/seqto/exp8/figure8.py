"""Render the five private designs with the measured trajectory for each group."""
import argparse
from pathlib import Path
from plan8 import read,RECORD
from validate import cells


def draw(work,base,out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    starts=read(work/'starts_picks.csv')
    finals=read(work/'repeats_picks.csv')
    groups=read(base/'groups.csv')
    best=max(float(g['best_N']) for g in groups)
    bg='#0e1a29'
    panel='#14273c'
    bright='#f4f8fb'
    sub='#adc3d9'
    dark='#263f57'
    mint='#59eabe'
    amber='#ffb36b'
    iron='#b6c9dd'
    fig=plt.figure(figsize=(15.2,8.9),dpi=125,facecolor=bg)
    def text(x,y,s,size=13,c=bright,bold=False,align='left'):
        fig.text(x,y,s,ha=align,va='center',color=c,fontsize=size,
                 family='DejaVu Sans',weight='bold' if bold else 'normal')
    def box(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,facecolor=c,edgecolor='none',zorder=0))
    text(.037,.949,'EXPERIMENT 8     /     C-CORE     /     625 AT     /     180 IRON CELLS',12,sub,True)
    text(.037,.872,'Five starting geometries, 40 solves each',26,bright,True)
    text(.037,.797,'Changes from each start to its best result',13,sub)
    for x,c,name in [(.475,iron,'Iron retained'),(.653,mint,'Iron added'),(.809,amber,'Iron removed')]:
        box(x,.788,.011,.019,c)
        text(x+.015,.797,name,12,sub)
    for i,(seed,top,group) in enumerate(zip(starts,finals,groups)):
        left=.036+i*.188
        end=float(group['best_N'])
        box(left,.452,.176,.289,panel)
        text(left+.011,.707,group['group'],16,mint if end==best else bright,True)
        text(left+.163,.707,'Policy s'+seed['policy'],11,sub,False,'right')
        ax=fig.add_axes([left+.009,.487,.158,.196])
        ax.set(xlim=(5,26),ylim=(15,0),aspect='equal')
        ax.axis('off')
        a,b=cells(seed['key']),cells(top['key'])
        for r in range(15):
            for c in range(5,26):
                if r<9 and 11<=c<=13:
                    continue
                z=(r,c)
                color=iron if z in b else dark
                if z in b-a:
                    color=mint
                if z in a-b:
                    color=amber
                ax.add_patch(Rectangle((c,r),1,1,facecolor=color,edgecolor=panel,linewidth=.48))
        changed=len(a-b)
        text(left+.088,.476,f"{changed} cell"+('s' if changed!=1 else '')+' relocated',11,sub,False,'center')
    headers=['Group','Start','After 20','Best','Repeat','Gain','From record¹']
    cols=[.039,.234,.38,.52,.66,.794,.956]
    for j,(x,h) in enumerate(zip(cols,headers)):
        text(x,.401,h,12,sub,True,'right' if j else 'left')
    for i,g in enumerate(groups):
        y=.352-i*.054
        box(.037,y+.027,.929,.0011,dark)
        text(cols[0],y,g['group'],13,bright,True)
        vals=[float(g[k]) for k in ('start_N','after_20_N','best_N','repeat_N','gain_N')]
        for j,v in enumerate(vals,1):
            lead=j==3 and v==best
            fmt=f'{v:+.4f}' if j==5 else f'{v:.4f}'
            text(cols[j],y,fmt,13,mint if lead else bright,j==3,'right')
        text(cols[-1],y,f"{float(g['best_N'])-RECORD:+.4f}",13,sub,False,'right')
    text(.038,.073,'Forces in N. Each repeat used a fresh FEMM session. The 200 solves include all five repeats.',11,sub)
    text(.038,.036,f'¹ Difference from the prior benchmark of {RECORD:.5f} N on the original mesh.',11,sub)
    fig.savefig(out,facecolor=bg)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('work','results','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args()
    draw(a.work,a.results,a.out)
