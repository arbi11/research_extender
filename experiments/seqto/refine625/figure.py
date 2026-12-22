"""Plot the verified 625 AT masks directly from their FEMM keys, inside the private workspace."""
import argparse
from pathlib import Path
from study import completed, read, check
from validate import cells, compare


def plot(work,out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    rows=completed(type('Run',(),dict(work=work)),3)
    checks=read(work/'labels3.csv')
    pair=[next(r for r in rows if r['key']==x['key']) for x in checks]
    compare(*[dict(femm_N=r['N'],repeat_N=v['N']) for r,v in zip(pair,checks)])
    before,after=[cells(r['key']) for r in pair]
    removed,added=before-after,after-before
    check(len(before)==len(after)==180,'Iron mismatch')
    x,y=pair[0]['N'],pair[1]['N']
    bg,fg,sub='#0c1928','#f4f8fd','#adc4d9'
    iron,air='#afc3d5','#23394f'
    orange,mint='#ffac60','#55ebbe'
    fig=plt.figure(figsize=(13.6,7.8),dpi=130,facecolor=bg)

    def text(x0,y0,s,size,color=fg,bold=False):
        fig.text(x0,y0,s,color=color,fontsize=size,weight='bold' if bold else 'normal',family='DejaVu Sans')
    text(.045,.935,'C-CORE    /    625 AT     •     180 IRON CELLS     •     200 EVALUATIONS',12,sub,True)
    text(.044,.855,'One iron cell moved' if len(removed)==1 else f'{len(removed)} iron cells moved',27,fg,True)
    text(.532,.855,f'+{y-x:.5f} N    (+{100*(y/x-1):.4f}%)',23,mint,True)
    for left,tag,v,mask,change,tint,action in [
        (.045,'Previous best',x,before,removed,orange,'Removed'),
        (.532,'Updated design',y,after,added,mint,'Added')]:
        text(left,.768,tag,16,fg,True)
        text(left+.242,.768,f'{v:.5f} N',16,tint,True)
        ax=fig.add_axes([left,.194,.421,.525])
        ax.set_aspect('equal')
        ax.set_xlim(4.5,25.5)
        ax.set_ylim(14.5,-.5)
        ax.set_axis_off()
        for i in range(15):
            for j in range(5,26):
                if i<9 and 11<=j<=13:
                    continue
                c=tint if (i,j) in change else iron if (i,j) in mask else air
                ax.add_patch(Rectangle((j-.47,i-.47),.94,.94,facecolor=c,edgecolor='none'))
        for i,j in sorted(change):
            ax.add_patch(Rectangle((j-.5,i-.5),1,1,lw=1.3,edgecolor=bg,facecolor=tint,clip_on=False))
            ax.text(j,i,'−' if action=='Removed' else '+',ha='center',va='center',fontsize=15,color=bg,weight='bold')
        coords='   '.join(f'({r}, {c})' for r,c in sorted(change))
        text(left,.132,f'{action} at {coords}',13,tint,True)
    text(.045,.051,'Coordinates are zero-based (row, column). Light cells are iron. The fixed cutout stays empty in this view.',12,sub)
    fig.savefig(out,facecolor=bg)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    plot(a.work,a.out)
