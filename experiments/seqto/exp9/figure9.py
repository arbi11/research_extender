"""Plot every paired difference and the change in the strongest and weakest cases."""
import argparse
from pathlib import Path
from verify9 import public,read,check
from validate import cells


def plot(work,base,out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator
    data=read(base/'pairs.csv')
    report=public(data)
    summary=report['overall'][0]
    ranked=sorted(data,key=lambda r:float(r['delta_N']))
    choices=read(work/'choices.csv')
    bg='#0e1a29'
    panel='#15283d'
    blank='#263e54'
    iron='#b8cfdf'
    ink='#f4f8fb'
    mute='#afc5d9'
    up='#5ee8bf'
    dn='#ffab69'
    fig=plt.figure(figsize=(11,11.7),dpi=135,facecolor=bg)
    def txt(x,y,label,fs=13,color=ink,bold=False,align='left'):
        fig.text(x,y,label,ha=align,va='center',color=color,fontsize=fs,
                 family='DejaVu Sans',weight='bold' if bold else 'normal')
    def rect(x,y,w,h,color):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,facecolor=color,edgecolor='none',zorder=0))
    txt(.052,.957,'EXPERIMENT 9     /     C-CORE     /     625 AT     /     200 FEMM SOLVES',12,mute,True)
    txt(.05,.895,f"Iron relocation improved {summary['wins']} of 100 designs",24,ink,True)
    txt(.052,.848,'Move one iron cell from (14, 8) to (8, 23). Keep the other 179 fixed.',14,mute)
    ax=fig.add_axes([.109,.558,.845,.239],facecolor=bg)
    changes=[float(r['delta_N']) for r in ranked]
    ax.bar(range(1,len(changes)+1),changes,width=.84,color=[up if x>0 else dn for x in changes])
    ax.axhline(0,color=iron,lw=1)
    ax.set_xlim(.3,100.7)
    ax.set_xticks([1,10,20,30,40,50,60,70,80,90,100])
    ax.set_ylabel('Force change (N)',color=mute,fontsize=11,labelpad=6)
    ax.set_xlabel('Pairs ordered by change in force',color=mute,fontsize=11,labelpad=6)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.tick_params(colors=mute,length=0,pad=5,labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=blank,lw=.65)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i,(title,label,color) in enumerate([
        ('Decreases',str(summary['losses']),dn),('Mean change',f"{summary['mean_N']:+.3f} N",up),
        ('Median change',f"{summary['median_N']:+.3f} N",up),('Gains above 0.1 N',str(summary['above_01']),ink)]):
        x=.052+.228*i
        txt(x,.474,title,11,mute)
        txt(x,.441,label,18,color,True)
    for j,r in enumerate((ranked[0],ranked[-1])):
        left=.05+j*.463
        rect(left,.089,.438,.304,panel)
        txt(left+.018,.365,('Largest loss' if not j else 'Largest gain')+f"   /   Pair {r['pair']}",12,ink,True)
        txt(left+.416,.365,f"{float(r['delta_N']):+.3f} N",14,dn if not j else up,True,'right')
        a,b=[cells(choices[int(r[t+'_call'])-1]['key']) for t in ('before','after')]
        check(len(a-b)==len(b-a)==1,'Invalid comparison')
        diagram=fig.add_axes([left+.035,.134,.368,.206])
        diagram.set(xlim=(5,26),ylim=(15,0),aspect='equal')
        diagram.axis('off')
        for i in range(15):
            for c in range(5,26):
                if i<9 and 11<=c<=13:
                    continue
                z=(i,c)
                color,sign=(iron if z in b else blank),''
                if z in a-b:
                    color,sign=dn,'−'
                if z in b-a:
                    color,sign=up,'+'
                diagram.add_patch(Rectangle((c,i),1,1,facecolor=color,edgecolor=panel,linewidth=.47))
                if sign:
                    diagram.text(c+.5,i+.5,sign,ha='center',va='center',fontsize=11,weight='bold',color=bg)
        txt(left+.219,.113,f"{float(r['before_N']):.4f} N    →    {float(r['after_N']):.4f} N",12,ink,False,'center')
    txt(.05,.056,'Light cells are fixed iron. Orange marks removal and green marks addition.',11,mute)
    txt(.05,.029,'The sample covers five related design families on the original mesh. Coordinates start at zero.',10,mute)
    fig.savefig(out,facecolor=bg)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('work','results','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    a=parser.parse_args()
    plot(a.work,a.results,a.out)
