"""Two actual rejected moves. Draw only the 15 by 21 design window in array order."""
import csv
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BG='#0c1929'
FG='#f4f8fc'
SUB='#bfd0e2'
REMOVE='#ff967a'
ADD='#58efcd'
IRON='#5b99db'


def mask(row):
    return np.unpackbits(np.frombuffer(bytes.fromhex(row['key']),np.uint8))[:630].reshape(18,35).astype(bool)


def draw(work,out):
    with (work/'paired.csv').open() as f:
        rows={int(r['call']):r for r in csv.DictReader(f)}
    with (work/'decisions.csv').open() as f:
        decisions={int(r['parent']):r for r in csv.DictReader(f)}
    fig=plt.figure(figsize=(8.4,11.6),dpi=165,facecolor=BG)
    def label(x,y,s,size=13,ink=FG,bold=False,align='left'):
        fig.text(x,y,s,ha=align,va='center',fontsize=size,color=ink,
                 weight='bold' if bold else 'normal')
    def box(x,y,w,h,color):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,facecolor=color,edgecolor='none'))
    label(.055,.963,'EXPERIMENT 13     /     625 AT     /     TWO REJECTED MOVES',12,SUB,True)
    label(.055,.912,'Same donor cell, opposite results',23,FG,True)
    label(.055,.868,'The check rejected both edits. FEMM measured each one.',13.3,SUB)
    for x,color,title in [(.055,IRON,'Iron'),(.228,REMOVE,'Remove iron'),(.534,ADD,'Add iron'),(.795,'#956245','Coil')]:
        box(x,.811,.024,.017,color)
        label(x+.035,.819,title,12.5,FG,True)
    for idx,(i,heading,note) in enumerate([(11,'Filling a notch','The check missed a gain.'),
                                          (18,'Filling an enclosed hole','The check avoided a loss.')]):
        top=.759-idx*.342
        p=decisions[i]
        a,b=rows[i],rows[int(p['child'])]
        src,dst=mask(a),mask(b)
        d=float(b['force_N'])-float(a['force_N'])
        assert p['gated_move']=='0' and np.argwhere(src&~dst).tolist()==[[12,10]]
        label(.055,top,heading,17.5,FG,True)
        ax=fig.add_axes([.055,top-.293,.514,.268],facecolor=BG)
        ax.set(xlim=(5,26),ylim=(15,0),aspect='equal')
        ax.set_axis_off()
        for r in range(15):
            for c in range(5,26):
                color=IRON if src[r,c] else '#172d44'
                if r<9 and 11<=c<=13:
                    color='#956245'
                if src[r,c]!=dst[r,c]:
                    color=REMOVE if src[r,c] else ADD
                ax.add_patch(Rectangle((c,r),1,1,facecolor=color,edgecolor=BG,lw=.60))
                if src[r,c]!=dst[r,c]:
                    ax.text(c+.5,r+.5,'−' if src[r,c] else '+',color=BG,ha='center',va='center',
                            fontsize=12,weight='bold')
        label(.604,top-.050,f"Call {i} → {p['child']}",12.4,SUB,True)
        label(.604,top-.097,f"{d:+.3f} N".replace('-','−'),22,ADD if d>0 else REMOVE,True)
        label(.604,top-.142,f"From {float(a['force_N']):.3f} N",13,SUB)
        label(.604,top-.174,f"to {float(b['force_N']):.3f} N",13,SUB)
        label(.604,top-.219,note,12.1,FG,True)
        label(.604,top-.257,f"Original score {float(p['original_N']):+.2f} N",11.5,SUB)
    box(.055,.096,.89,.0015,'#31465d')
    label(.055,.067,'Each panel shows the design window. Both edits retain 180 iron cells.',11.6,SUB)
    label(.055,.036,'The starting layouts differ. These examples cannot isolate the effect of shape.',11.3,SUB)
    fig.savefig(out,facecolor=BG)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('work','out'):
        p.add_argument('--'+name,type=Path,required=True)
    draw(**vars(p.parse_args()))
