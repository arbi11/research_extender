"""Draw the navigation comparison and the retrospective near-record test."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

path=Path(__file__).resolve().parent
bg,ink,muted,track,blue,mint,gold='#0d1928','#f4f8fd','#aec5d9','#203347','#9cc9ef','#5ce5c1','#f8bc74'
names={'oracle':'Best available move¹','random_transport':'Random encoder + transport',
       'mask_ridge':'Linear cell model','jepa_chord':'JEPA + straight differences',
       'jepa_transport':'JEPA + transport','jepa_log':'JEPA + tangent vectors',
       'mask_kernel':'Nonlinear cell model'}
colors=dict(oracle=muted,mask_ridge=mint,random_transport=gold,jepa_transport=blue)


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def draw(dest):
    nav={(r['method'],r['task']):float(r['mean_gain_N']) for r in read(path/'results/navigation.csv')}
    challenge={r['method']:r for r in read(path/'elite.csv')}
    fig=plt.figure(figsize=(10,10.8),dpi=150,facecolor=bg)
    def text(x,y,t,sz=12,c=ink,b=False,a='left'):
        fig.text(x,y,t,fontsize=sz,color=c,va='center',ha=a,fontweight='bold' if b else 'normal')
    def rect(x,y,w,h,color):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,facecolor=color,edgecolor='none',zorder=0))
    text(.05,.956,'C-CORE    /    625 AT    /    OFFLINE NAVIGATION TEST',12,muted,True)
    text(.05,.897,'Which move adds the most force?',24,ink,True)
    text(.05,.849,'90 starting layouts, each with at least two one-cell alternatives.',14,muted)
    text(.05,.81,'A model can keep the starting design. Each bar shows its mean gain.',13,muted)
    for i,k in enumerate(names):
        y=.746-i*.054
        v=nav[k,'full_1']
        c=colors.get(k,'#7798b4')
        text(.05,y,names[k],12.3,ink,k in ['mask_ridge','jepa_transport'])
        rect(.42,y-.011,.39,.022,track)
        rect(.42,y-.011,.39*v/nav['oracle','full_1'],.022,c)
        text(.95,y,f'+{v:.3f} N',12.8,colors.get(k,ink),True,'right')
    text(.05,.365,'¹ The best choice at each start was identified using measured forces.',11.5,muted)
    rect(.042,.108,.916,.216,'#17293c')
    text(.068,.29,'Would the model keep the record design?',16.5,ink,True)
    text(.068,.251,'In a separate replay, none of 188 challengers beat 73.79337 N.',12.5,muted)
    for x,k,name in [(.068,'mask_ridge','Linear cell model'),(.50,'jepa_transport','JEPA + transport')]:
        text(x,.201,name,12.7,colors[k],True)
        text(x,.151,str(challenge[k]['positive'])+' predicted improvements',13,ink,True)
    text(.05,.064,'The 90 starts share 13 connected groups. The random encoder’s lead over',11.5,muted)
    text(.05,.037,'the linear model reverses when some groups are left out, one at a time.',11.5,muted)
    fig.savefig(dest,facecolor=bg)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    draw(p.parse_args().out)
