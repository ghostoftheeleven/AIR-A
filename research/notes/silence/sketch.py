"""Numerical cross section and spectral sensitivity, not a manufacturing file."""
import os
from pathlib import Path
os.environ["MPLCONFIGDIR"]=str(Path(__file__).resolve().parent/'mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon,Circle
from matplotlib.ticker import MultipleLocator
from geo import *
import json
from resonator import calculate,BASE
x=json.load(open('geometry.json'))['quarter_wave_Hz']['300']
P=np.array(x['port_mm'])
ax=np.column_stack([end.span,[0.,0.,1.]])
L=x['length_tested_mm']
ink='#182c42';muted='#53667e';plain='#ccd8e3';teal='#006e70';orange='#bf4b1e'
fig=plt.figure(figsize=(14,7.4),layout=None,facecolor='white')
gs=fig.add_gridspec(2,2,left=.045,right=.97,bottom=.12,top=.80,width_ratios=[.92,1.16],wspace=.22,hspace=.53)
a=fig.add_subplot(gs[:,0])
def cut(obj,color,width):
    spans=tr.intersections.mesh_plane(obj,end.normal,P)
    a.add_collection(LineCollection((spans-P)@ax+np.array([0,P[2]]),colors=[color],linewidths=[width]))
for t in (10,0):
    tri=g.reference_shell(t)
    obj=tr.Trimesh(tri.reshape(-1,3),np.arange(len(tri)*3).reshape(-1,3),process=False)
    cut(obj,ink if t==0 else plain,1.8 if t==0 else 1.3)
cut(meshB(),muted,1.4)
gas=np.array([-g.ARM,0.,0.])
a.add_patch(Circle((gas-P)@ax+[0,P[2]],np.sqrt((.58*g.R)**2-((gas-P)@end.normal)**2),facecolor='#dfedf9',edgecolor='#699ec3'))
d=np.array([-.58,np.sqrt(1-.58**2)])
v=np.array([d[1],-d[0]])
pt=lambda delta,z: np.array([0,P[2]])+z*d+delta*v
a.add_patch(Polygon([pt(-13,0),pt(-13,L),pt(13,L),pt(13,0)],facecolor='#d3edeb',edgecolor=teal,alpha=.86,lw=1.6))
for z in np.linspace(0,L,6)[1:-1]:a.plot(*np.array([pt(-13,z),pt(13,z)]).T,color=teal,lw=1.3)
a.plot(*np.array([pt(-13,L),pt(13,L)]).T,color=teal,lw=3.)
a.plot(0,P[2],'o',ms=5,color=orange)
a.text(-170,368,'Разрез через ось отвода',weight='bold',color=ink,fontsize=13)
a.text(-76,301,'Обшивка',color=ink,fontsize=10,ha='left')
a.text(*pt(30,L*.54),'Ø26 × 268 мм',fontsize=11,color=teal,ha='center',va='center',rotation=-54.5,weight='bold')
a.text(-202,16,'Гелий',color='#376a94',ha='center',fontsize=10)
a.text(78,0,'Переходник B',fontsize=10,ha='center',color=muted)
a.annotate('Устье',xy=(0,P[2]+5),xytext=(53,104),ha='left',color=orange,arrowprops=dict(arrowstyle='->',color=orange))
a.plot([77,127],[-78,-78],lw=2,color=ink)
a.text(102,-72,'50 мм',ha='center',fontsize=9,color=ink)
a.set(xlim=(-242,168),ylim=(-93,390),aspect='equal')
a.axis('off')
fig.text(.047,.922,'Боковой отвод в верхнем лепестке',weight='bold',fontsize=22,color=ink)
fig.text(.047,.866,'AIR-A   /   Одна камера на переходнике B    •    Настройка на 300 Гц    •    Расчёт без потока',fontsize=12,color=muted)
for j in (0,1):
    b0=fig.add_subplot(gs[j,1])
    f=np.linspace(100,1000,4000) if not j else np.linspace(270,330,1001)
    for extra,color,label in [(2.,teal,'2 Па·с/м'),(10.,orange,'10 Па·с/м')]:
        y=calculate(f,L,**(BASE|dict(extra=extra)))[0]
        b0.plot(f,y,color=color,lw=2.2,label=label)
    if j:
        b0.axvspan(294.34,305.68,color=teal,alpha=.08)
        b0.axhline(3,color=muted,lw=1,ls='--')
        b0.text(302.5,6.8,'7,25 дБ',color=teal,weight='bold')
        b0.text(300,1.25,'11,3 Гц',ha='center',color=teal,weight='bold')
    else:
        b0.legend(frameon=False,loc='upper center',ncol=2,title='Добавочное сопротивление',title_fontsize=9)
    b0.set_title('Передача через согласованную трубу' if not j else 'Чувствительность к частоте',loc='left',fontsize=13,pad=12,color=ink,weight='bold')
    b0.set(xlabel='Частота, Гц',ylabel='Потери TL, дБ',xlim=(f.min(),f.max()),ylim=(0,8))
    b0.yaxis.set_major_locator(MultipleLocator(2))
    b0.spines[['top','right']].set_visible(False)
    b0.spines[['bottom','left']].set_color(plain)
    b0.grid(axis='y',color=plain,linewidth=.6)
    b0.tick_params(colors=muted)
fig.text(.047,.031,'На разрезе показан исходный контур переходника. Узел стыка предстоит спроектировать. Потери TL не определяют дБА в комнате.',color=muted,fontsize=9)
fig.savefig('sketch.png',dpi=120)
