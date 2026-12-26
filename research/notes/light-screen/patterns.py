"""A3 assembly reference at 1:1 when printed unscaled. Dimensions in mm."""
from fan import *
from xml.etree.ElementTree import Element,SubElement,ElementTree
import xml.etree.ElementTree as et
svg=Element('svg',{'xmlns':'http://www.w3.org/2000/svg','width':'420mm','height':'297mm','viewBox':'0 0 420 297','font-family':'DejaVu Sans, sans-serif'})
SubElement(svg,'rect',dict(x='0',y='0',width='420',height='297',fill='white'))
def m(v):return f'{v:.4f}'
def line(x1,y1,x2,y2,color='#202e38',w=.15,**extra):
    SubElement(svg,'line',dict(x1=m(x1),y1=m(y1),x2=m(x2),y2=m(y2),stroke=color,**{'stroke-width':str(w)},**extra))
def txt(x,y,s,h=3,color='#202e38',weight='normal',anchor='start'):
    v=SubElement(svg,'text',dict(x=m(x),y=m(y),fill=color,**{'font-size':str(h),'font-weight':weight,'text-anchor':anchor}))
    v.text=s
txt(14,14,'AIR-A    Угловые ламели  /  Монтажные проекции',5.5,weight='bold')
txt(14,21,'А3 в масштабе 1∶1 при печати без подгонки. Проверьте масштаб по отрезку внизу. Все размеры в мм.',3.2)
txt(14,27,'Медные линии идут в сторону начала окна, синие к вершине U. Чёрные точки отмечают оси стоек. Просвет по высоте 74.',3.2)
posts=list(csv.DictReader((BASEDIR/'fan_posts.csv').open()))
for p,ofs,name in zip(build_plans(),[52,134],['HU','EU']):
    left=(420-(p['hi']-p['lo']))/2
    right=420-left
    origin=left-p['lo']
    label=f"{name}    {p['nn']} каналов     /     от {p['st']} до {p['st']+p['w']} по внешней кромке   /   шаг {p['pitch']:.3f}"
    txt(14,ofs-10,label,4,weight='bold')
    txt(left,ofs-3,'Наружная кромка',3)
    txt(right,ofs-3,'к вершине U  →',3,anchor='end')
    line(left,ofs,right,ofs,'#82969e')
    line(left,ofs+20,right,ofs+20,'#82969e')
    for i,((u,_),(v,d),block) in enumerate(p['ext']):
        color=['#a84b20','#086982'][block]
        line(u+origin,ofs,v+origin,ofs+d,color,.22)
        line(u+origin,ofs,u+origin,ofs-1)
        line(v+origin,ofs+d,v+origin,ofs+d+1)
        txt(v+origin,ofs+d+4.5,str(i+1),2.75,color,anchor='middle')
    line(left-4,ofs,left-4,ofs+20)
    txt(left-6,ofs+11,'20',2.5,anchor='end')
    for r0 in [v for v in posts if v['face']==name]:
        x=origin+float(r0['u_mm'])
        SubElement(svg,'circle',dict(cx=m(x),cy=m(ofs+10),r='0.35',fill='#0b1118'))
    txt(left,ofs+31,f"Внутренняя кромка от {p['lo']:.2f} до {p['hi']:.2f} вдоль стороны. Номера лент по fan_slats.csv.",3)
    txt(left,ofs+37,'Оси стоек на глубине 10.   '+ '   ·   '.join(v['u_mm'] for v in posts if v['face']==name),3)
    txt(left,ofs+43,'Верх и низ одинаковы в плане. Для зеркальных секторов переносить оси от H или E к своей вершине U.',3)
txt(14,196,'Сечение по высоте одной прямой ламели',4,weight='bold')
u=16;v=202
for dx,dy in [(0,0),(32,0),(0,84.8),(32,84.8)]:
    line(u+dx,v+dy,u+32-dx,v+dy)
for z0 in [5.4,5.4+74/3,5.4+148/3,79.4]:
    line(u,v+z0,u+32,v+z0,'#086982')
for div in [0,32]:line(u+div,v+5.4,u+div,v+79.4)
for z0,nm in [(3,'Трубка Ø4,8 и пластина 0,20'),(20,'Рабочий пролёт 24,67'),(32,'Поперечная диафрагма'),(58,'Поперечная диафрагма'),(82,'Пластина 0,20 и трубка Ø4,8')]:
    txt(53,v+z0+1,nm,3)
txt(170,209,'Припуск на заклейку по 2 мм сверху и снизу каждой ленты.',3.2)
txt(170,217,'Ширину развёртки берите из столбца width_mm. Сечение слева условной ширины.',3.2)
txt(170,225,'Перемычку в месте схождения двух групп закройте непрерывным чёрным швом.',3.2)
txt(170,233,'Схема для неподвижной проверки геометрии. Защиту лопастей считать отдельно.',3.2)
txt(170,254,'Контроль масштаба     100 мм',3.4,weight='bold')
line(170,261,270,261)
for i in range(11):line(170+i*10,261,170+i*10,261-(4 if i in (0,5,10) else 2))
txt(170,274,'Детали корпуса, герметизация, клей и привод в масштабе здесь не показаны.',3)
et.indent(svg)
ElementTree(svg).write(BASEDIR/'pattern_A3.svg',encoding='utf-8',xml_declaration=True)
