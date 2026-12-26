"""Produce Russian 1:1 fabrication and inspection sheets for AIR-A sector B1."""
from argparse import ArgumentParser
import csv
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from .paper import Sheet,dec,INK,SOOT,MUTED,DIM,LINE,GHOST,WHITE,PAPER,SEA,ICE,AMBER,GOLD,SAND
from . import layout as b

FAN="https://cdn.noctua.at/media/72046e88/Noctua%20NF-A12x25%20PWM%20Specification.pdf?download=true"
HARDWARE="https://eshop.boellhoff.de/out/media/pdf/DIN_934_Stahl_8_gv___en.pdf"
RINGS="https://www.nutbolt.org/Datasheets/Washer_ISO7089_M.pdf"
BOLTS="https://www.fasteners.eu/standards/iso/4762/"
PLA="https://prusament.com/wp-content/uploads/2022/10/PLA_Prusament_TDS_2021_10_EN.pdf#page=2"
PAD="https://cdn.noctua.at/media/noctua_nf_a12x25_pwm_manual_en_web.pdf?download=true#page=2"
GUARD="https://www.osha.gov/laws-regs/regulations/standardnumber/1910/1910.212"
CONTROL="https://www.noctua.at/en/support/faqs/microcontroller-guide-pwm-setup-and-rpm-monitoring"


def tables(file):
    with file.open(encoding="utf-8") as f:
        return {row["code"]:row for row in csv.DictReader(f)}


class Workshop(Sheet):
    def __init__(self,out,base):
        super().__init__(out,11,"AIR-A. Скрытый воздушный канал. Сборка и контроль B1")
        self.base=base
        self.model=base/"mechanical"
        self.fit=json.loads((self.model/"fit.json").read_text())
        self.assembly=json.loads((self.model/"assembly.json").read_text())
        self.dims=tables(self.model/"prints.csv")
        self.cuts=tables(self.model/"slicing.csv")
        self.details=json.loads((self.model/"slicing.json").read_text())
        self.sector=b.Sector(**self.assembly["size"])
        self.sector.validate()

    def photo(self,name,x,y,w):
        return self.image(x,y,w,self.base/"views"/(name+".png"))

    def block(self,x,y,w,tag,txt,bottom=None,size=10.4):
        self.kicker(x,y,tag)
        self.text(x,y+6,w,txt,size,5.05,bottom=bottom)

    def title_sheet(self):
        self.head("Прототип одного сектора   /   Обзор","Скрытый воздушный канал","РЕДАКЦИЯ B1.3")
        self.photo("assembled",14,37,177)
        self.kicker(198,42,"Задача стенда")
        self.text(198,49,85,"Спрятать лопасти за изогнутыми перегородками и измерить, как изменятся тяга и звук.",13.,6.35,"M",INK,80)
        self.block(198,87,85,"Что на рисунке","Два переходника сходятся у серой рамки вентилятора. Чёрные кассеты перекрывают прямой обзор. Оранжевые детали имитируют кромки шва между лепестками.",125)
        self.label(198,135,"Габариты сборки со швом",9.25,"M",MUTED)
        a=self.assembly["mm_assembly"]
        self.label(198,145," × ".join(dec(x,1) for x in a),14.7,"B",INK,limit=85)
        self.line(14,157,283,157,LINE,.24)
        self.block(14,165,83,"Начать с образца","Напечатайте T1 и T2, проверьте посадку гайки и видимость карточки за щелями. Расходные материалы указаны на листе 04.",190,9.45)
        self.block(105,165,81,"Что уже проверено","Посадка в цифровую оболочку, зазоры, геометрия крепежа и траектории печати. Пробную сборку предстоит выполнить.",190,9.45)
        self.block(198,165,85,"Граница применимости","Стенд остаётся на опоре. Для полёта потребуются облегчённые приводы. Тягу и звук в комнате пока не измеряли.",190,9.45)

    def layout(self):
        self.head("Компоновка   /   Геометрия","Один сектор в плане","МАСШТАБ 1:2")
        # +V to page right, +U towards the bottom of the sheet.
        extent=[]
        for name in b.OFFSETS:
            e=self.sector.port(name)
            extent.extend(e.place(np.array([-106,106]),-12,0))
        v0=(min(z[1] for z in extent)+max(z[1] for z in extent))/2
        u0=(min(z[0] for z in extent)+max(z[0] for z in extent))/2
        def xy(point):
            return 119+(point[1]-v0)*.5,110+(point[0]-u0)*.5
        def path(points,color,th=.3):
            self.path([xy(q) for q in points],color,INK,th)
        def panel(uv,color):
            path([np.array([a,c,0]) for a,c in uv],color)
        def rectangle(t0,t1,half,color):
            panel([(-half,t0),(half,t0),(half,t1),(-half,t1)],color)
        for side in b.OFFSETS:
            e=self.sector.port(side)
            s=e.sign;d=self.sector.transition
            neck=np.asarray([[a,b.FAN_V+b.START*s,0] for a in [-b.OUTER_RADIUS,b.OUTER_RADIUS]])
            far=e.place([106,-106],d,0.)
            path([*neck,*far],ICE if e.sign>0 else GHOST)
            def span(a,c,w,color):
                path(e.place(np.array([-w,w,w,-w]),np.array([a,a,c,c]),0),color,.21)
            span(self.sector.seal,d,106,LINE)
            span(self.sector.length,self.sector.seal,106,INK)
            span(0,self.sector.length,106,SOOT)
            span(-b.SETBACK,0,106,AMBER)
            rectangle(b.FAN_V+b.BASE*s,b.FAN_V+b.START*s,b.MOUNT_SPAN/2,GHOST)
            x,y=xy(e.place(0,20.,0))
            self.label(x,y+1.2,"Q",11.4,"B",WHITE,"c")
            x,y=xy((e.place(-18,d,0)+neck.mean(axis=0))*.5)
            self.label(x,y+1.2,"A" if s==1 else "B",13.5,"B",INK,"c")
        rectangle(b.FAN_V-13.5,b.FAN_V+13.5,60,SEA)
        self.label(*xy([0,b.FAN_V]),"F0",8.6,"K",WHITE,"c")
        self.line(17.65,37,220.35,37,LINE,.18)
        self.label(17.65,43,"К БОКОВОЙ ГРАНИ",8.2,"K",MUTED)
        self.label(220.35,43,"К ЛИЦЕВОЙ ГРАНИ",8.2,"K",MUTED,"r")
        self.hdim(xy([0,min(z[1] for z in extent)])[0],xy([0,max(z[1] for z in extent)])[0],
                  158,166,dec(self.assembly["mm_assembly"][1]))
        self.arrow(95,112,81,112,SEA,.65,3)
        self.arrow(149,112,130,112,SEA,.65,3)
        self.label(17.5,177,"Разметка вида сверху",10.6,"B")
        self.text(17.5,183,199,"Голубой и серый контуры показывают наружные границы переходников в центральной плоскости. Стрелки указывают направление A к B. В обратном опыте вентилятор физически переставляют.",9.3,4.7,bottom=190)
        self.line(226,37,226,189,LINE,.21)
        x=232;w=51
        self.block(x,42,w,"F0","Условная рамка. Воздух проходит через центр. У реального узла внутри находятся ротор, ступица и стойки.",83,9.4)
        self.kicker(x,91,"Зазоры в корпусе")
        mini=self.fit["fit"]["minimum"]
        for i,(tag,code) in enumerate([("Шов 64,8","skin_0_mm"),("Шов 84,8","skin_10_mm"),("Камера","gas_mm")]):
            y=99+9*i
            self.label(x,y,tag,8.9,"R",SOOT)
            self.label(283,y,dec(mini[code]["distance"],2),9.2,"K",INK,"r")
            self.line(x,y+2.6,283,y+2.6,LINE,.18)
        self.text(x,129,w,"Контроль без наружных рамок, с проставками W. Зазоры даны до идеальной поверхности с нулевой толщиной.",9.1,4.6,bottom=157)
        self.text(x,165,w,"Рёбра, проводка, прогиб плёнки и деформация опоры уменьшат доступное пространство.",9.1,4.6,bottom=191)

    def section(self):
        self.head("Сечение   /   Сравнение","Почему лопасти скрыты")
        self.photo("section",14,37,193)
        self.block(214,42,69,"Плоскость разреза","Оранжевым выделены кромки материала. Ширина щелей по вертикали сохраняется. Вдоль каждой щели устроен подъём, затем спуск.",80,9.65)
        self.block(214,87,69,"Два образца","У контрольной кассеты S проход прямой. При замене на Q та же высота и площадь отверстий позволяют оценить влияние изгиба.",127,9.65)
        self.line(14,136,283,136,LINE,.25)
        x0=16;y0=183;scale=2.25
        p=self.sector.profile()
        grid=np.linspace(0,p.length,161)
        lower=[(x0+x*scale,y0-p.offset(x)*scale) for x in grid]
        upper=[(x,y-p.gap*scale) for x,y in lower]
        self.path(lower+[(x,y+scale*p.blade) for x,y in lower[::-1]],SOOT,None)
        self.path(upper+[(x,y-scale*p.blade) for x,y in upper[::-1]],SOOT,None)
        self.line(x0,y0-7*scale,x0+40*scale,y0-7*scale,GOLD,.38,[1.55,1.05])
        self.disk(x0+20*scale,y0-7*scale,1.1,AMBER,None)
        self.arrow(61,179,61,169,SEA,.3,1.8)
        self.label(61,183,"2,2 мм",8.6,"K",SEA,"c")
        self.kicker(16,144,"Ход предельного луча")
        self.block(115,144,82,"Геометрическое перекрытие","Прямая через оба торца в середине остаётся ниже верхнего края входа. Здесь нижняя стенка поднята на 9,2 мм при щели 7,0 мм. Запас равен 2,2 мм. При отклонениях каждой границы до 0,5 мм остаётся 1,2 мм.",190,9.6)
        self.block(207,144,76,"Условие проверки","Доказательство относится к целой непрозрачной кассете с закрытыми боками. Проверьте стыки, отражения от стенок и свечение тонких слоёв на пробнике. Контрольная S пропускает прямой свет.",190,9.6)


    def printing(self):
        self.head("Изготовление   /   Проверка в слайсере","Детали и расход пластика")
        labels=[
            ("T1","Три прохода",1),("T2","Карман гайки",1),
            ("A","Лицевой переходник",1),("B","Боковой переходник",1),
            ("Q","Изогнутая кассета",2),("S","Прямая кассета",2),
            ("M648","Рамка узкого шва",2),("M848","Рамка широкого шва",2),("W","Проставка без рамки",8)]
        self.rect(14,38,172,11,INK)
        for x,t,a in ((17,"КОД","l"),(36,"ДЕТАЛЬ","l"),(103,"ШТ.","r"),(141,"СТОЛ X × Y","r"),(162,"Z","r"),(183,"Г / ШТ.","r")):
            self.label(x,45,t,7.85,"K",WHITE,a)
        for i,(code,title,n) in enumerate(labels):
            y=56.3+i*10.8
            if i%2==0:self.rect(14,y-7.3,172,10.8,PAPER)
            row=self.dims[code]
            dims=[float(row[f"bed_{j}_mm"]) for j in "xyz"]
            self.label(17,y,code,9,"K",SEA)
            self.label(36,y,title,9.3,"M",SOOT,limit=56)
            for x,txt in ((103,str(n)),(141," × ".join(dec(d) for d in dims[:2])),
                          (162,dec(dims[2])),(183,dec(float(self.cuts[code]["mass_g"]),2))):
                self.label(x,y,txt,8.5,"C",INK,"r")
        self.line(14,146.2,186,146.2,LINE,.22)
        def mass(items):return sum(float(self.cuts[item]["mass_g"]) for item in items)
        self.label(14,155,"T1 и T2 вместе",9.6,"M",MUTED)
        self.label(75,155,dec(mass(["T1","T2"]),2)+" г",9.7,"K",INK,"r")
        self.label(14,164,"A + B + 2Q + 2M848",9.6,"M",MUTED)
        self.label(75,164,dec(mass(["A","B","Q","Q","M848","M848"]),1)+" г",9.7,"K",INK,"r")
        self.text(83,155,103,"Только пластик без опоры, крепежа, вентилятора, пробных проходов и возможного брака. Каждая строка рассчитана на одну деталь.",9.,4.7,bottom=170)
        self.text(14,179,172,"Ориентацию берите из STL. Количество указано для каждой конфигурации отдельно. Пары S и Q взаимозаменяемы, как и M648 с M848. Вариант W применяется только без рамки.",9.5,4.7,bottom=190)
        self.block(195,43,88,"Условия расчёта","PrusaSlicer 2.9.8, сопло 0,4 мм, слой 0,2 мм, нить 1,75 мм. Три периметра, четыре сплошных слоя сверху и снизу, сетка 15%, без каймы и поддержек. Плотность PLA принята 1,24 г/см³.",86,9.7)
        self.link(195,82,"Паспорт Prusament PLA",PLA)
        self.block(195,97,88,"Как положить кассету","Плоский вход лежит на столе. Дуга растёт вверх по слоям. Для Q и S нужно поле печати не меньше 212 × 80 мм плюс запас под границы и кайму. Кромки щелей открыты.",137,9.7)
        test=self.details["variants"]["Q"]["audit"]
        self.block(195,147,88,"Контроль траекторий",
                   f"Для Q проверено {test['contours_ok']} из {test['stations']} сечений в пяти точках каждого слоя. Слайсер построил восемь проходов. Провисание, коробление и качество слипания требуют реального образца.",190,9.7)

    def sample(self):
        self.head("Изготовление   /   Проверка без питания","Первый образец T1 + T2","МАСШТАБ 1:1")
        self.block(14,42,123,"Перед печатью","Сверьте с чертежом размеры обеих деталей. В готовом образце проверьте посадку крепежа, форму проходов и прямую видимость.",65,10.)
        prof=replace(self.sector.profile(),width=44.8,height=39.,count=3)
        x,y=27.,78.
        self.rect(x,y,44.8,39,GHOST,INK,.23)
        for i in range(3):
            lo,hi=prof.opening(0,i)
            self.rect(x+14.4,y+19.5-hi,16.,hi-lo,WHITE,INK,.2)
        for a in (6.,38.8):
            self.disk(x+a,y+19.5,1.9,WHITE,INK,.18)
            self.cross(x+a,y+19.5,3.8)
        self.hdim(x,x+44.8,y,70,"44,8")
        self.vdim(y,y+39,x,19.5,"39")
        self.hdim(x+6,x+38.8,y+39,125,"32,8")
        self.label(x+22.4,133,"T1   /   ВХОД",8.65,"K",SEA,"c")
        x=91.
        self.rect(x,y,40,39,GHOST,INK,.23)
        for i in range(3):
            coords=[]
            for t in np.linspace(0,40.,81):
                lo,hi=prof.opening(t,i)
                coords.append((x+t,y+19.5-lo))
            self.path(coords+[(a,c-7) for a,c in coords[::-1]],WHITE,INK,.2)
        self.hdim(x,x+40,y,70,"40")
        self.label(x+20.,133,"T1   /   РАЗРЕЗ",8.65,"K",SEA,"c")
        self.rect(30,148,14.4,20,GHOST,INK,.22)
        self.disk(38.4,158,1.9,WHITE,INK,.17)
        self.cross(38.4,158)
        self.hdim(30,44.4,148,142,"14,4")
        self.vdim(148,168,30,22,"20")
        self.rect(34.75,155.05,9.65,5.9,None,DIM,.12)
        self.label(53.5,151,"T2   /   ВИД СО СТОРОНЫ ВИНТА",8.6,"K",SEA)
        self.text(53.5,158,84,"Толщина 8 мм. Карман 5,9 × 3 мм. Гайка входит через короткий паз на правом торце рисунка.",9.,4.5,bottom=170)
        self.rule(25,184)
        self.line(146,38,146,189,LINE,.2)
        self.block(154,43,129,"01   Посадка винта","Соберите пакет в правом отверстии T1. Вставьте в T2 гайку М3 под ключ 5,5 мм. Между деталями положите прокладку 0,5 мм. Установите М3×50 через шайбу и проставку W, если она напечатана. У T2 отверстие сквозное.",76,10.)
        self.block(154,83,129,"02   Просветы","Сравните рисунок с торцом. В каждом проходе высота 7 мм, шаг 8,2 мм. Для сравнения с разрезом можно остановить отдельную пробную печать в ориентации на боку до появления закрывающей стенки. На основной детали оставьте штатную ориентацию.",117,10.)
        self.block(154,126,129,"03   Картинка за кассетой","Поставьте за образцом карточку с контрастными полосами. Закройте зазоры вокруг торцов. Осмотрите с разных углов. Если видны полосы, определите, проходят ли они через канал, щель или просвечивающий материал.",159,10.)
        self.kicker(154,170,"Печатать в фактическом размере",GOLD)
        self.text(154,177,128,"Выключите подгонку к полям. Контрольная линия слева должна иметь длину 100 мм. При несовпадении проверьте настройки печати.",9.7,4.7,bottom=190)

    def fasteners(self):
        self.head("Крепёж   /   Сборочные размеры","Три варианта стяжки")
        configs=[
            ("01","Центральный блок","4 винта М3×45",
             [(.5,"",LINE),(4.5,"B",GHOST),(1,"",SEA),(25,"F0",SOOT),(1,"",SEA),(4.5,"A",GHOST),(.5,"",LINE),(4,"",AMBER)],
             45,"Две шайбы 0,5 мм, по одной с каждой стороны. G0 сжата до 1 мм с каждой стороны F0. Самоконтрящаяся гайка М3 высотой до 4 мм."),
            ("02","Кассеты с рамками","8 винтов М3×60",
             [(.5,"",LINE),(12,"M",AMBER),(40,"Q или S",SOOT),(.5,"",SEA),(8,"",GHOST)],
             60,"Под головкой одна шайба. Далее идут M648 или M848, кассета, G1 толщиной 0,5 мм и фланец переходника с закладной гайкой."),
            ("03","Кассеты без рамок","8 винтов М3×50",
             [(.5,"",LINE),(1.6,"",AMBER),(40,"Q или S",SOOT),(.5,"",SEA),(8,"",GHOST)],
             50,"Между шайбой и кассетой добавьте W толщиной 1,6 мм. Конец винта должен свободно заходить за гайку и не упираться в дно отверстия.")]
        for index,(num,title,how,parts,blen,txt) in enumerate(configs):
            y=43+42*index
            self.label(14,y,num,10,"K",SEA)
            self.label(25,y,title,12.1,"B",INK)
            self.label(151,y,how,9.3,"K",GOLD,"r")
            x=24.;s=2.04
            self.rect(x-3*s,y+7,3*s,5.5*s,INK)
            t=x
            for length,name,ink in parts:
                self.rect(t,y+3,length*s,18,ink,WHITE,.14)
                if name:self.label(t+.5*length*s,y+9.1,name,8.85,"K",WHITE if ink==SOOT else INK,"c")
                t+=length*s
            if index:
                self.rect(t-5*s,y+6.6,2.4*s,5.5*s,AMBER,INK,.17)
            self.rect(x,y+11.1,blen*s,3.,MUTED,WHITE,.12)
            self.hdim(x,x+blen*s,y+21.4,y+29,str(blen))
            self.text(161,y+2,122,txt,10.,5.,bottom=y+25)
            if index!=2:self.line(14,y+35,283,y+35,LINE,.19)
        self.line(14,162,283,162,LINE,.25)
        self.text(14,170,269,"Чертёж показывает порядок деталей вдоль винта. Длина винта отсчитывается от опорной поверхности головки. Шайбы М3 имеют размеры 3,2 × 7 × 0,5 мм. Толщина закладной гайки до 2,4 мм, размер под ключ 5,5 мм. Перед затяжкой проверьте ход винта на конкретных деталях.",9.6,4.85,bottom=182)
        self.link(14,189,"Гайки DIN 934",HARDWARE)
        self.link(62,189,"Шайбы ISO 7089",RINGS)
        self.link(115,189,"Винты ISO 4762",BOLTS)
        self.label(283,189,"Схемы без масштаба",8.6,"M",MUTED,"r")


    def join(self):
        self.head("Сборка   /   Порядок работ","Как собрать один сектор","БЕЗ ПИТАНИЯ")
        self.photo("exploded",14,36.5,174)
        self.block(195,41,88,"01   Центральная рамка","F0 обозначает габарит NF-A12x25 PWM первого поколения на 12 В. Снимите угловые накладки. Поставьте G0 с обеих сторон. Выведите провод в сторону, где его не зажмёт.",79,9.7)
        self.block(195,88,88,"02   Переходники","Установите A на стороне входа воздуха и B на выходе. Планки с отверстиями под опору направьте вниз. Равномерно стяните четыре центральных винта, следите за перекосом.",125,9.7)
        self.link(14,130,"Руководство по штатным накладкам",PAD,8.35)
        self.link(100,130,"Чертёж Noctua NF-A12x25 PWM",FAN+"#page=2",8.35)
        self.line(14,136,283,136,LINE,.22)
        self.block(14,145,82,"03   Закладные гайки","Вставьте по четыре гайки в боковые карманы A и B. Положите на каждый фланец G1. Кассету ставьте так, чтобы у наружных щелей широкий бортик был сверху. Обе дуги должны подниматься вверх.",190,9.35)
        self.block(105,145,83,"04   Сменные рамки","Поставьте две одинаковые рамки плоской стороной наружу. Полость с наклонными стенками обращена к кассете. Проверьте удержание гаек и закройте боковые окна карманов. Устраните все щели в обход кассет.",190,9.35)
        self.block(197,145,86,"05   Пассивный контроль","Убедитесь, что в тракте нет остатков пластика, крепежа и свободных нитей. Проверьте зазор по всему контуру, фиксацию кабеля и отсутствие контакта с крыльчаткой. Ротор не должен задевать детали.",190,9.35)

    def cut_g0(self):
        self.head("Раскрой   /   Две детали","G0   Уплотнение вентилятора","МАСШТАБ 1:1")
        x=24;y=51
        self.rect(x,y,126,126,None,INK,.18)
        self.disk(x+63,y+63,b.FAN_RADIUS,None,INK,.18)
        for h,z in b.CORNERS:
            self.disk(x+63+h,y+63-z,2.2,None,INK,.18)
            self.cross(x+63+h,y+63-z,4.2)
        self.cross(x+63,y+63,5)
        self.hdim(x,x+126,y,42,"126")
        self.hdim(x+10.5,x+115.5,y+126,186,"105")
        self.vdim(y,y+126,x+126,158,"126")
        self.vdim(y+10.5,y+115.5,x,17,"105")
        self.label(x+63,99,"Ø119",11.,"K",INK,"c")
        self.label(x+63,130,"ОТХОД",8.5,"K",MUTED,"c")
        self.kicker(175,44,"Размеры после сжатия")
        self.text(175,51,108,"Наружный квадрат 126 × 126 мм. Четыре отверстия Ø4,4 на квадрате 105 × 105 мм. Круглый вырез Ø119 мм. Расчётная толщина каждой детали в собранном виде 1,0 мм.",10.15,5.25,bottom=83)
        self.block(175,91,108,"Материал и кромки","Подберите мягкий лист с закрытыми порами. Он должен уплотнять рамку без заметной деформации корпуса вентилятора. Свес 3 мм с каждой стороны оставляет материал для захвата. Вырез не должен заходить в зону вращения.",135,9.7)
        self.block(175,142,108,"Настройки печати","Лист A4, альбомная ориентация, фактический размер. Сверьте контрольную линию и расстояние между отверстиями. Режьте по середине сплошных контуров.",170,9.5)
        self.rule(175,182)

    def cut_g1(self):
        self.head("Раскрой   /   Две детали","G1   Уплотнение кассеты","МАСШТАБ 1:1")
        x=(297.-b.FRAME_W)/2;y=59.
        self.rect(x,y,212.,80.,None,INK,.18)
        self.rect(x+14.4,y+2.4,183.2,75.2,None,INK,.18)
        for a,z in b.AXES:
            self.disk(x+106+a,y+40-z,1.9,None,INK,.18)
            self.cross(x+106+a,y+40-z,3.8)
        self.hdim(x,x+212,y,44,"212")
        self.hdim(x+6,x+206,y+80,151,"200")
        self.vdim(y+20,y+60,x,33,"40")
        self.vdim(y,y+80,x+212,266,"80")
        self.label(148.5,93,"183,2 × 75,2",14.,"K",INK,"c")
        self.label(148.5,104,"ВЫРЕЗАТЬ ВНУТРЕННЕЕ ОКНО",9.4,"K",MUTED,"c")
        self.block(14,164,132,"Номинальная геометрия","Четыре отверстия Ø3,8 мм с шагом 200 × 40 мм. Толщина под нагрузкой 0,5 мм. На верхней и нижней перемычках остаётся по 2,4 мм. Следите, чтобы они не перекрывали крайние щели.",190,9.4)
        self.kicker(173,164,"Проверить масштаб в двух осях")
        self.label(173,171,"Отключите подгонку. Сверьте ширину и высоту.",9.2,"R",SOOT)
        self.rule(173,182)

    def flange(self):
        self.head("Контроль посадки   /   Вид вдоль оси","Фланец и точки опоры","МАСШТАБ 1:1")
        x=25;y=41.;u=x+66;v=y+66
        self.rect(x,y,132.,148.,None,INK,.18)
        self.disk(u,v,b.FAN_RADIUS,None,INK,.18)
        self.cross(u,v,5)
        for a,z in b.CORNERS+b.BRACKET:
            r=1.9 if (a,z) in b.CORNERS else 2.4
            self.disk(u+a,v-z,r,None,INK,.18)
            self.cross(u+a,v-z,4)
        self.hdim(u-52.5,u+52.5,y,36.3,"105")
        self.vdim(y,y+148,x,18,"148")
        self.vdim(v-52.5,v+52.5,x+132,164,"105")
        self.label(u,v-14,"Ø119",11.,"K",INK,"c")
        self.hdim(u-36,u+36,v+74,171,"72")
        self.block(176,44,107,"Проверка по готовому вентилятору","Совместите рамку с четырьмя отверстиями Ø3,8 мм. Центры расположены на расстоянии 52,5 мм от обеих осей. Контур основания 132 × 148 мм. Толщина фланца 4,5 мм.",80,9.8)
        self.block(176,88,107,"Нижняя пара","Два отверстия Ø4,8 мм под крепление опоры расположены на 74 мм ниже оси канала и в 36 мм слева и справа. Между внутренними плоскостями двух фланцев номинально 27 мм.",121,9.8)
        self.block(176,130,107,"До испытаний","Предусмотрите жёсткую фиксацию на опоре и отдельное ограждение ротора. Эта разметка задаёт положение отверстий. Прочность крепления нужно проверить на готовой сборке.",162,9.7)
        self.rule(176,182)

    def checks(self):
        self.head("Испытания   /   Карта одного сравнения","Контроль перед замером")
        self.block(14,43,127,"Первое включение","Используйте закреплённый стенд и отдельное механическое ограждение. Смену деталей выполняйте при снятом питании и полностью остановленном роторе. Перед пуском проверьте полярность и доступность выключателя питания.",78,9.8)
        self.block(154,43,129,"Равная полезная сила","Сравнивайте S и Q при одинаковой измеренной составляющей тяги и неизменной геометрии микрофона. Одинаковая команда PWM может давать разную тягу. Фон записывайте до и после опыта.",78,9.8)
        self.link(14,80,"Ограждение вращающихся деталей",GUARD)
        self.link(154,80,"Управление и тахометр Noctua",CONTROL)
        self.line(14,87,283,87,LINE,.22)
        for x,w,txt in ((14,79,"Дата и место"),(99,88,"Приборы и калибровка"),(193,90,"Ось силы и расстояние до микрофона")):
            self.label(x,95,txt,8.7,"M",MUTED)
            self.line(x,105,x+w,105,DIM,.18)
        self.rect(14,113,269,10,INK)
        left=[14,51,76,108,140,175,207,242,283]
        titles=["ПРОХОД","ШОВ","ОБ/МИН","СИЛА, мН","ФОН ДО","ВКЛ.","ФОН ПОСЛЕ","ТОН / ШОРОХ"]
        for a,c,txt in zip(left,left[1:],titles):
            self.label((a+c)/2,119.7,txt,8.1,"K",WHITE,"c",c-a-1)
        for i,k in enumerate(("S1","Q1","Q2","S2")):
            y=123+i*11
            if i%2==0:self.rect(14,y,269,11,PAPER)
            self.label(18,y+7.4,k,9.3,"K",SEA)
            self.line(14,y+11,283,y+11,LINE,.17)
        for x in left:self.line(x,123,x,167,LINE,.16)
        self.text(14,176,269,"Для акустических колонок используйте одинаковую длительность LAeq и единицы дБА только с откалиброванной измерительной цепью. Любые относительные показания пометьте отдельно. При заметных изменениях фона или вибрации опоры повторите серию. Один лист служит для первичного сравнения.",9.45,4.85,bottom=189)

    def run(self):
        for method in (self.title_sheet,self.layout,self.section,self.printing,self.sample,self.fasteners,
                       self.join,self.cut_g0,self.cut_g1,self.flange,self.checks):
            method()
        self.save()


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--out",type=Path,default=Path("output/pdf/AIR-A-B1-workshop.pdf"))
    cli.add_argument("--base",type=Path,default=Path("output/bench"))
    opt=cli.parse_args()
    Workshop(opt.out,opt.base).run()

