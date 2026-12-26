"""Vector engineering sheets in true mm with embedded Cyrillic fonts."""
from math import hypot
from pathlib import Path
import os
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader

W,H=297.,210.
INK="#152D3A"
SOOT="#263A46"
MUTED="#4B6773"
DIM="#416671"
LINE="#B9C9CB"
GHOST="#DAE5E5"
WHITE="#FFFFFF"
PAPER="#F0F5F5"
SEA="#036E76"
ICE="#DFF2F0"
AMBER="#F4A136"
GOLD="#A95016"
SAND="#FDEBD3"
FONTS={"R":"NotoSans-Regular","B":"NotoSans-Bold","M":"NotoSans-Medium",
       "C":"NotoSansMono-Regular","K":"NotoSansMono-Bold"}


def register():
    home=Path(os.environ.get("AIR_A_FONT_PATH","/usr/share/fonts/noto"))
    for code,name in FONTS.items():
        pdfmetrics.registerFont(TTFont("Air"+code,str(home/(name+".ttf"))))


def width(s,pt,f="R"):
    return pdfmetrics.stringWidth(s,"Air"+f,pt)/mm


def wrap(txt,w,size,font="R"):
    lines=[]
    for para in txt.split("\n"):
        line=""
        for word in para.split():
            test=(line+" "+word).strip()
            if width(test,size,font)>w+.01 and line:
                lines.append(line);line=word
            else:
                line=test
        lines.append(line)
    return lines


def dec(n,k=1):
    return f"{n:.{k}f}".replace(".",",")


class Sheet:
    def __init__(self,out,total,title,subtitle="СТЕНД B1"):
        register()
        out.parent.mkdir(parents=True,exist_ok=True)
        self.n=0;self.total=total;self.subtitle=subtitle
        self.c=canvas.Canvas(str(out),pagesize=(W*mm,H*mm),pageCompression=1)
        self.c.setTitle(title)
        self.c.setAuthor("AIR-A")
        self.c.setSubject("Инженерный прототип. До изготовления и испытаний")
        self.c.setCreator("AIR-A / ReportLab")

    def color(self,fill,stroke,th):
        if fill:self.c.setFillColor(HexColor(fill))
        if stroke:self.c.setStrokeColor(HexColor(stroke))
        self.c.setLineWidth(th*mm)

    def label(self,x,y,txt,size=10,font="R",color=INK,anchor="l",limit=None):
        txt=str(txt)
        w=width(txt,size,font)
        if limit is not None and w>limit+.15:
            raise ValueError(f"{self.n}: {w:.1f} > {limit} mm: {txt}")
        a=x-{"c":.5,"l":0.,"r":1.}[anchor]*w
        if a<-.1 or a+w>W+.1 or y>H or y<0:
            raise ValueError(f"{self.n}: out of bounds {a} {y} {txt}")
        self.c.setFont("Air"+font,size)
        self.c.setFillColor(HexColor(color))
        self.c.drawString(a*mm,(H-y)*mm,txt)
        return w

    def link(self,x,y,txt,url,size=8.5,font="M",color=SEA):
        w=self.label(x,y,txt,size,font,color)
        self.line(x,y+.9,x+w,y+.9,color,.14)
        self.c.linkURL(url,(x*mm,(H-y-1.6)*mm,(x+w)*mm,(H-y)*mm+size),relative=0,thickness=0)
        return w

    def text(self,x,y,w,txt,size=10.4,leading=5.,font="R",color=SOOT,bottom=None):
        lines=wrap(txt,w,size,font)
        if bottom and y+leading*(len(lines)-1)>bottom+.03:
            raise ValueError(f"p{self.n}: paragraph longer than {bottom} ends on "
                             f"{y+leading*(len(lines)-1)}: {txt[:50]}")
        for line in lines:
            self.label(x,y,line,size,font,color,limit=w)
            y+=leading
        return y

    def line(self,x,y,X,Y,color=INK,stroke=.25,dash=None):
        self.color(None,color,stroke)
        if dash:self.c.setDash([n*mm for n in dash])
        self.c.line(x*mm,(H-y)*mm,X*mm,(H-Y)*mm)
        if dash:self.c.setDash([])

    def path(self,pts,fill=None,stroke=INK,th=.25,closed=True):
        trace=self.c.beginPath()
        self.color(fill,stroke,th)
        for i,(x,y) in enumerate(pts):
            (trace.lineTo if i else trace.moveTo)(x*mm,(H-y)*mm)
        if closed:trace.close()
        self.c.drawPath(trace,stroke=bool(stroke),fill=bool(fill))

    def rect(self,x,y,w,h,fill=None,stroke=None,th=.25):
        self.color(fill,stroke,th)
        self.c.rect(x*mm,(H-y-h)*mm,w*mm,h*mm,fill=bool(fill),stroke=bool(stroke))

    def disk(self,x,y,r,fill=None,stroke=INK,th=.25):
        self.color(fill,stroke,th)
        self.c.circle(x*mm,(H-y)*mm,r*mm,fill=bool(fill),stroke=bool(stroke))

    def cross(self,x,y,r=3):
        self.line(x-r,y,x+r,y,DIM,.13)
        self.line(x,y-r,x,y+r,DIM,.13)

    def arrow(self,x,y,X,Y,color=SEA,th=.4,tip=2.3):
        d=hypot(X-x,Y-y)
        u,v=(X-x)/d,(Y-y)/d
        self.line(x,y,X-u*tip*.4,Y-v*tip*.4,color,th)
        self.path([(X,Y),(X-u*tip-v*.37*tip,Y-v*tip+u*.37*tip),
                   (X-u*tip+v*.37*tip,Y-v*tip-u*.37*tip)],color,None)

    def hdim(self,x1,x2,at,y,text,color=DIM):
        q=1 if y>at else -1
        for x in (x1,x2):
            self.line(x,at+q*.5,x,y+q*1.6,color,.14)
        self.line(x1,y,x2,y,color,.14)
        for x,k in ((x1,1),(x2,-1)):
            self.path([(x,y),(x+k*1.9,y-.42),(x+k*1.9,y+.42)],color,None)
        self.label(.5*(x1+x2),y-1.4,text,8.35,"C",color,"c")

    def vdim(self,y1,y2,at,x,text,color=DIM):
        q=1 if x>at else -1
        for y in (y1,y2):
            self.line(at+.5*q,y,x+1.6*q,y,color,.14)
        self.line(x,y1,x,y2,color,.14)
        for y,k in ((y1,1),(y2,-1)):
            self.path([(x,y),(x-.42,y+k*1.9),(x+.42,y+k*1.9)],color,None)
        self.c.saveState()
        self.c.translate((x-1.3)*mm,(H-.5*(y1+y2))*mm)
        self.c.rotate(90)
        self.c.setFont("AirC",8.35)
        self.c.setFillColor(HexColor(color))
        self.c.drawCentredString(0,0,text)
        self.c.restoreState()

    def image(self,x,y,w,file):
        img=ImageReader(str(file))
        X,Y=img.getSize()
        h=w*Y/X
        self.c.drawImage(img,x*mm,(H-y-h)*mm,w*mm,h*mm,mask="auto")
        return h

    def head(self,chapter,title,tag=None):
        if self.n:self.c.showPage()
        self.n+=1
        key=f"page_{self.n:02d}"
        self.c.bookmarkPage(key)
        self.c.addOutlineEntry(title,key,level=0)
        self.label(14,12.3,"AIR-A",12.5,"K",INK)
        self.label(35,12.2,self.subtitle,8.7,"K",SEA)
        self.label(283,12.2,chapter.upper(),8.7,"K",MUTED,"r",194)
        self.line(14,16,283,16,LINE,.24)
        self.line(14,16,31,16,AMBER,.98)
        self.label(14,29.3,title,24.4,"B",INK,limit=222 if tag else 269)
        if tag:self.label(283,28.7,tag,9.3,"K",GOLD,"r",45)
        self.line(14,195,283,195,LINE,.2)
        self.label(14,201.1,"AIR-A   /   "+self.subtitle+"   /   РАЗМЕРЫ В ММ",7.6,"K",MUTED)
        self.label(283,201.1,f"{self.n:02d}   /   {self.total:02d}",8.1,"K",MUTED,"r")

    def kicker(self,x,y,text,color=SEA):
        return self.label(x,y,text.upper(),8.6,"K",color)

    def rule(self,x,y,span=100):
        self.line(x,y,x+span,y,INK,.28)
        for i in range(0,span+1,5):
            self.line(x+i,y,x+i,y-(3 if i%10==0 else 1.5),INK,.24)
        self.label(x,y+4.4,"0",8.2,"C",INK,"c")
        self.label(x+span,y+4.4,str(span)+" мм",8.2,"C",INK,"r")

    def save(self):
        if self.n!=self.total:raise ValueError((self.n,self.total))
        self.c.save()
