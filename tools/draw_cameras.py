from PIL import Image,ImageFont,ImageDraw
from pathlib import Path
import os,sys
p=Path(sys.argv[1])/'机位分布示意图_俯视修正版.png'
im=Image.new('RGB',(1800,1400),'white');d=ImageDraw.Draw(im);ink='#173045';blue='#195F95';green='#08725F';gray='#456074';orange='#995321';boxes=[]
def text(x,y,s,z=32,c=ink,b=False):
 f=ImageFont.truetype(os.getenv('MOTION_FONT',str(Path(os.environ.get('WINDIR',''))/'Fonts'/('msyhbd.ttc' if b else 'msyh.ttc'))),z);r=d.textbbox((x,y),s,font=f,anchor='mm');assert 0<r[0]<r[2]<1800 and 0<r[1]<r[3]<1400
 for l,t,h,u in boxes:assert r[0]>=h or r[2]<=l or r[1]>=u or r[3]<=t,s
 boxes.append(r);d.text((x,y),s,font=f,fill=c,anchor='mm')
def arrow(x,y,a,b,c):
 d.line((x,y,a,b),fill=c,width=6);i=(a>x)-(a<x);j=(b>y)-(b<y);d.polygon([(a,b),(a-i*24+j*12,b-j*24+i*12),(a-i*24-j*12,b-j*24-i*12)],c)
def dot(x,y,r,c):d.ellipse((x-r,y-r,x+r,y+r),fill=c,outline='white',width=3)
def xy(x,y):return round(900-160*x),round(300+160*y)
text(900,55,'五机位分布图  |  俯视',52,ink,True);text(900,126,'球门在上，守门员面朝下方。守门员的右手侧在图左，左手侧在图右。',35,gray)
d.rounded_rectangle((42,189,1758,1276),24,fill='#F8FAFC',outline='#D7E1E7',width=3)
for x in range(100,1710,160):d.line((x,283,x,1110),'#E2E8EE',2)
for y in range(300,1110,160):d.line((100,y,1700,y),'#E2E8EE',2)
arrow(1690,300,102,300,gray);arrow(900,302,900,828,gray);text(219,249,'+x  守门员右侧',32,ink,True);text(1574,249,'−x  守门员左侧',32,ink,True);text(965,800,'+y',32,gray,True)
text(900,244,'球门中心  (0, 0)',36,ink,True);d.line((710,300,1090,300),ink,13);dot(900,300,9,'white');dot(900,380,20,green);arrow(900,407,900,485,green);text(1110,420,'守门员  (0, 0.5)',32,green,True);text(1050,477,'面向点球点',29,green)
for x in range(110,1681,42):d.line((x,700,x+23,700),orange,4)
dot(900,700,17,ink);text(900,644,'点球点  (0, 2.5)',33,ink,True);text(1435,648,'带球路径  y = 2.5 m',31,orange)
for id,x,y,i,j in [('04',4,0.5,1,0),('05',-4,0.5,-1,0),('02',1.6,5,0,-1),('01',0,5,0,-1),('03',-1.6,5,0,-1)]:
 X,Y=xy(x,y);arrow(X,Y,X+i*217,Y+j*161,blue);dot(X,Y,42,blue);text(X,Y-2,id,36,'white',True);text(X,Y+83,f'({x}, {y})',33,ink,True)
text(900,1240,'面向球门看，前排机位从左到右：02、01、03',30,gray)
text(900,1340,'蓝色箭头表示镜头朝向   |   坐标单位：米   |   镜头高度：0.96 米   |   机位等比例，门宽仅示意',30,gray)
im=im.crop((0,0,1800,1382));im.save(p);Image.open(p).verify();print(p,len(boxes))