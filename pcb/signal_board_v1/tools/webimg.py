"""更新互動講解的圖：webimg.py 電路圖.pdf 板子渲染.png (需 pymupdf, pillow)"""
import sys,re,json,pymupdf
from PIL import Image
im=Image.open(sys.argv[2]).convert('RGB'); im.crop((165,131,2218,1414)).resize((1600,1000)).save('互動講解/board.webp',quality=84)
d=pymupdf.open(sys.argv[1]); m=72/25.4; out={}
B=dict(s_in=(1,(18,18,332,102),(.02,.3,.443,.87)),s_hot=(1,(18,18,332,102),(.407,.3,.937,.9)),s_efuse=(1,(24,113,178,167),(.05,.22,.995,.97)),s_buck=(2,(18,18,302,102),(.03,.24,.76,.8)),s_ldo=(2,(308,18,472,102),(.18,.33,.86,.63)),
 s_usb33=(3,(40,186,165,226),(0,0,1,1)),s_usbc=(3,(13,18,187,152),(.1,.26,.87,.67)),s_hub=(3,(190,18,407,152),(.24,.22,.92,.65)),s_mcu=(4,(13,18,174,274),(.03,.08,.83,.88)),s_can=(4,(176,18,407,144),(.04,.32,.92,.86)))
for n,(pg,(a,b,c,e),(x0,y0,x1,y1)) in B.items():
    w,h=c-a,e-b; r=pymupdf.Rect((a+x0*w)*m,(b+y0*h)*m,(a+x1*w)*m,(b+y1*h)*m); z=1300/r.width; p=d[pg].get_pixmap(matrix=pymupdf.Matrix(z,z),clip=r)
    Image.frombytes('RGB',(p.width,p.height),p.samples).save(f'互動講解/{n}.webp',quality=72)
    H={w[4]:[round((w[0]-r.x0)/r.width*100,1),round((w[1]-r.y0)/r.height*100,1),round((w[2]-w[0])/r.width*100,1),round((w[3]-w[1])/r.height*100,1)] for w in d[pg].get_text('words',clip=r) if re.fullmatch(r'(R|C|D|L|Q|U|J|JP|F|Y|SW)\d+',w[4])}
    out[n]=dict(w=p.width,h=p.height,p=H)
json.dump(out,open('tools/hot.json','w'))
