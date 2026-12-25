"""小型 KiCad 原理圖產生器：放符號、拉線、標籤，自動補接點。"""
import os,uuid,copy
from sx import *
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K=os.path.expanduser('~/AppData/Local/Programs/KiCad/10.0/share/kicad/symbols/')
NS=uuid.UUID('5d0c1f1e-0000-4000-8000-000000000001'); PROJ='signal_board_v1'
_n=[0]
def uid(k=None):
    _n[0]+=1; return str(uuid.uuid5(NS,k or f'auto{_n[0]}'))
_lib={}
def getsym(lib,name):
    if lib not in _lib:
        f=H+'/lib/sigbd.kicad_sym' if lib=='sigbd' else K+lib+'.kicad_sym'
        _lib[lib]={s[1]:s for s in kids(parse(open(f,encoding='utf8').read()),'symbol')}
    s=copy.deepcopy(_lib[lib][name]); e=kid(s,'extends')
    if e:
        b=copy.deepcopy(getsym(lib,str(e[1]))); bn=str(e[1])
        over={p[1]:p for p in kids(s,'property')}
        b=[(over.pop(i[1]) if isinstance(i,list) and i[0]=='property' and i[1] in over else i) for i in b]
        for u in kids(b,'symbol'): u[1]=Q(u[1].replace(bn,name))
        b[1]=Q(name); s=b
    return s
def r2(v): return round(v+0.0,3)
def rotv(x,y,r):
    for _ in range(int(r)//90): x,y=-y,x
    return x,y
FX='(effects (font (size {0} {0})){1})'
class Part:
    def __init__(s,pins,dirs): s.p=pins; s.d=dirs
    def __getitem__(s,k): return s.p[str(k)]
class Sheet:
    REG=[]; pwr=0
    def __init__(s,name,title,paper='A3'):
        s.name=name;s.title=title;s.paper=paper;s.items=[];s.libs={};s.segs=[];s.ends=[];s.uuid=uid('sheetfile-'+name);s.path='/'+uid('root')+('' if name==PROJ else '/'+uid('sheet-'+name)); Sheet.REG.append(s)
    def part(s,ref,lib,name,val,x,y,rot=0,mir='',fp='',lcsc='',rp=None,vp=None,dnp=False,hideval=False,just='left',extra=None):
        key=lib+':'+name
        if key not in s.libs:
            q=getsym(lib,name); q[1]=Q(key); s.libs[key]=q
        pins={};dirs={}
        for u in kids(s.libs[key],'symbol'):
            for p in kids(u,'pin'):
                a=kid(p,'at'); px,py,pa=float(a[1]),float(a[2]),float(a[3])
                dx,dy=rotv(px,py,rot); vx,vy=rotv(1,0,pa); vx,vy=rotv(vx,vy,rot)
                if mir=='x': dy=-dy;vy=-vy
                if mir=='y': dx=-dx;vx=-vx
                n=str(kid(p,'number')[1]); pins[n]=(r2(x+dx),r2(y-dy)); dirs[n]=(-round(vx),round(vy))
        s.ends+=[v for v in set(pins.values())]
        pw=ref.startswith('#')
        rp=rp or (2.54,-1.27); vp=vp or (2.54,1.27); ta=90 if rot in(90,270) else 0
        jj=lambda:'' if just=='c' else f' (justify {just})'
        props=f'(property "Reference" "{ref}" (at {r2(x+rp[0])} {r2(y+rp[1])} {ta}) {"(hide yes)" if pw else ""} {FX.format(1.27,jj())})'
        props+=f'(property "Value" "{val}" (at {r2(x+vp[0])} {r2(y+vp[1])} {ta}) {"(hide yes)" if hideval else ""} {FX.format(1.27,jj())})'
        props+=f'(property "Footprint" "{fp}" (at {x} {y} 0) (hide yes) {FX.format(1.27,"")})(property "Datasheet" "" (at {x} {y} 0) (hide yes) {FX.format(1.27,"")})'
        if lcsc: props+=f'(property "LCSC" "{lcsc}" (at {x} {y} 0) (hide yes) {FX.format(1.27,"")})'
        s.items.append(f'(symbol (lib_id "{key}") (at {x} {y} {rot}) {f"(mirror {mir})" if mir else ""} (unit 1) (exclude_from_sim no) (in_bom {"no" if pw or lib=="Mechanical" else "yes"}) (on_board yes) (dnp {"yes" if dnp else "no"}) (uuid "{uid("part-"+ref)}") {props} '
          +' '.join(f'(pin "{n}" (uuid "{uid()}"))' for n in pins)+f' (instances (project "{PROJ}" (path "{s.path}" (reference "{ref}") (unit 1)))))')
        return Part(pins,dirs)
    def w(s,*pts):
        pts=[(r2(a),r2(b)) for a,b in pts]
        for a,b in zip(pts,pts[1:]):
            if a==b: continue
            assert a[0]==b[0] or a[1]==b[1],(s.name,a,b)
            s.segs.append((a,b)); s.ends+=[a,b]
            s.items.append(f'(wire (pts (xy {r2(a[0])} {r2(a[1])}) (xy {r2(b[0])} {r2(b[1])})) (stroke (width 0) (type default)) (uuid "{uid()}"))')
    def pw(s,net,p,rot=0):
        Sheet.pwr+=1; up=(net!='GND')
        s.part(f'#PWR{Sheet.pwr:03d}','power',net,net,p[0],p[1],rot,vp=(0,-3.81 if up else 3.81),rp=(0,0),just='c',hideval=(not up))
    def gnd(s,p): s.pw('GND',p)
    def flag(s,p):
        Sheet.pwr+=1; s.part(f'#FLG{Sheet.pwr:03d}','power','PWR_FLAG','PWR_FLAG',p[0],p[1],rp=(0,0),vp=(0,-5),just='c',hideval=True)
    def lab(s,net,p,d,glob=False):
        a={(1,0):0,(-1,0):180,(0,-1):90,(0,1):270}[d]; j='left' if a in(0,90) else 'right'; p=(r2(p[0]),r2(p[1])); s.ends.append(p)
        if glob: s.items.append(f'(global_label "{net}" (shape passive) (at {p[0]} {p[1]} {a}) (effects (font (size 1.27 1.27)) (justify {j})) (uuid "{uid()}") (property "Intersheetrefs" "" (at {p[0]} {p[1]} 0) (hide yes) (effects (font (size 1.27 1.27)))))')
        else: s.items.append(f'(label "{net}" (at {p[0]} {p[1]} {a}) (effects (font (size 1.27 1.27)) (justify {j} bottom)) (uuid "{uid()}"))')
    def stub(s,part,pin,net,L=2.54,glob=False):
        p=part[pin]; d=part.d[str(pin)]; q=(r2(p[0]+d[0]*L),r2(p[1]+d[1]*L)); s.w(p,q)
        if net in('GND','+3V3','+5V','+12V'): s.pw(net,q,{(1,0):90,(-1,0):270,(0,1):0,(0,-1):180}[d] if net=='GND' else {(1,0):270,(-1,0):90,(0,1):180,(0,-1):0}[d])
        else: s.lab(net,q,d,glob)
        return q
    def nc(s,part,*pins):
        for n in pins: p=part[n]; s.items.append(f'(no_connect (at {p[0]} {p[1]}) (uuid "{uid()}"))')
    def text(s,t,x,y,size=1.6,color=None,bold=False):
        c=f' (color {color} 1)' if color else ''; t=t.replace('\n','\\n')
        s.items.append(f'(text "{t}" (exclude_from_sim no) (at {x} {y} 0) (effects (font (size {size} {size}){" (bold yes)" if bold else ""}{c}) (justify left top)) (uuid "{uid()}"))')
    def box(s,x1,y1,x2,y2,title,color='0 90 160'):
        s.items.append(f'(rectangle (start {x1} {y1}) (end {x2} {y2}) (stroke (width 0.3) (type dash) (color {color} 1)) (fill (type none)) (uuid "{uid()}"))')
        s.text(title,x1+2,y1+2,2.3,color,True)
    def pp(s): return '"User" '+s.paper.split('"')[1] if 'User' in s.paper else f'"{s.paper}"'
    def write(s,extra=''):
        on=lambda p,a,b: (a[0]==b[0]==p[0] and min(a[1],b[1])<p[1]<max(a[1],b[1])) or (a[1]==b[1]==p[1] and min(a[0],b[0])<p[0]<max(a[0],b[0]))
        from collections import Counter
        c=Counter((r2(x),r2(y)) for x,y in s.ends); J=[p for p,n in c.items() if n>=3 or any(on(p,a,b) for a,b in s.segs)]
        jx=''.join(f'(junction (at {x} {y}) (diameter 0) (color 0 0 0 0) (uuid "{uid()}"))' for x,y in J)
        t=f'(kicad_sch (version 20250114) (generator "eeschema") (generator_version "9.0") (uuid "{s.uuid if s.name!=PROJ else uid("root")}") (paper {s.pp()}) (title_block (title "{s.title}") (date "2026-12-24") (rev "v1") (comment 1 "雙足輪式 v1 訊號板：4 路 CAN 轉 USB + 12V/5V/3.3V 分電"))\n(lib_symbols {" ".join(dump(q) for q in s.libs.values())})\n'+jx+'\n'.join(s.items)+extra+'\n(embedded_fonts no))\n'
        open(f'{H}/{s.name}.kicad_sch','w',encoding='utf8').write(t)
