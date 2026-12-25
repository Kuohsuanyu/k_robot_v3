"""佈線後：補接地/電源過孔、填銅、存檔。 用法: pcb_finish.py in.kicad_pcb out.kicad_pcb"""
import pcbnew,sys,math
from pcbnew import VECTOR2I,FromMM as mm
b=pcbnew.LoadBoard(sys.argv[1]); OX,OY=30,30
# ---- 手動補線 (自動佈線沒接上或走得不好的地方)
def line(net,layer,pl,w=.2):
    for p,q in zip(pl,pl[1:]):
        t=pcbnew.PCB_TRACK(b); t.SetStart(VECTOR2I(mm(OX+p[0]),mm(OY+p[1]))); t.SetEnd(VECTOR2I(mm(OX+q[0]),mm(OY+q[1]))); t.SetWidth(mm(w)); t.SetLayer(layer); t.SetNetCode(net); b.Add(t)
code=lambda s:[n for n in b.GetNetsByName().values() if n.GetNetname().split('/')[-1]==s][0].GetNetCode()
V5=code('+5V'); FB=code('FB_5V')     # 5V 回授：原 +5V 走線擋住，改從下方繞，回授線直接拉到 U600
for t in list(b.GetTracks()):
    s,e=t.GetStart(),t.GetEnd(); mx,my=(s.x+e.x)/2e6-OX,(s.y+e.y)/2e6-OY
    if t.Type()!=pcbnew.PCB_VIA_T and t.GetLayer()==pcbnew.F_Cu and t.GetNetCode() in(V5,FB) and 63.5<mx<67.3 and 51<my<52.3: b.Delete(t)
line(V5,pcbnew.F_Cu,[(63.62,52.4),(63.62,53.3),(67.42,53.3),(67.42,52.4)])
line(FB,pcbnew.F_Cu,[(70.6,49.75),(70.25,49.75),(70.15,49.65),(66.3,49.65),(65.78,50.17),(65.78,52.4)]); line(FB,pcbnew.F_Cu,[(63.58,50.6),(65.78,50.6)])
line(code('GND'),pcbnew.F_Cu,[(64.31,33.75),(63.4,33.75)])          # U300 第 14 腳接到中央接地墊
V12=code('+12V'); line(V12,pcbnew.F_Cu,[(51.75,25.95),(52.23,25.7),(52.5,25.1)],.3)   # U410 輸入腳接到內層 12V
for x,y in((52.23,25.7),(52.5,25.1)):
    v=pcbnew.PCB_VIA(b); v.SetPosition(VECTOR2I(mm(OX+x),mm(OY+y))); v.SetWidth(mm(.6)); v.SetDrill(mm(.3)); v.SetNetCode(V12); b.Add(v)
DP=code('USB_DS2_P')   # 第二顆 MCU 的 USB D+ 貼著 D- 走
for t in []:
    if t.GetNetCode()==DP and t.GetLayer()==pcbnew.B_Cu and t.Type()!=pcbnew.PCB_VIA_T: b.Delete(t)
if 0: line(DP,pcbnew.B_Cu,[(104.69,32.3),(105.74,33.35),(105.74,57.806),(116.79,68.856),(116.79,69.97),(117.26,70.44)])
# KiCad 內部把網名裡的 / 存成 {slash}
for n in b.GetNetsByName().values():
    if n.GetNetname().startswith('unconnected-') and '/' in n.GetNetname(): n.SetNetname(n.GetNetname().replace('/','{slash}'))
zs=[z for z in b.Zones()]; F,B,I1,I2=pcbnew.F_Cu,pcbnew.B_Cu,pcbnew.In1_Cu,pcbnew.In2_Cu
pcbnew.ZONE_FILLER(b).Fill(b.Zones())
names={n.split('/')[-1]:n for n in map(str,b.GetNetsByName().keys())}
D,DR=.6,.3; r=mm(D/2); clr=mm(.2)
holes=[(p.GetPosition(),max(p.GetDrillSizeX(),p.GetDrillSizeY())/2) for f in b.GetFootprints() for p in f.Pads() if p.GetDrillSizeX()>0]+[(t.GetPosition(),t.GetDrillValue()/2) for t in b.GetTracks() if t.Type()==pcbnew.PCB_VIA_T]
pads=[p for f in b.GetFootprints() for p in f.Pads()]; trk=[t for t in b.GetTracks()]
def ok(pt,net):
    for h,hr in holes:
        if math.hypot(pt.x-h.x,pt.y-h.y)<hr+mm(DR/2)+mm(.3): return False
    for p in pads:
        bb=p.GetBoundingBox(); bb.Inflate(r+clr)
        if bb.Contains(pt): return False
    for t in trk:
        if t.GetNetCode()!=net and t.HitTest(pt,r+clr): return False
    return True
cnt={}
def grid(net,layers,x0,y0,x1,y1,step,maxn=999):
    code=b.FindNet(names[net]).GetNetCode(); n=0; y=y0
    while y<=y1:
        x=x0
        while x<=x1:
            pt=VECTOR2I(mm(OX+x),mm(OY+y)); x+=step
            if n<maxn and all(any(z.GetNetCode()==code and z.IsOnLayer(l) and z.HitTestFilledArea(l,pt,0) and all(z.HitTestFilledArea(l,VECTOR2I(int(pt.x+r*math.cos(a)),int(pt.y+r*math.sin(a))),0) for a in(0,1.57,3.14,4.71)) for z in zs) for l in layers) and ok(pt,code):
                v=pcbnew.PCB_VIA(b); v.SetPosition(pt); v.SetWidth(mm(D)); v.SetDrill(mm(DR)); v.SetNetCode(code); b.Add(v); holes.append((pt,mm(DR/2))); trk.append(v); n+=1
        y+=step
    cnt[net]=cnt.get(net,0)+n
grid('GND',(F,I1),96.3,5.4,99.6,8.4,.25,2)   # 小銅塊接到內層
grid('VIN_RAW',(F,B),9.5,44,29,54.5,1.6)
grid('12V_FUSED',(F,B),31.5,43.2,44.8,55.6,1.5)
grid('12V_PROT',(F,B),46,31.8,61,55.6,1.4)
grid('+12V',(F,I2),56,28.2,69,31.2,1.0)
grid('+12V',(F,I2),26,25.5,94,56,2.0)
grid('+5V',(F,I2),26,63,92,74,2.0)
grid('GND',(F,I1),1.5,1.5,158.5,98.5,3.5)
print(cnt); pcbnew.ZONE_FILLER(b).Fill(b.Zones()); pcbnew.SaveBoard(sys.argv[2],b)
