"""由網表建立 PCB：放零件、板框、鋪銅。用 KiCad 內附 python 執行。 用法: pcb_place.py netlist.xml KiCad根目錄"""
import pcbnew,sys,os,json,xml.etree.ElementTree as E
from pcbnew import VECTOR2I,FromMM as mm
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PCB=H+'/signal_board_v1.kicad_pcb'; PRO=H+'/signal_board_v1.kicad_pro'
W,HH=160,100; OX,OY=30,30
P={}   # ref:(x,y,rot)
P.update(H1=(4,4,0),H2=(156,4,0),H3=(4,96,0),H4=(156,96,0),J2=(6.5,49,270),F2=(30,46,0),Q1=(48,46,0),U301=(43,53.4,0),C308=(39.1,52.3,0),C309=(39.1,54.4,180),
 D301=(63,44,0),U300=(62.4,33,0),D303=(56.4,30.95,90),C303=(58.1,35.32,0),R302=(58.4,36.88,0),R303=(58.4,38.44,180),C305=(60.75,37.4,270),R304=(62.35,37.4,270),R305=(63.95,37.4,270),C306=(65.55,37.4,270),C304=(66.7,33.4,0),C300=(33.5,36,0),C301=(47.5,36,0),C302=(71.5,33,0),R301=(71.5,36,0),D302=(71.5,38,0))
for k in range(4):                                   # 12V 輸出, 上緣
    x=31+16*k; b=400+10*k
    for r,(dx,y,a) in {f'J{b}':(5.5,4.4,180),f'D{b}':(0,14.4,180),f'C{b+2}':(8.3,18,90),f'R{b+3}':(-2.7,18,0),f'D{b+1}':(.9,18,180),f'D{b+2}':(-2.7,20,0),f'R{b+4}':(.9,20,0),
      f'R{b+2}':(.6,22.2,180),f'U{b}':(4,25,90),f'C{b+1}':(.6,24.2,180),f'R{b}':(.6,27.8,180),f'R{b+1}':(.6,26,180),f'C{b}':(7.8,26.6,0)}.items(): P[r]=(x+dx,y,a)
for k in range(4):                                   # 5V 輸出, 下緣
    x=31+13*k; b=500+10*k
    for r,(dx,y,a) in {f'J{b}':(0,96.5,0),f'D{b}':(1,84.9,0),f'C{b+2}':(0,81.4,0),f'U{b}':(1,75,270),f'R{b+2}':(4.4,76.2,0),f'D{b+2}':(4.4,78.2,180),f'R{b+4}':(4.4,80,0),
      f'R{b+3}':(-4,78.2,180),f'D{b+1}':(-4,80,0),f'C{b+1}':(4.4,74.2,0),f'R{b}':(4.4,70.6,0),f'R{b+1}':(4.4,72.4,0),f'C{b}':(-2.4,73.4,180)}.items(): P[r]=(x+dx,y,a)
P.update(U600=(72,50,0),C602=(72.3,46.7,180),C600=(72.4,44.6,180),C601=(72.4,42.1,180),L600=(72.4,61.5,270),C603=(75.8,52.8,0),R603=(66.6,50.6,0),R602=(66.6,52.4,180),R604=(62.8,52.4,180),C604=(62.8,50.6,0),
 C605=(82,64.4,0),C606=(82,67.1,0),C607=(63.4,66.4,180),R605=(87.5,62,0),D600=(87.5,60,0),J600=(84.2,96.5,0),U601=(88,76.4,0),C608=(88,73,0),C609=(88,80,0))
P.update(J1=(104,4.6,180),F1=(112.5,9.5,0),C1=(112.5,12.5,0),R1=(97.5,9,0),R2=(97.5,11,0),U1=(104,13.5,90),U2=(104,27,0),C3=(103.3,20.8,90),C2=(101.5,20.8,90),C4=(98,18.5,0),Y1=(97.6,23,0),U3=(98,32,0),C5=(98,28.8,0),C6=(98,35.4,0),R3=(98,38.4,0),D1=(98,40.4,0))
for m in (1,2):
    x,y=120,[31,73][m-1]; b=100+10*(m-1)
    for r,(dx,dy,a) in {f'U{9+m}':(0,0,0),f'C{b+4}':(-7.4,-3.8,180),f'C{b+2}':(-7.4,-2,180),f'C{b+3}':(-7.4,-.2,180),f'Y{9+m}':(-9.8,3.8,0),f'C{b}':(-9.8,6.9,0),f'C{b+1}':(-9.8,8.7,0),f'C{b+5}':(-5.4,7.4,0),
      f'D{b}':(-1.5,7.4,0),f'R{b}':(-1.5,9.2,180),f'D{b+1}':(2.2,7.4,0),f'R{b+1}':(2.2,9.2,180),f'SW{b}':(-7,14.5,0),f'R{b+2}':(0,13,0),f'J{b}':(8.8,9.5,0)}.items(): P[r]=(x+dx,y+dy,a)
for i in range(4):
    y=22+20*i
    for r,(x,dy,a) in {f'J{10+i}':(156.7,3.81,90),f'D{200+i}':(149.4,0,180),f'U{20+i}':(139,0,0),f'C{201+2*i}':(133.4,1,90),f'R{200+2*i}':(133.4,-3,90),f'C{200+2*i}':(144.6,2.8,0),f'R{201+2*i}':(143.2,6.4,0),f'JP{200+i}':(147.5,6.4,90)}.items(): P[r]=(x,y+dy,a)
def at(x,y): return VECTOR2I(mm(OX+x),mm(OY+y))
# ---- 專案設定 (線寬 / 間距)
pro=json.load(open(PRO)) if os.path.exists(PRO) else {}
cls=lambda n,w,c,vd,vh,pr: dict(name=n,track_width=w,clearance=c,via_diameter=vd,via_drill=vh,diff_pair_width=.2,diff_pair_gap=.15,diff_pair_via_gap=.25,microvia_diameter=.3,microvia_drill=.1,bus_width=12,wire_width=6,line_style=0,pcb_color="rgba(0, 0, 0, 0.000)",schematic_color="rgba(0, 0, 0, 0.000)",priority=pr)
pro['net_settings']={"classes":[cls('Default',.2,.15,.55,.3,2147483647),cls('Power',.5,.15,.7,.35,0)],"meta":{"version":4},"net_colors":None,"netclass_assignments":None,
 "netclass_patterns":[{"netclass":"Power","pattern":p} for p in ('*12V*','*5V_OUT*','+5V','*VIN_RAW','*3V3_OUT','*/SW','*VBUS_USB')]}
pro.setdefault('board',{}).setdefault('design_settings',{})['rules']={"min_clearance":.12,"min_track_width":.15,"min_via_diameter":.45,"min_through_hole_diameter":.25,"min_copper_edge_clearance":.3,"min_hole_to_hole":.25,"min_hole_clearance":.15,"min_via_annular_width":.1,"min_resolved_spokes":1,"min_text_height":.7,"min_text_thickness":.08}
json.dump(pro,open(PRO,'w'),indent=2)
r=E.parse(sys.argv[1]).getroot(); K=sys.argv[2]
if os.path.exists(PCB): os.remove(PCB)
b=pcbnew.NewBoard(PCB); b.SetCopperLayerCount(4)
b.GetDesignSettings().SetBoardThickness(mm(1.6))
nets={}; pad={}
for n in r.iter('net'):
    ni=pcbnew.NETINFO_ITEM(b,n.get('name')); b.Add(ni); nets[n.get('name')]=ni
    for x in n.iter('node'): pad[x.get('ref'),x.get('pin')]=ni
def short(n): return n.split('/')[-1]
bad=[]
for c in r.iter('comp'):
    ref=c.get('ref'); l,n=c.findtext('footprint').split(':')
    f=pcbnew.FootprintLoad(H+'/lib/sigbd.pretty' if l=='sigbd' else f'{K}/share/kicad/footprints/{l}.pretty',n)
    f.SetFPID(pcbnew.LIB_ID(l,n)); f.SetReference(ref); f.SetValue(c.findtext('value'))
    sp=c.find('sheetpath'); f.SetPath(pcbnew.KIID_PATH(sp.get('tstamps')+c.findtext('tstamps').split()[0])); f.SetSheetname(sp.get('names'))
    for fl in c.iter('field'):
        if fl.get('name')=='LCSC' and fl.text: f.SetField('LCSC',fl.text); [q.SetVisible(False) for q in f.GetFields() if q.GetName()=='LCSC']
    b.Add(f)
    if ref not in P: bad.append(ref); continue
    x,y,a=P[ref]; f.SetPosition(at(x,y)); f.SetOrientationDegrees(a)
    for q in f.Pads():
        k=(ref,q.GetNumber())
        if q.GetAttribute()==pcbnew.PAD_ATTRIB_PTH and not q.GetNumber(): q.SetAttribute(pcbnew.PAD_ATTRIB_NPTH)
        if n.startswith('Texas_DSG') and q.GetDrillSizeX()>0: q.SetDrillSize(VECTOR2I(mm(.3),mm(.3))); q.SetSize(VECTOR2I(mm(.6),mm(.6)))
        if k in pad: q.SetNet(pad[k])
        if q.GetAttribute()==pcbnew.PAD_ATTRIB_PTH and ref[0]=='J' and ref in('J2','J400','J410','J420','J430'): q.SetLocalZoneConnection(pcbnew.ZONE_CONNECTION_FULL)
    t=f.Reference(); t.SetTextSize(VECTOR2I(mm(.8),mm(.8))); t.SetTextThickness(mm(.12)); f.Value().SetVisible(False)
    if ref[0]=='J': t.SetVisible(False)
    if ref[0] in 'RCDU' or ref[0]=='H': t.SetVisible(ref in('C300','C301','D301'))
print('未放置',bad)
# ---- 板框 (圓角 3 mm)
R=3
def seg(a,c):
    s=pcbnew.PCB_SHAPE(b,pcbnew.SHAPE_T_SEGMENT); s.SetStart(at(*a)); s.SetEnd(at(*c)); s.SetLayer(pcbnew.Edge_Cuts); s.SetWidth(mm(.1)); b.Add(s)
def arc(a,m,c):
    s=pcbnew.PCB_SHAPE(b,pcbnew.SHAPE_T_ARC); s.SetArcGeometry(at(*a),at(*m),at(*c)); s.SetLayer(pcbnew.Edge_Cuts); s.SetWidth(mm(.1)); b.Add(s)
q=R*(1-.70710678)
seg((R,0),(W-R,0));seg((W,R),(W,HH-R));seg((W-R,HH),(R,HH));seg((0,HH-R),(0,R))
arc((W-R,0),(W-q,q),(W,R));arc((W,HH-R),(W-q,HH-q),(W-R,HH));arc((R,HH),(q,HH-q),(0,HH-R));arc((0,R),(q,q),(R,0))
# ---- 鋪銅
def zone(net,layer,pts,pr=1,full=True):
    z=pcbnew.ZONE(b); z.SetNet(nets[net]); z.SetLayer(layer); o=z.Outline(); o.NewOutline()
    for p in pts: v=at(*p); o.Append(v.x,v.y)
    z.SetAssignedPriority(pr); z.SetLocalClearance(mm(.2)); z.SetMinThickness(mm(.2)); z.SetThermalReliefGap(mm(.25)); z.SetThermalReliefSpokeWidth(mm(.4))
    z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL if full else pcbnew.ZONE_CONNECTION_THERMAL); z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS); b.Add(z)
N=lambda s:[n for n in nets if short(n)==s][0]
rect=lambda a,c,d,e:[(a,c),(d,c),(d,e),(a,e)]; F,B,I1,I2=pcbnew.F_Cu,pcbnew.B_Cu,pcbnew.In1_Cu,pcbnew.In2_Cu
e=.5
for l in (F,B,I1): zone('GND',l,rect(e,e,W-e,HH-e),0,False)
zone('+12V',I2,rect(24,12,94,56.5)); zone('+5V',I2,rect(24,57.5,94,88)); zone('+3V3',I2,rect(95.5,14,152,96)); 
zone('+12V',F,[(26,25.4),(94,25.4),(94,41.1),(77.6,41.1),(77.6,50.6),(72.5,50.6),(72.5,41.1),(68.6,41.1),(68.6,32.45),(63.9,32.45),(63.9,31.4),(54.8,31.4),(54.8,41.1),(26,41.1)],3)
zone(N('12V_PROT'),F,[(50,41.6),(55.1,41.6),(55.1,31.5),(63.75,31.5),(63.75,32.6),(64.6,32.6),(64.6,32.9),(63.75,32.9),(63.75,33.1),(61.05,33.1),(59.7,33.1),(59.7,41.6),(60.6,41.6),(60.6,56),(45.5,56),(45.5,42.6),(50,42.6)],4)
zone(N('12V_PROT'),B,[(45.5,42.6),(50,42.6),(50,31.5),(64.5,31.5),(64.5,50.4),(60.6,50.4),(60.6,56),(45.5,56)],4)
zone(N('VIN_RAW'),F,rect(4.4,43.3,29.4,54.6),4); zone(N('VIN_RAW'),B,rect(4.4,43.3,29.4,54.6),4)
zone(N('12V_FUSED'),F,rect(30.6,42.6,45.3,56),4); zone(N('12V_FUSED'),B,rect(30.6,42.6,45.3,56),4)   # Q1 散熱與 13A 主幹：雙面銅
zone(N('SW'),F,[(71.9,50.4),(72.7,50.4),(75.2,52),(77.4,52),(77.4,53.7),(75.5,53.7),(75.5,58),(69.3,58),(69.3,53.7),(71.9,52)],5)
zone('+5V',F,[(26,63),(66,63),(66,64.2),(92,64.2),(92,74.2),(26,74.2)],2)
for k in range(4):
    x=31+16*k; zone(N(f'12V_OUT{k+1}'),F,[(x+2.6,2.6),(x+9.4,2.6),(x+9.4,23),(x+5.4,24.4),(x+4.4,24.4),(x+4.4,17),(x+1,16.4),(x+1,12.6),(x+2.6,12.6)],4)
    x=31+13*k; zone(N(f'5V_OUT{k+1}'),F,[(x-.2,75.6),(x+.6,75.6),(x+.6,79.8),(x+.6,87),(x+1.4,88),(x+1.4,98),(x-1.6,98),(x-2.2,87),(x-2.2,79.6),(x-1.2,78)],4)
zone('GND',F,rect(69,41.3,72.15,50.4),6)
# ---- 文字
def txt(s,x,y,sz=1.2,l=pcbnew.F_SilkS,a=0,th=.18):
    t=pcbnew.PCB_TEXT(b); t.SetText(s); t.SetPosition(at(x,y)); t.SetTextSize(VECTOR2I(mm(sz),mm(sz))); t.SetTextThickness(mm(th)); t.SetLayer(l); t.SetTextAngleDegrees(a); t.SetMirrored(l==pcbnew.B_SilkS); b.Add(t)
for k in range(4): txt(['12V JETSON 3.5A','12V 1.8A','12V 1.8A','12V 1.8A'][k],34+16*k,11.95,.8,th=.14); txt('-',31.42+16*k,10.75,1); txt('+',36.5+16*k,10.75,1); txt('5V 1.8A',33+13*k,89.9,.9); txt('+',31+13*k,91.7,1.1); txt('-',34.81+13*k,91.7,1.1)
txt('3V3 0.3A',88,89.7,1); txt('+',84.2,91.7,1.1); txt('-',88.01,91.7,1.1); txt('-',91.82,91.7,1.1); txt('12V IN',13.8,53.8,1.1,a=90); txt('+',13.8,49,1.5); txt('-',13.8,58.5,1.5); txt('ATO 15A',36,49.6,1)
for i,n in enumerate(('LEFT LEG','RIGHT LEG','BMS','SPARE')): txt(f'CAN{i+1} {n}',145,15.6+20*i,1.2); [txt(q,152.1,22+20*i+d,.8,th=.12) for q,d in(('H',3.81),('L',0),('G',-3.81))]; txt('120R',148.8,31.2+20*i,.8,th=.12)
txt('USB -> JETSON',104.4,10.35,.8,th=.14); txt('BIPED SIGNAL BOARD v1  2026-12-24',45,59.6,1.2); txt('12V->5V 6A',84,57,1)
txt('BIPED WHEEL v1 - SIGNAL BOARD v1\nJLCJLCJLCJLC',80,50,2,pcbnew.B_SilkS,th=.3)
from fanout import fanout; fanout(b); pcbnew.SaveBoard(PCB,b); print('ok',len(list(b.GetFootprints())))
