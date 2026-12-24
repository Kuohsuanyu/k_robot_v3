"""產生專案自己的符號庫 / 封裝庫 (lib/sigbd.*)。"""
import os,re
from sx import *
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD=os.path.expanduser('~/Desktop/工作資料/學習資料/kicad/projects/usb2can_4ch_pdb/lib/')
E2K=os.path.expanduser('~/kicad-mcp/e2k_out/sigbd.pretty/')
def pin(t,x,y,a,name,num,hide=False):
    return f'(pin {t} line (at {x} {y} {a}) (length 2.54){" (hide yes)" if hide else ""} (name "{name}" (effects (font (size 1.27 1.27)))) (number "{num}" (effects (font (size 1.27 1.27)))))'
def sym(n,ref,w,h,pins,desc,ds):
    pr=lambda k,v,x,y,hd: f'(property "{k}" "{v}" (at {x} {y} 0) {"(hide yes)" if hd else ""} (effects (font (size 1.27 1.27)) (justify left)))'
    return (f'(symbol "{n}" (pin_names (offset 0.762)) (exclude_from_sim no) (in_bom yes) (on_board yes) '
     +pr('Reference',ref,-w,h+1.27,0)+pr('Value',n,-w,h+3.81,0)+pr('Footprint','',0,0,1)+pr('Datasheet',ds,0,0,1)+pr('Description',desc,0,0,1)
     +f'(symbol "{n}_0_1" (rectangle (start {-w} {h}) (end {w} {-h}) (stroke (width 0.254) (type default)) (fill (type background))))'
     +f'(symbol "{n}_1_1" '+' '.join(pins)+'))')
S=[]
for n,d in (('TPS259571','12V eFuse, 0.5-4A, auto-retry, no OV clamp'),('TPS259531','5V eFuse, 0.5-4A, auto-retry, 5.7V output clamp')):
    S.append(sym(n,'U',10.16,7.62,[pin('power_in',-12.7,5.08,0,'IN',3),pin('passive',-12.7,5.08,0,'IN',4,True),
     pin('input',-12.7,0,0,'EN_UVLO',2),pin('passive',-12.7,-5.08,0,'dVdt',1),pin('power_out',12.7,5.08,180,'OUT',5),
     pin('passive',12.7,0,180,'ILM',7),pin('open_collector',12.7,-5.08,180,'~{FLT}',6),pin('power_in',0,-10.16,90,'GND',8),pin('passive',0,-10.16,90,'GND',9,True)],d,'https://www.ti.com/lit/ds/symlink/tps2595.pdf'))
S.append(sym('TPS56637','U',10.16,10.16,[pin('power_in',-12.7,7.62,0,'VIN',8),pin('input',-12.7,2.54,0,'EN',1),pin('input',-12.7,-2.54,0,'MODE',10),pin('no_connect',-12.7,-7.62,0,'NC',5),
     pin('passive',12.7,7.62,180,'BOOT',7),pin('power_out',12.7,2.54,180,'SW',6),pin('input',12.7,-2.54,180,'FB',2),pin('open_collector',12.7,-7.62,180,'PG',4),
     pin('power_in',-2.54,-12.7,90,'AGND',3),pin('power_in',2.54,-12.7,90,'PGND',9)],'4.5-28V in, 6A synchronous buck, 500kHz','https://www.ti.com/lit/ds/symlink/tps56637.pdf'))
S.append(sym('FUSE_ATO','F',5.08,2.54,[pin('passive',-7.62,0,0,'A',1),pin('passive',-7.62,0,0,'A',2,True),pin('passive',7.62,0,180,'B',3),pin('passive',7.62,0,180,'B',4,True)],'ATO blade fuse holder XF-507P',''))
S.append(sym('TPS259824O','U',12.7,12.7,[pin('power_in',-15.24,10.16,0,'IN',1)]+[pin('passive',-15.24,10.16,0,'IN',n,True) for n in (2,3,16,25)]
     +[pin('input',-15.24,5.08,0,'EN_UVLO',6),pin('passive',-15.24,0,0,'dVdt',15),pin('passive',-15.24,-5.08,0,'ITIMER',7),pin('passive',-15.24,-10.16,0,'RETRY_DLY',10),
     pin('power_out',15.24,10.16,180,'OUT',17)]+[pin('passive',15.24,10.16,180,'OUT',n,True) for n in range(18,25)]
     +[pin('open_collector',15.24,5.08,180,'PG',13),pin('passive',15.24,0,180,'ILIM',8),pin('passive',15.24,-5.08,180,'IMON',9),
     pin('passive',5.08,-15.24,90,'NRETRY',11),pin('power_in',0,-15.24,90,'GND',4)]+[pin('passive',0,-15.24,90,'GND',n,True) for n in (5,14,26)]+[pin('input',10.16,-15.24,90,'LDSTRT',12)],
     '2.7-24V 15A hot-swap eFuse, 30V abs max, 16.9V OVLO, circuit breaker','https://www.ti.com/lit/ds/symlink/tps25982.pdf'))
S.append(sym('LM74700','U',10.16,7.62,[pin('passive',-12.7,5.08,0,'ANODE',6),pin('input',-12.7,0,0,'EN',3),pin('passive',-12.7,-5.08,0,'VCAP',1),
     pin('output',0,10.16,270,'GATE',5),pin('input',12.7,5.08,180,'CATHODE',4),pin('power_in',0,-10.16,90,'GND',2)],'Ideal diode controller, 3.2-65V, reverse polarity + reverse current blocking','https://www.ti.com/lit/ds/symlink/lm74700-q1.pdf'))
old={s[1]:s for s in kids(parse(open(OLD+'pdb.kicad_sym',encoding='utf8').read()),'symbol')}
for n in ('TYPE-C16PIN2MD','CH334R'): S.append(dump(old[n]).replace('"pdb:','"sigbd:'))
open(H+'/lib/sigbd.kicad_sym','w',encoding='utf8').write('(kicad_symbol_lib (version 20241209) (generator "mklib") (generator_version "9.0")\n'+'\n'.join(S)+'\n)\n')
# ---- 封裝
for f in ('USB-C-SMD_TYPE-C-16PIN-2MD-073','QSOP-16_L4.9-W3.9-P0.64-LS6.0-BL'):
    t=open(OLD+f'pdb.pretty/{f}.kicad_mod',encoding='utf8').read()
    t=re.sub(r'\(model "?[^"\n]*[/\\]([^/\\"\n]+)\.wrl"?',r'(model "${KIPRJMOD}/lib/3d/\1.step"',t); open(H+f'/lib/sigbd.pretty/{f}.kicad_mod','w',encoding='utf8').write(t)
t=open(E2K+'CONN-TH_XF-507P.kicad_mod',encoding='utf8').read()
t=re.sub(r'\(model "[^"]*/([^/"]+)\.wrl"',r'(model "${KIPRJMOD}/lib/3d/\1.step"',t); open(H+'/lib/sigbd.pretty/CONN-TH_XF-507P.kicad_mod','w',encoding='utf8').write(t)
# TPS56637: 依 TI RPA0010A 建議焊墊 (4224047/A)
P=[(i+1,-1.4,-.75+.5*i,.6,.25) for i in range(4)]+[(10,-.93,-1.4,.25,.6),(5,-.93,1.4,.25,.6),(9,-.21,-.65,.4,2.1),(8,.95,-.65,.4,2.1),(6,.37,.85,.25,1.7),(7,.87,1.4,.25,.6)]+[(8,1.42,y,.56,.25) for y in (-.75,-.25,.25)]
L=lambda a,b,c,d,l,w:f'(fp_line (start {a} {b}) (end {c} {d}) (stroke (width {w}) (type solid)) (layer "{l}"))'
box=lambda r,l,w:''.join(L(*q,l,w) for q in ((-r,-r,r,-r),(r,-r,r,r),(r,r,-r,r),(-r,r,-r,-r)))
open(H+'/lib/sigbd.pretty/TI_RPA0010A_VQFN-HR-10_3x3mm.kicad_mod','w',encoding='utf8').write('(footprint "TI_RPA0010A_VQFN-HR-10_3x3mm" (version 20241229) (generator "mklib") (layer "F.Cu") (attr smd) (property "Reference" "REF**" (at 0 -2.9 0) (layer "F.SilkS") (effects (font (size 1 1) (thickness 0.15)))) (property "Value" "TPS56637" (at 0 3 0) (layer "F.Fab") (effects (font (size 1 1) (thickness 0.15))))'
 +box(1.5,'F.Fab',.1)+box(2.0,'F.CrtYd',.05)+L(-1.6,1.95,-1.3,1.95,'F.SilkS',.12)+L(1.3,1.95,1.6,1.95,'F.SilkS',.12)+'(fp_circle (center -2.15 -0.95) (end -2.05 -0.95) (stroke (width 0.2) (type solid)) (fill yes) (layer "F.SilkS"))'
 +''.join(f'(pad "{n}" smd roundrect (at {x} {y:.3f}) (size {w} {h}) (layers "F.Cu" "F.Mask" "F.Paste") (roundrect_rratio 0.2))' for n,x,y,w,h in P)
 +'(model "${KIPRJMOD}/lib/3d/VQFN-HR-10_L3.0-W3.0_RPA.step" (offset (xyz 0 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0))))')
# TPS25982: 依 TI RGE0024M 建議焊墊 (4223975/B)，兩塊散熱墊 25=IN 26=GND
G=[(i+1,-1.9125,-1.25+.5*i,.575,.24) for i in range(6)]+[(i+7,-1.25+.5*i,1.9125,.24,.575) for i in range(6)]+[(i+13,1.9125,1.25-.5*i,.575,.24) for i in range(6)]+[(i+19,1.25-.5*i,-1.9125,.24,.575) for i in range(6)]+[(25,0,-.625,2.7,1.45),(26,0,.925,2.7,.85)]
open(H+'/lib/sigbd.pretty/TI_RGE0024M_VQFN-24_4x4mm_2EP.kicad_mod','w',encoding='utf8').write('(footprint "TI_RGE0024M_VQFN-24_4x4mm_2EP" (version 20241229) (generator "mklib") (layer "F.Cu") (attr smd) (property "Reference" "REF**" (at 0 -3.2 0) (layer "F.SilkS") (effects (font (size 1 1) (thickness 0.15)))) (property "Value" "TPS259824O" (at 0 3.3 0) (layer "F.Fab") (effects (font (size 1 1) (thickness 0.15))))'
 +box(2.0,'F.Fab',.1)+box(2.45,'F.CrtYd',.05)+''.join(L(a*2.11,c*2.11,a*2.11,c*1.6,'F.SilkS',.12)+L(a*2.11,c*2.11,a*1.6,c*2.11,'F.SilkS',.12) for a,c in((1,-1),(1,1),(-1,1)))+'(fp_circle (center -2.6 -1.6) (end -2.5 -1.6) (stroke (width 0.2) (type solid)) (fill yes) (layer "F.SilkS"))'
 +''.join(f'(pad "{n}" smd roundrect (at {x} {y:.4f}) (size {w} {h}) (layers "F.Cu" "F.Mask"{"" if n>24 else chr(32)+chr(34)+"F.Paste"+chr(34)}) (roundrect_rratio 0.1))' for n,x,y,w,h in G)
 +''.join(f'(pad "" smd roundrect (at {x} {y}) (size {w} {h}) (layers "F.Paste") (roundrect_rratio 0.1))' for x,y,w,h in [(sx*.68,-.625,1.15,1.2) for sx in(-1,1)]+[(sx*.68,.925,1.15,.7) for sx in(-1,1)])
 +''.join(f'(pad "{n}" thru_hole circle (at {x} {y}) (size 0.5 0.5) (drill 0.3) (layers "*.Cu") (remove_unused_layers no))' for n,y in((25,-1.1),(25,-.15),(26,.925)) for x in(-1.1,0,1.1))
 +'(model "${KICAD10_3DMODEL_DIR}/Package_DFN_QFN.3dshapes/QFN-24-1EP_4x4mm_P0.5mm_EP2.6x2.6mm.step" (offset (xyz 0 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0))))')
open(H+'/fp-lib-table','w').write('(fp_lib_table (version 7) (lib (name "sigbd")(type "KiCad")(uri "${KIPRJMOD}/lib/sigbd.pretty")(options "")(descr "")))\n')
open(H+'/sym-lib-table','w').write('(sym_lib_table (version 7) (lib (name "sigbd")(type "KiCad")(uri "${KIPRJMOD}/lib/sigbd.kicad_sym")(options "")(descr "")))\n')
