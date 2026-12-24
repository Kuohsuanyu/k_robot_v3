from engine import *
R6='Resistor_SMD:R_0603_1608Metric'; C6='Capacitor_SMD:C_0603_1608Metric'; C8='Capacitor_SMD:C_0805_2012Metric'; C12='Capacitor_SMD:C_1206_3216Metric'; LD='LED_SMD:LED_0603_1608Metric'
RL={'100R':'C22775','120':('C17909','Resistor_SMD:R_1206_3216Metric'),'510':'C23193','1k':'C21190','4.7k':'C23162','5.1k':'C23186','10k':'C25804','13k':'C22797','15k':'C22809','20k':'C4184','33k':'C4216','39k':'C23153','73.2k':'C14890','100k':'C25803','150k':'C22807'}
CL={'10nF':('C57112',C6),'4.7nF':('C53987',C6),'4.7uF 0805':('C1779',C8),'15pF':('C1644',C6),'100pF':('C14858',C6),'22nF':('C21122',C6),'100nF':('C14663',C6),'220nF':('C21120',C6),'1uF':('C15849',C6),'4.7uF':('C19666',C6),'10uF':('C15850',C8),'10uF 50V':('C13585',C12),'22uF 25V':('C12891',C12)}
def R(s,ref,v,x,y,rot=0,**k):
    l=RL[v]; l,f=(l if isinstance(l,tuple) else (l,R6))
    if rot in(90,270): k={**dict(rp=(0,-2.54),vp=(0,2.54),just='c'),**k}
    return s.part(ref,'Device','R',v,x,y,rot,fp=f,lcsc=l,**k)
def C(s,ref,v,x,y,rot=0,**k):
    l,f=CL[v]
    if rot in(90,270): k={**dict(rp=(0,-3.0),vp=(0,3.0),just='c'),**k}
    return s.part(ref,'Device','C',v,x,y,rot,fp=f,lcsc=l,**k)
def LED(s,ref,v,x,y,rot,red=False,**k):
    if rot in(0,180): k={**dict(rp=(0,-2.9),vp=(0,2.9),just='c'),**k}
    if rot==90: k={**dict(just='right'),**k}
    return s.part(ref,'Device','LED',v,x,y,rot,fp=LD,lcsc='C2286' if red else 'C2290',**k)
def gndcap(s,ref,v,x,y,top=None):      # 上端接 y 這條線, 下端接地
    p=C(s,ref,v,x,y+3.81); s.gnd(p[2]); return p

# ───────────────────────── 電子保險絲 (eFuse) 模板 ─────────────────────────
def efuse(s,cx,y,B,rail,chip,lcsc,ilm,amp,uvb,ledr,conn,netout,title,note):
    cy=y+5.08; X=lambda d:round(cx+d,2)
    s.box(X(-62),y-19,X(86),y+30,title)
    s.text(note,X(-60),y-12.7,1.5,'90 90 90')
    U=s.part(f'U{B}','sigbd',chip,chip,cx,cy,fp='Package_SON:Texas_DSG0008A_WSON-8-1EP_2x2mm_P0.5mm_EP0.9x1.6mm_ThermalVias',lcsc=lcsc,rp=(-10.16,-11.4),vp=(-10.16,-8.9))
    s.pw(rail,(X(-50.8),y)); s.w((X(-50.8),y),U[3])
    gndcap(s,f'C{B}','1uF',X(-45.72),y)
    a=R(s,f'R{B}','100k',X(-31.75),y+3.81); b=R(s,f'R{B+1}',uvb,X(-31.75),y+11.43); s.gnd(b[2])
    s.w(a[2],(X(-20.32),y+7.62),(X(-20.32),cy),U[2])
    if rail=='+12V': s.w((X(-22.86),y+7.62),(X(-22.86),y+10.16)); s.lab('PWR_OK',(X(-22.86),y+10.16),(0,1),True)
    d=C(s,f'C{B+1}','22nF',X(-17.78),y+13.97,rp=(1.6,1.6),vp=(1.6,3.9)); s.w(U[1],(X(-17.78),y+10.16)); s.gnd(d[2])
    s.gnd(U[8])
    out=X(12.7); s.w(U[5],(X(59.69),y)); s.lab(netout,(X(17.78),y),(1,0))
    r=R(s,f'R{B+2}',ilm,X(17.78),cy+3.81); s.w(U[7],r[1]); s.gnd(r[2])
    D=s.part(f'D{B}','Device','D_Schottky','SS34',X(33.02),y+3.81,270,fp='Diode_SMD:D_SMA',lcsc='C8678',rp=(2.54,-1.27),vp=(2.54,1.27)); s.gnd(D[2])
    gndcap(s,f'C{B+2}','10uF 50V',X(43.18),y)
    q=R(s,f'R{B+3}',ledr,X(58.42),y+3.81); e=LED(s,f'D{B+1}','白 ON',X(58.42),y+11.43,90); s.gnd(e[1])
    f=U[6]; s.w(f,(X(13.97),f[1]),(X(13.97),y+20.32),(X(24.13),y+20.32))
    g=LED(s,f'D{B+2}','紅 FAULT',X(27.94),y+20.32,0,red=True); h=R(s,f'R{B+4}','1k',X(38.1),y+20.32,90); s.w(g[2],h[1]); s.w(h[2],(X(45.72),y+20.32)); s.pw('+5V',(X(45.72),y+20.32))
    fpn,lc=(('KF128-5.08-2P','C474952') if conn=='TB5.08' else ('KF128L-3.81-2P','C474932'))   # 綠色螺絲端子座，1 腳 = 正極
    if 1:
        j=s.part(f'J{B}','Connector_Generic','Conn_01x02',f'端子 {amp}',X(76.2),y,fp='sigbd:TB_'+fpn,lcsc=lc,rp=(-1.27,-6.4),vp=(-1.27,-4.2)); P,N=j[1],j[2]
    s.w((X(59.69),y),P); s.w(N,(N[0],N[1]+5.08)); s.gnd((N[0],N[1]+5.08))

# ───────────────────────── 1. 12V 輸入 + 12V 分流 ─────────────────────────
s=Sheet('power_12v','1. 12V 輸入保護 + 4 路 12V 輸出','User" 350 265 "'); y=58.42
s.box(20,20,330,100,'1. 12V 輸入保護：保險絲 → 防反接 → 突波吸收 → 熱插拔開關 → 儲能電容','170 60 0')
s.text('F2：總保險絲。整塊板短路時燒斷，保護電線。\nQ1 + U301：理想二極體。只准電流往前走：正負接反或電要倒流時，不到 1 微秒就關斷。\nD301：突波吸收 (TVS)。電壓衝太高時瞬間導通，最壞壓在 24.4V (U300 耐 30V)。\nU300：熱插拔開關。約 26 ms 慢慢充飽大電容、總限流約 14.7A、超過約 16.9V 切斷。\nPWR_OK：U300 完全打開後才放行，後面的 12V 與 5V 才啟動。',190,28,1.7,'90 90 90')
j=s.part('J2','Connector_Generic','Conn_01x02','端子 12V IN',35.56,y-2.54,mir='y',fp='sigbd:TB_KF950-9.5-2P',lcsc='C475106',rp=(-8,-9.6),vp=(-8,-7.2),just='right')
# 1 腳 (+) 在 y-2.54, 2 腳 (−) 在 y
yv=j[1][1]; s.w(j[2],(45.72,j[2][1]),(45.72,j[2][1]+5.08)); s.gnd((45.72,j[2][1]+5.08))
F=s.part('F2','sigbd','FUSE_ATO','ATO 15A',63.5,yv,fp='sigbd:CONN-TH_XF-507P',lcsc='C668119',rp=(-5.08,-6.3),vp=(-5.08,-4.0)); s.w(j[1],F[1]); s.lab('VIN_RAW',(43.18,yv),(1,0))
qx=104.14; Q1=s.part('Q1','Transistor_FET','Q_NMOS_GDS','IRLR3636',qx,yv+2.54,90,mir='y',fp='Package_TO_SOT_SMD:TO-252-2',lcsc='C67279',rp=(0,-9),vp=(0,-6.6),just='c')
s.w(F[3],Q1[3]); s.lab('12V_FUSED',(73.66,yv),(1,0))
c2=yv+20.32; U=s.part('U301','sigbd','LM74700','LM74700',qx,c2,fp='Package_TO_SOT_SMD:SOT-23-6',lcsc='C2941042',rp=(2.54,-10.6),vp=(2.54,-8.6)); s.w(Q1[1],U[5]); s.gnd(U[2])
bx=qx-17.78; s.w((bx,yv),(bx,c2)); s.w(U[6],(bx,U[6][1])); s.w(U[3],(bx,c2)); c=C(s,'C308','220nF',bx,c2+3.81,rp=(-9.5,-1.27),vp=(-9.5,1.27)); s.w(c[2],(U[1][0],c[2][1]),U[1])
gndcap(s,'C309','100nF',qx-27.94,yv); s.w(U[4],(qx+15.24,U[4][1]),(qx+15.24,yv))
end=qx+198.12; ux=qx+101.6; s.w(Q1[2],(ux-15.24,yv)); s.lab('12V_PROT',(qx+31.75,yv),(1,0))
t=s.part('D301','Device','D_Zener','SMCJ15A',qx+27.94,yv+3.81,270,fp='Diode_SMD:D_SMC',lcsc='C310016'); s.gnd(t[2])
gndcap(s,'C303','1uF',qx+43.18,yv)
U=s.part('U300','sigbd','TPS259824O','TPS259824O',ux,yv+10.16,fp='sigbd:TI_RGE0024M_VQFN-24_4x4mm_2EP',lcsc='C2155759',rp=(-12.7,-16.6),vp=(-12.7,-14.2))
D=s.part('D303','Device','D_Schottky','SS34',ux,yv-10.16,0,fp='Diode_SMD:D_SMA',lcsc='C8678',rp=(7.62,-1.5),vp=(7.62,1.5)); s.w(D[1],(ux-20.32,yv-10.16),(ux-20.32,yv)); s.w(D[2],(ux+20.32,yv-10.16),(ux+20.32,yv))
a=R(s,'R302','100k',qx+53.34,yv+3.81); b=R(s,'R303','15k',qx+53.34,yv+11.43); s.gnd(b[2]); s.w(a[2],(qx+60.96,yv+7.62),(qx+60.96,yv+5.08),U[6])
for ref,v,x,p in (('C304','10nF',qx+63.5,15),('C305','4.7nF',qx+72.39,7),('C306','4.7nF',qx+81.28,10)):
    s.w(U[p],(x,U[p][1])); gndcap(s,ref,v,x,U[p][1])
s.nc(U,11); s.gnd(U[4]); s.gnd(U[12])
s.w(U[17],(end,yv)); s.w(U[13],(ux+20.32,U[13][1])); s.lab('PWR_OK',(ux+20.32,U[13][1]),(1,0),True)
for ref,v,x,p in (('R305','510',ux+20.32,9),('R304','100R',ux+30.48,8)):
    s.w(U[p],(x,U[p][1])); r=R(s,ref,v,x,U[p][1]+3.81); s.gnd(r[2])
for k,(ref) in enumerate(('C300','C301')):
    c=s.part(ref,'Device','C_Polarized','470uF 25V',end-48.26+k*17.78,yv+3.81,fp='Capacitor_SMD:CP_Elec_10x10.5',lcsc='C3445246'); s.gnd(c[2])
gndcap(s,'C302','10uF 50V',end-13.97,yv)
s.pw('+12V',(end,yv)); s.flag((qx+20.32,yv))
rl=R(s,'R301','4.7k',end,yv+3.81); l=LED(s,'D302','白 12V',end,yv+11.43,90); s.gnd(l[1])
s.gnd((320.04,88.9)); s.flag((320.04,88.9))
N12=[('1 (Jetson 專用)','3.96A',"510"),('2','2.04A','1k'),('3','2.04A','1k'),('4','2.04A','1k')]
for k,(nm,a,ri) in enumerate(N12):
    efuse(s,88.9+(k%2)*160.02,134.62+(k//2)*58.42,401+10*k-1+0,'+12V','TPS259571','C471038',ri,a,'15k','4.7k','TB5.08',f'12V_OUT{k+1}',f'12V 輸出 {nm}：上限 {a}',
      'U：電子保險絲。超過上限就限流、過熱自動斷開再重試；R 分壓決定低於約 9V 不開；22nF 讓電壓慢慢升上來。')
S1=s
# ───────────────────────── 2. 5V / 3.3V ─────────────────────────
s=Sheet('power_5v','2. 12V 降壓 5V 6A + 4 路 5V 輸出 + 3.3V','User" 490 270 "'); y=50.8; cx=110; cy=y+7.62; X=lambda d:round(cx+d,2)
cx=109.22
s.box(20,20,300,100,'1. 降壓：12V → 5V，最大 6A (TPS56637，照 TI 官方參考電路)','170 60 0')
s.text('U600 每秒開關 50 萬次，把 12V 切成一段一段；\nL600 電感和輸出電容把它「抹平」成 5V。\nR602/R603 把 5V 縮成 0.6V 回報給晶片：\n0.6 × (1 + 73.2k/10k) = 4.99V',222,28,1.7,'90 90 90')
U=s.part('U600','sigbd','TPS56637','TPS56637',cx,cy,fp='sigbd:TI_RPA0010A_VQFN-HR-10_3x3mm',lcsc='C841386',rp=(-10.16,-14),vp=(-10.16,-11.6))
s.pw('+12V',(X(-76.2),y)); s.w((X(-76.2),y),U[8])
gndcap(s,'C600','10uF 50V',X(-71.12),y); gndcap(s,'C601','10uF 50V',X(-55.88),y); gndcap(s,'C602','100nF',X(-43.18),y)
s.w(U[1],(X(-20.32),U[1][1])); s.lab('PWR_OK',(X(-20.32),U[1][1]),(-1,0),True)   # 等 U300 就緒才啟動
s.nc(U,5,10,4); s.gnd(U[3]); s.gnd(U[9])
cb=C(s,'C603','100nF',X(22.86),y+3.81); s.w(U[7],cb[1]); yo=y+7.62
s.w(U[6],(X(17.78),y+5.08),(X(17.78),yo),(X(31.75),yo)); s.lab('SW',(X(25.4),yo),(1,0))
L=s.part('L600','Device','L','3.3uH 11A',X(35.56),yo,90,fp='Inductor_SMD:L_Sunlord_MWSA1004S',lcsc='C408483',rp=(0,2.2),vp=(0,4.4),just='c')
s.w(L[2],(X(104.14),yo)); fb=yo+15.24
r1=R(s,'R602','73.2k',X(60.96),yo+7.62); s.w((X(60.96),yo),r1[1]); s.w(r1[2],(X(60.96),fb)); r2_=R(s,'R603','10k',X(60.96),fb+3.81); s.gnd(r2_[2])
r8=R(s,'R604','20k',X(48.26),yo+3.81); c9=C(s,'C604','100pF',X(48.26),yo+11.43)
s.w(U[2],(X(17.78),U[2][1]),(X(17.78),fb),(X(60.96),fb)); s.lab('FB_5V',(X(25.4),fb),(1,0))
for k in range(3): gndcap(s,f'C{605+k}','22uF 25V',X(71.12+k*13.97),yo)
s.pw('+5V',(X(104.14),yo)); s.flag((X(93.98),yo)); rl=R(s,'R605','1k',X(111.76),yo+3.81) ; s.w((X(104.14),yo),rl[1]); l=LED(s,'D600','白 5V',X(111.76),yo+11.43,90); s.gnd(l[1])
s.box(310,20,470,100,'2. 感測器用 3.3V (最大約 0.3A)','170 60 0')
s.text('AP2112K 是線性穩壓器：乾淨、簡單，但多的電壓會變成熱，所以只給小電流的感測器。',313,28,1.6,'90 90 90')
U=s.part('U601','Regulator_Linear','AP2112K-3.3','AP2112K-3.3',381,58.42,fp='Package_TO_SOT_SMD:SOT-23-5',lcsc='C22365427',rp=(-5.08,-8.5),vp=(-5.08,-6.3))
yy=U[1][1]; s.pw('+5V',(345.44,yy)); s.w((345.44,yy),U[1]); s.w(U[3],(370.84,U[3][1]),(370.84,yy)); gndcap(s,'C608','1uF',355.6,yy); s.gnd(U[2]); 
s.w(U[5],(430.53,yy)); gndcap(s,'C609','10uF',401.32,yy); s.lab('3V3_OUT',(406.4,yy),(1,0))
j=s.part('J600','Connector_Generic','Conn_01x03','端子 3.3V',435.61,yy+2.54,fp='sigbd:TB_KF128L-3.81-3P',lcsc='C474933',rp=(-1.27,-7.6),vp=(-1.27,-5.2)); s.w((430.53,yy),j[1])
s.w(j[2],j[3]); s.w(j[3],(j[3][0],j[3][1]+5.08)); s.gnd((j[3][0],j[3][1]+5.08))
for k in range(4):
    efuse(s,88.9+(k%2)*160.02,134.62+(k//2)*58.42,501+10*k-1,'+5V','TPS259531','C2155674','1k','2.04A','39k','1k','TB3.81',f'5V_OUT{k+1}',f'5V 輸出 {k+1}：上限 2.04A',
      'U：電子保險絲 (5V 版)。多一個功能：5V 線路失控升高時，輸出最多約 5.7V，保護後面的感測器。四路合計不要超過 5A。')
S2=s
# ───────────────────────── 3. USB Hub ─────────────────────────
s=Sheet('usb_hub','3. USB-C 輸入 + Hub (一條 USB 線帶 4 路 CAN)')
s.box(15,20,185,150,'1. USB-C 接頭 + 靜電保護'); s.box(192,20,405,150,'2. USB Hub：1 分 2，兩顆 MCU 各接一個埠'); s.box(15,157,240,250,'3. 3.3V 穩壓：給 MCU / Hub / 收發器')
s.text('R1/R2 (5.1k)：告訴 Jetson「我是裝置，請給我 5V」。\nU1：吸收插拔時手上的靜電。\nF1：自恢復保險絲，板子短路時保護 Jetson 的 USB 埠。',18,28,1.6,'90 90 90')
s.text('CH334R 支援 MTT：每個下游埠有自己的轉換器，\n兩顆 MCU 不用互相排隊，這是避免阻塞的關鍵之一。',195,28,1.6,'90 90 90')
s.text('CAN 這半邊由 USB 供電：12V 沒接也能插電腦測試、燒韌體。',18,165,1.6,'90 90 90')
J=s.part('J1','sigbd','TYPE-C16PIN2MD','USB-C',50.8,88.9,mir='y',fp='sigbd:USB-C-SMD_TYPE-C-16PIN-2MD-073',lcsc='C2765186',rp=(-6,-19),vp=(-6,-16.7))
for p,n in (('A4B9','VBUS_USB'),('B4A9','VBUS_USB'),('A5','USB_CC1'),('B5','USB_CC2'),('A6','USB_P'),('B6','USB_P'),('A7','USB_N'),('B7','USB_N'),('A1B12','GND'),('B1A12','GND'),('13','GND'),('14','GND')): s.stub(J,p,n) if n!='GND' else s.gnd(s_w) if False else (s.stub(J,p,'GND') )
s.nc(J,'A8','B8')
for k,(r,n) in enumerate((('R1','USB_CC1'),('R2','USB_CC2'))):
    p=R(s,r,'5.1k',91.44+k*15.24,96.52); s.stub(p,1,n); s.gnd(p[2])
U=s.part('U1','Power_Protection','USBLC6-2SC6','SRV05-4',139.7,93.98,fp='Package_TO_SOT_SMD:SOT-23-6',lcsc='C7420376',rp=(5.08,6.5),vp=(5.08,8.8))
for p,n in ((1,'USB_N'),(6,'USB_N'),(3,'USB_P'),(4,'USB_P'),(5,'VBUS_USB')): s.stub(U,p,n)
s.gnd(U[2])
f=s.part('F1','Device','Polyfuse','0.5A',91.44,60.96,90,fp='Fuse:Fuse_1206_3216Metric',lcsc='C720075',rp=(0,-4),vp=(0,3.6),just='c'); s.stub(f,1,'VBUS_USB'); s.w(f[2],(127,60.96)); s.flag((81.28,60.96)) if False else None
gndcap(s,'C1','4.7uF 0805',106.68,60.96); s.lab('+5V_USB',(127,60.96),(1,0),True); s.flag((116.84,60.96))
s.w((f[1][0]-2.54,60.96),(f[1][0]-15.24,60.96)); s.flag((f[1][0]-15.24,60.96))
U=s.part('U2','sigbd','CH334R','CH334R',279.4,88.9,fp='sigbd:QSOP-16_L4.9-W3.9-P0.64-LS6.0-BL',lcsc='C4154405',rp=(-12.7,-15),vp=(-12.7,-12.7))
s.nc(U,1,2,3,4,9)
for p,n in ((5,'USB_DS2_N'),(6,'USB_DS2_P'),(7,'USB_DS1_N'),(8,'USB_DS1_P')): s.stub(U,p,n,5.08,True)
for p,n in ((10,'USB_N'),(11,'USB_P'),(13,'HUB_VDD33'),(14,'GND'),(15,'HUB_XO'),(16,'HUB_XI')): s.stub(U,p,n)
s.stub(U,12,'+5V_USB',2.54,True)
Y=s.part('Y1','Device','Crystal_GND24','12MHz',320.04,60.96,fp='Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm',lcsc='C9002',rp=(0,-6.6),vp=(0,-4.3),just='c'); s.stub(Y,1,'HUB_XI'); s.stub(Y,3,'HUB_XO'); s.gnd(Y[2])
c=C(s,'C2','1uF',337.82,95.25); s.stub(c,1,'+5V_USB',2.54,True); s.gnd(c[2])
c=C(s,'C3','100nF',355.6,95.25); s.w(c[1],(355.6,88.9),(373.38,88.9),(373.38,91.44)); s.lab('HUB_VDD33',(358.14,88.9),(1,0)); s.gnd(c[2]); c=C(s,'C4','10uF',373.38,95.25); s.gnd(c[2])
yy=200.66; U=s.part('U3','Regulator_Linear','AP2112K-3.3','AP2112K-3.3',91.44,yy+2.54,fp='Package_TO_SOT_SMD:SOT-23-5',lcsc='C22365427',rp=(-5.08,-8.5),vp=(-5.08,-6.3))
s.lab('+5V_USB',(50.8,yy),(-1,0),True); s.w((50.8,yy),U[1]); s.w(U[3],(81.28,U[3][1]),(81.28,yy)); gndcap(s,'C5','1uF',63.5,yy); s.gnd(U[2]); s.w(U[5],(142.24,yy)); gndcap(s,'C6','10uF',116.84,yy); s.pw('+3V3',(142.24,yy))
r=R(s,'R3','1k',142.24,yy+3.81); l=LED(s,'D1','白 USB',142.24,yy+11.43,90); s.gnd(l[1])
S3=s
# ───────────────────────── 4/5. MCU + 2 路 CAN ─────────────────────────
def can(name,title,m,ch,ds):
    s=Sheet(name,title); b=100+10*(m-1); M=f'MCU{m}_'
    s.box(15,20,172,272,f'1. MCU {m}：USB ↔ CAN 轉換 (STM32G0B1，內建 2 個 CAN FD 控制器)')
    U=s.part(f'U{9+m}','MCU_ST_STM32G0','STM32G0B1CBTx','STM32G0B1CCT6',86.36,116.84,fp='Package_QFP:LQFP-48_7x7mm_P0.5mm',lcsc='C5270241',rp=(-25.4,-46.5),vp=(5.08,-46.5))
    c1,c2=ch
    N={5:'+3V3',8:M+'OSC_IN',9:M+'OSC_OUT',10:M+'NRST',38:f'CH{c1}_RX',39:f'CH{c1}_TX',14:M+'LED_RX',15:M+'LED_TX',35:M+'SWDIO',36:M+'SWCLK',37:f'CH{c1}_S',19:f'CH{c2}_RX',20:f'CH{c2}_TX',21:f'CH{c2}_S'}
    for p,n in N.items():
        if n[0]=='+':
            q=U[p]; s.w(q,(q[0]-5.08,q[1])); s.pw('+3V3',(q[0]-5.08,q[1]))
        else: s.stub(U,p,n)
    s.stub(U,33,f'USB_DS{ds}_N',2.54,True); s.stub(U,34,f'USB_DS{ds}_P',2.54,True)
    s.w(U[4],(U[4][0],U[4][1]-2.54),(U[6][0],U[4][1]-2.54),U[6]); s.pw('+3V3',(U[4][0],U[4][1]-2.54)); s.gnd(U[7])
    s.nc(U,*[p for p in range(1,49) if p not in N and p not in(4,6,7,33,34)])
    y=45.72; s.pw('+3V3',(25.4,y)); s.w((25.4,y),(66.04,y))
    for k,(o,v) in enumerate(((3,'100nF'),(4,'4.7uF'),(5,'100nF'))): gndcap(s,f'C{b+o}' if v!='4.7uF' else f'C{b+3}' ,v,35.56+k*15.24,y) if False else None
    for k,(ref,v) in enumerate(((f'C{b+2}','100nF'),(f'C{b+3}','4.7uF'),(f'C{b+4}','100nF'))): gndcap(s,ref,v,35.56+k*15.24,y)
    y=195.58
    Y=s.part(f'Y{9+m}','Device','Crystal_GND24','8MHz',45.72,y,fp='Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm',lcsc='C2682775',rp=(0,-6.6),vp=(0,-4.3),just='c'); s.gnd(Y[2])
    s.w(Y[1],(33.02,y)); s.w(Y[3],(58.42,y)); a=C(s,f'C{b}','15pF',33.02,y+3.81); s.gnd(a[2]); a=C(s,f'C{b+1}','15pF',58.42,y+3.81); s.gnd(a[2])
    s.w((33.02,y),(33.02,y-5.08)); s.lab(M+'OSC_IN',(33.02,y-5.08),(0,-1)); s.w((58.42,y),(58.42,y-5.08)); s.lab(M+'OSC_OUT',(58.42,y-5.08),(0,-1))
    c=C(s,f'C{b+5}','100nF',83.82,y+3.81); s.stub(c,1,M+'NRST'); s.gnd(c[2])
    for k,(r,l,col,n) in enumerate(((f'R{b}',f'D{b}',False,'LED_RX'),(f'R{b+1}',f'D{b+1}',True,'LED_TX'))):
        x=109.22+k*25.4; q=R(s,r,'1k',x,y-3.81); s.pw('+3V3',q[1]); e=LED(s,l,'紅 TX' if col else '白 RX',x,y+3.81,90,red=col); s.stub(e,1,M+n)
    y=236.22; j=s.part(f'J{b}','Connector_Generic','Conn_01x05','SWD 燒錄',38.1,y,mir='y',fp='Connector_PinHeader_1.27mm:PinHeader_1x05_P1.27mm_Vertical',lcsc='C2935945',rp=(-3,-10),vp=(-3,-7.7))
    for p,n in ((1,'+3V3'),(2,M+'SWDIO'),(3,M+'SWCLK'),(4,M+'NRST'),(5,'GND')): s.stub(j,p,n)
    r=R(s,f'R{b+2}','1k',91.44,y,90); s.stub(r,1,M+'SWCLK'); w=s.part(f'SW{b}','Switch','SW_Push',f'BOOT{m}',111.76,y,fp='Button_Switch_SMD:SW_SPST_SKQG_WithoutStem',lcsc='C116647',rp=(0,-6.5),vp=(0,-4.2),just='c')
    s.w(r[2],w[1]); s.w(w[2],(124.46,y)); s.pw('+3V3',(124.46,y)); s.text('按住 BOOT 再插 USB → 進入燒錄模式 (DFU)。\n空白晶片第一次插上會自動進 DFU。',75,246,1.5,'90 90 90')
    for k,c in enumerate(ch):
        oy=20+k*128; i=c-1; ty=oy+63.96 if False else [83.82,210.82][k]
        s.box(178,oy,405,oy+122,f'2. CAN{c}：'+{1:'左腿 (髖/膝/輪)',2:'右腿 (髖/膝/輪)',3:'電池 BMS',4:'備用 / 擴充'}[c])
        s.text('U：收發器，把 MCU 的 0/1 換成雙絞線上的電壓差，抗雜訊。\nD：吸收線上的靜電與突波。\nJP+R 120Ω：終端電阻，板子在匯流排最末端才插跳線帽。',181,oy+8,1.6,'90 90 90')
        U=s.part(f'U{20+i}','Interface_CAN_LIN','TJA1051T-3','TJA1051T/3',238.76,ty,fp='Package_SO:SOIC-8_3.9x4.9mm_P1.27mm',lcsc='C38695',rp=(3,-11.5),vp=(3,-9.2))
        s.stub(U,1,f'CH{c}_TX'); s.stub(U,4,f'CH{c}_RX'); q=U[5]; s.w(q,(q[0]-15.24,q[1])); s.pw('+3V3',(q[0]-15.24,q[1])); s.gnd(U[2]); s.stub(U,3,'+5V_USB',2.54,True)
        q=U[8]; s.w(q,(q[0]-7.62,q[1]),(q[0]-7.62,q[1]+12.7)); s.lab(f'CH{c}_S',(q[0]-5.08,q[1]),(1,0)) if False else s.lab(f'CH{c}_S',(q[0]-7.62,q[1]+12.7),(0,1))
        r=R(s,f'R{200+2*i}','10k',201.93,ty+25.4); s.pw('+3V3',r[1]); s.stub(r,2,f'CH{c}_S')
        a=C(s,f'C{200+2*i}','100nF',190.5,ty+25.4) ; s.pw('+3V3',a[1]); s.gnd(a[2])
        a=C(s,f'C{201+2*i}','100nF',256.54,ty+25.4); s.stub(a,1,'+5V_USB',2.54,True); s.gnd(a[2])
        hy,ly=U[7][1],U[6][1]; jx=375.92
        jn=s.part(f'J{10+i}','Connector_Generic','Conn_01x03',f'端子 CAN{c}',jx,hy+2.54,fp='sigbd:TB_KF128L-3.81-3P',lcsc='C474933',rp=(-1.27,-7.6),vp=(-1.27,-5.3))
        s.w(U[7],jn[1]); x2=jn[2][0]-5.08; s.w(U[6],(x2,ly),(x2,jn[2][1]),jn[2]); s.lab(f'CH{c}_H',(259.08,hy),(1,0)); s.lab(f'CH{c}_L',(259.08,ly),(1,0))
        s.w(jn[3],(jn[3][0],jn[3][1]+7.62)); s.gnd((jn[3][0],jn[3][1]+7.62))
        d=s.part(f'D{200+i}','Power_Protection','NUP2105L','SM712',287.02,ly+12.7,fp='Package_TO_SOT_SMD:SOT-23',lcsc='C7420375',rp=(6.5,-1.27),vp=(6.5,1.27)); s.w(d[1],(d[1][0],hy)); s.w(d[2],(d[2][0],ly)); s.gnd(d[3])
        # 終端
        ry=hy-15.24; r=R(s,f'R{201+2*i}','120',317.5,ry,90); jp=s.part(f'JP{200+i}','Jumper','Jumper_2_Open',f'TERM{c}',332.74,ry,fp='Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical',lcsc='C492401',rp=(0,-5),vp=(0,3),just='c')
        s.w((307.34,hy),(307.34,ry),r[1]); s.w(r[2],jp[1]); s.w(jp[2],(345.44,ry),(345.44,ly))
        s.text(f'接頭腳位：1=CANH  2=CANL  3=GND',330,ty+28,1.6,'200 0 0')
    return s
S4=can('can_a','4. MCU 1：CAN1 左腿 + CAN2 右腿',1,(1,2),1); S5=can('can_b','5. MCU 2：CAN3 BMS + CAN4 備用',2,(3,4),2)
# ───────────────────────── 首頁 ─────────────────────────
s=Sheet(PROJ,'雙足輪式 訊號板 v1：總覽'); s.text('雙足輪式 v1 訊號板：4 路 CAN 轉 USB ＋ 12V / 5V / 3.3V 分電',20,20,4,'0 60 130',True)
s.text('閱讀方式：雙擊方塊進入該頁。同名的標籤代表同一條線。\n兩個半邊只共用 GND：左邊「電源」吃 12V，右邊「通訊」吃 USB 的 5V，互相不影響。',20,30,2)
sub=''
info=[(S1,30,60,'12V 進 → 保險絲/防反接\\n→ 4 路 12V (各自限流)'),(S2,30,130,'12V → 5V 6A\\n→ 4 路 5V + 1 路 3.3V'),(S3,170,60,'Jetson USB-C → Hub 1 分 2'),(S4,290,60,'CAN1 左腿、CAN2 右腿\\n1 Mbps'),(S5,290,130,'CAN3 BMS、CAN4 備用')]
for i,(q,x,y,t) in enumerate(info):
    sub+=f'(sheet (at {x} {y}) (size 85 40) (exclude_from_sim no) (in_bom yes) (on_board yes) (dnp no) (stroke (width 0.3) (type solid)) (fill (color 235 243 255 1)) (uuid "{uid("sheet-"+q.name)}") (property "Sheetname" "{q.title}" (at {x} {y-1.5} 0) (effects (font (size 1.8 1.8) (bold yes)) (justify left bottom))) (property "Sheetfile" "{q.name}.kicad_sch" (at {x} {y+41} 0) (effects (font (size 1.2 1.2)) (justify left top))) (instances (project "{PROJ}" (path "/{uid("root")}" (page "{i+2}")))))'
    s.text(t.replace('\\n','\n'),x+5,y+12,2.6)
for pts in (((72.5,100),(72.5,130)),((255,80),(290,80)),((272.5,80),(272.5,150)),((272.5,150),(290,150))): 
    s.items.append(f'(polyline (pts (xy {pts[0][0]} {pts[0][1]}) (xy {pts[1][0]} {pts[1][1]})) (stroke (width 0.6) (type solid) (color 0 90 160 1)) (uuid "{uid()}"))')
s.text('為什麼這樣可以避免阻塞？\n1. 左腿、右腿、BMS 各走各的 CAN，一路塞車或斷線不影響別路。\n2. 每顆 MCU 只管 2 路，硬體各有獨立的收發緩衝區。\n3. Hub 支援 MTT，兩顆 MCU 可同時跟 Jetson 傳資料。\n4. 估算：每腿 3 顆馬達、500 Hz 控制時，匯流排只用約 39%。',150,190,2.4)
for k in range(4): s.part(f'H{k+1}','Mechanical','MountingHole','M3',30+k*22,230,fp='MountingHole:MountingHole_3.2mm_M3_DIN965_Pad_TopBottom' if False else 'MountingHole:MountingHole_3.2mm_M3')
for q in (S1,S2,S3,S4,S5): q.write()
s.write(sub+f'(sheet_instances (path "/" (page "1")))')
import json
f=f'{H}/{PROJ}.kicad_pro'
if not os.path.exists(f): json.dump({"meta":{"filename":f"{PROJ}.kicad_pro","version":3}},open(f,'w'))
print('sheets',len(Sheet.REG))
