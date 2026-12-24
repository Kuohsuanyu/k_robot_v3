"""產生綠色螺絲端子座封裝。焊盤 / 外形取自 LCSC 該料號的官方封裝資料；原點 = 1 腳，+y = 朝板外。"""
import os,uuid
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PH='${KICAD10_3DMODEL_DIR}/TerminalBlock_Phoenix.3dshapes/TerminalBlock_Phoenix_MKDS-'
#名稱: (腳數,腳距,焊盤,孔,本體半寬外加,後緣,前緣,說明,3D,3D縮放)
T={'TB_KF950-9.5-2P':(2,9.5,3.6,2.0,4.75,5.5,7.1,'KF950-9.5-2P 32A C475106',PH+'3-2-5.08_1x02_P5.08mm_Horizontal.step',(1.87,1.12,1.3)),
'TB_KF128-5.08-2P':(2,5.08,2.6,1.6,2.54,5.4,5.3,'KF128-5.08-2P-AA 24A C474952',PH+'1,5-2-5.08_1x02_P5.08mm_Horizontal.step',(1,1,1)),
'TB_KF128L-3.81-2P':(2,3.81,2.2,1.3,1.905,3.6,3.9,'KF128L-3.81-2P 10A C474932',PH+'1-2-3.81_1x02_P3.81mm_Horizontal.step',(1,1,1)),
'TB_KF128L-3.81-3P':(3,3.81,2.2,1.3,1.905,3.6,3.9,'KF128L-3.81-3P 10A C474933',PH+'1-3-3.81_1x03_P3.81mm_Horizontal.step',(1,1,1))}
for n,(k,p,pd,dr,ex,bk,fr,ds,m3,sc) in T.items():
    x0,x1=-ex,(k-1)*p+ex; u=lambda s:uuid.uuid5(uuid.NAMESPACE_URL,n+s)
    ln=lambda a,b,l,w,s:f'(fp_line (start {a[0]:.3f} {a[1]:.3f}) (end {b[0]:.3f} {b[1]:.3f}) (stroke (width {w}) (type solid)) (layer "{l}") (uuid "{u(s)}"))'
    y0,y1=-bk,fr; ys=fr-1.5; o=[]
    o+=[ln((x0-.1,ys),(x0-.1,y0-.1),'F.SilkS',.12,'s1'),ln((x0-.1,y0-.1),(x1+.1,y0-.1),'F.SilkS',.12,'s2'),ln((x1+.1,y0-.1),(x1+.1,ys),'F.SilkS',.12,'s3')]
    for l,g,w in(('F.Fab',0,.1),('F.CrtYd',.25,.05)):
        c=[(x0-g,y0-g),(x1+g,y0-g),(x1+g,y1+g),(x0-g,y1+g)]; o+=[ln(c[i],c[(i+1)%4],l,w,l+str(i)) for i in range(4)]
    o+=[f'(pad "{i+1}" thru_hole {"roundrect" if i==0 else "circle"} (at {i*p:.3f} 0) (size {pd} {pd}) (drill {dr}) (layers "*.Cu" "*.Mask"){" (roundrect_rratio 0.15)" if i==0 else ""} (uuid "{u("p"+str(i))}"))' for i in range(k)]
    tx=lambda kd,v,y,l:f'(property "{kd}" "{v}" (at {(x0+x1)/2:.3f} {y:.3f} 0) (layer "{l}") (uuid "{u(kd)}") (effects (font (size 1 1) (thickness 0.15))))'
    open(f'{H}/lib/sigbd.pretty/{n}.kicad_mod','w',encoding='utf8',newline='\n').write(f'(footprint "{n}" (version 20241229) (generator "mktb") (layer "F.Cu") (descr "Green screw terminal block {ds}") (tags "screw terminal")\n'
     +tx('Reference','REF**',y0-1.2,'F.SilkS')+'\n'+tx('Value',n,y1+1.2,'F.Fab')+'\n(attr through_hole)\n'+'\n'.join(o)
     +f'\n(model "{m3}" (offset (xyz 0 0 0)) (scale (xyz {sc[0]} {sc[1]} {sc[2]})) (rotate (xyz 0 0 0)))\n)\n')
