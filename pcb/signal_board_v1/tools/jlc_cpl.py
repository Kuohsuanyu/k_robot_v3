"""產生 JLC 貼片座標檔。把 KiCad 封裝與該 LCSC 料號的官方封裝逐腳比對，算出旋轉補正與中心。
用法: jlc_cpl.py board.kicad_pcb BOM.csv 料號json資料夾 輸出.csv"""
import pcbnew,sys,csv,json,math,os
b=pcbnew.LoadBoard(sys.argv[1]); lc={d:r['LCSC'] for r in csv.DictReader(open(sys.argv[2],encoding='utf8')) for d in r['ref_list'].split(',')} if False else {}
for r in csv.DictReader(open(sys.argv[2],encoding='utf8')):
    for d in r['Designator'].split(','):
        if '-' in d:
            a,z=d.split('-'); p=a.rstrip('0123456789'); lc.update({f'{p}{i}':r['LCSC'] for i in range(int(a[len(p):]),int(z[len(p):])+1)})
        else: lc[d]=r['LCSC']
def ee(c):
    r=json.load(open(f'{sys.argv[3]}/{c}.json',encoding='utf8'))['result']; d=r['packageDetail']['dataStr']; o={}
    for s in d['shape']:
        a=s.split('~')
        if a[0]=='PAD': o.setdefault(a[8],[]).append((float(a[2])*.254,float(a[3])*.254))
    names={}
    for s in r['dataStr']['shape']:
        if s.startswith('P~'):
            q=s.split('^^'); names[q[4].split('~')[4] if len(q)>4 else '']=q[3].split('~')[4]
    return o,names
mean=lambda L:(sum(p[0] for p in L)/len(L),sum(p[1] for p in L)/len(L))
out=[];seen=set();warn=[]
for f in sorted(b.GetFootprints(),key=lambda f:f.GetReference()):
    ref=f.GetReference()
    if ref not in lc: continue
    th=f.GetOrientationDegrees(); P={}
    for p in f.Pads():
        if p.GetNumber(): v=p.GetPosition(); P.setdefault(p.GetNumber(),[]).append((v.x/1e6,v.y/1e6))
    E,nm=ee(lc[ref]); al={k:k for k in E}
    if ref[0]=='D' and set(nm.values())&{'K','C'} and 'A' in nm.values():   # 二極體 / LED 依極性對應 (KiCad 1=K 2=A)，不能只看腳號
        E={('2' if v=='A' else '1'):E[k] for k,v in nm.items()}
    if ref.startswith('SW'):   # 按鍵：四腳只看幾何位置 (180 度對稱)
        srt=lambda L,ax:sorted(L,key=lambda p:(p[ax]))
        allP=[p for L in P.values() for p in L]; q=[p for L in E.values() for p in L]; m1,m2=mean(allP),mean(q)
        wide=lambda L,m:max(abs(p[0]-m[0]) for p in L)>max(abs(p[1]-m[1]) for p in L)
        same=wide(allP,m1)==wide(q,m2); phi0=0 if same else 90
        out.append((ref,m1[0],-m1[1],'T',phi0)); print(ref,'幾何角度',phi0,'板上',sorted((round(x-m1[0],2),round(y-m1[1],2)) for x,y in allP),'官方',sorted((round(x-m2[0],2),round(y-m2[1],2)) for x,y in q),{k:len(v) for k,v in P.items()},[(k,[(round(x-m1[0],1),round(y-m1[1],1)) for x,y in v]) for k,v in P.items()],nm); continue
    com=[k for k in E if k in P and len(E[k])==1 or k in P and len(E[k])==len(P[k])]
    A=[mean(E[k]) for k in com]; B=[mean(P[k]) for k in com]; ca,cb=mean(A),mean(B); res=[]
    for phi in (0,90,180,270):
        t=math.radians(phi); c,s=round(math.cos(t)),round(math.sin(t))   # y 向下, 逆時針為正
        res.append((max(math.hypot((x-ca[0])*c+(y-ca[1])*s-(u-cb[0]),-(x-ca[0])*s+(y-ca[1])*c-(w-cb[1])) for (x,y),(u,w) in zip(A,B)),phi))
    res.sort(); err,phi=res[0]
    allE=[p for L in E.values() for p in L]; ce=((min(p[0] for p in allE)+max(p[0] for p in allE))/2,(min(p[1] for p in allE)+max(p[1] for p in allE))/2)
    t=math.radians(phi); c,s=round(math.cos(t)),round(math.sin(t)); dx,dy=ce[0]-ca[0],ce[1]-ca[1]
    X=cb[0]+dx*c+dy*s; Y=cb[1]-dx*s+dy*c
    out.append((ref,X,-Y,'T',phi))
    k=(lc[ref],round((phi-th)%360))
    if k not in seen:
        seen.add(k)
        pol=nm if ref[0]=='D' else ''
        print(ref,lc[ref],f.GetFPIDAsString().split(':')[1][:34],'補正',k[1],'誤差',round(err,2),'次佳',round(res[1][0],2),'腳',len(com),'/',len(P),pol)
        if err>.45 or len(com)<min(len(P),2): warn.append(ref)
with open(sys.argv[4],'w',newline='',encoding='utf8') as g:
    w=csv.writer(g); w.writerow(['Designator','Mid X','Mid Y','Layer','Rotation']); [w.writerow([r,f'{x:.3f}mm',f'{y:.3f}mm',l,a]) for r,x,y,l,a in out]
print('零件',len(out),'BOM 顆數',len(lc),'缺',sorted(set(lc)-{o[0] for o in out}),'需人工確認',warn)
