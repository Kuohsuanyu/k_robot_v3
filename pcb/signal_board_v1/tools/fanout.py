"""每個 GND 表面焊墊旁先打一顆接地過孔 (大焊墊多顆)。"""
import pcbnew,math
from pcbnew import VECTOR2I,FromMM as mm
def fanout(b):
    pads=[p for f in b.GetFootprints() for p in f.Pads()]; vias=[]; miss=[]; D,DR=.55,.3
    edge=b.GetBoardEdgesBoundingBox(); edge.Inflate(-mm(.8))
    def free(pt,me):
        if not edge.Contains(pt): return False
        for q in pads:
            if q is me: 
                bb=q.GetBoundingBox(); bb.Inflate(mm(D/2+.03))
            else:
                bb=q.GetBoundingBox(); bb.Inflate(mm(D/2+(.1 if q.GetNetname()=='GND' else .2)))
            if bb.Contains(pt): return False
        return all(math.hypot(pt.x-v.x,pt.y-v.y)>mm(.85) for v in vias)
    def seg_ok(a,c,me,w):
        n=12
        for i in range(n+1):
            p=VECTOR2I(int(a.x+(c.x-a.x)*i/n),int(a.y+(c.y-a.y)*i/n))
            for q in pads:
                if q is me or q.GetNetname()=='GND': continue
                bb=q.GetBoundingBox(); bb.Inflate(int(w/2)+mm(.16))
                if bb.Contains(p): return False
        return True
    for p in sorted(pads,key=lambda q:q.GetBoundingBox().GetWidth()*q.GetBoundingBox().GetHeight()):
        if p.GetNetname()!='GND' or p.GetAttribute()!=pcbnew.PAD_ATTRIB_SMD: continue
        f=p.GetParentFootprint()
        if f.GetReference()[0]=='U' and p.GetNumber()=='9' and f.GetReference()!='U600': continue   # eFuse 散熱墊自帶過孔
        bb=p.GetBoundingBox(); area=pcbnew.ToMM(bb.GetWidth())*pcbnew.ToMM(bb.GetHeight()); want=1 if area<1.6 else 2 if area<4 else 4
        w=mm(min(.5,max(.25,min(pcbnew.ToMM(bb.GetWidth()),pcbnew.ToMM(bb.GetHeight()))*.8))); c=p.GetPosition(); got=0; hx,hy=bb.GetWidth()/2,bb.GetHeight()/2
        cand=[]
        for extra in(.35,.5,.7,.95,1.25,1.6,2.0):
            for k in range(24):
                a=k*math.pi/12; dx,dy=math.cos(a),math.sin(a); s=min((hx+mm(extra))/abs(dx) if abs(dx)>1e-6 else 1e18,(hy+mm(extra))/abs(dy) if abs(dy)>1e-6 else 1e18)
                cand.append((s,k%6,VECTOR2I(int(c.x+dx*s),int(c.y+dy*s))))
        for s,_,pt in sorted(cand,key=lambda t:(round(t[0]/1e5),t[1])):
            if got>=want: break
            if free(pt,p) and seg_ok(c,pt,p,w):
                v=pcbnew.PCB_VIA(b); v.SetPosition(pt); v.SetWidth(mm(D)); v.SetDrill(mm(DR)); v.SetNet(p.GetNet()); b.Add(v)
                t=pcbnew.PCB_TRACK(b); t.SetStart(c); t.SetEnd(pt); t.SetWidth(w); t.SetLayer(pcbnew.F_Cu); t.SetNet(p.GetNet()); b.Add(t); vias.append(pt); got+=1
        if not got: miss.append(f.GetReference()+'.'+p.GetNumber())
    print('GND 扇出過孔',len(vias),'沒位置',miss)
