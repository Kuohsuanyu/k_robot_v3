import json,os,sys,numpy as np
D=os.path.join(os.environ.get("K1_SCENES", "scenes_data"), "replicacad"); import trimesh, glob
for f in sorted(glob.glob(D+r"\configs\scenes\*.json"))[:12]: j=json.load(open(f)); print(os.path.basename(f), j["stage_instance"]["template_name"], len(j.get("object_instances",[])))
L=glob.glob(D+r"\configs\scenes\apt_0*.json") or glob.glob(D+r"\configs\scenes\*apartment_0*.json"); f=L[0]; j=json.load(open(f)); V,F,O,n=[],[],[],0
def add(path,R=np.eye(3),t=np.zeros(3),nm=""):
    global n
    m=trimesh.load(path,force="mesh",process=False); v=m.vertices@R.T+t; V.append(v); F.append(m.faces+n); O.append((nm,len(m.faces))); n+=len(v)
add(os.path.join(D,j["stage_instance"]["template_name"]+".glb"),nm="stage"); miss=0
for o in j["object_instances"]:
    p=os.path.join(D,o["template_name"]+".glb"); c=os.path.join(D,"configs",o["template_name"]+".object_config.json"); com=np.zeros(3)
    if os.path.exists(c): q=json.load(open(c)); p=os.path.normpath(os.path.join(os.path.dirname(c),q.get("render_asset",p))); com=np.array(q.get("COM",[0,0,0]),float)
    if not os.path.exists(p): miss+=1; continue
    w,x,y,z=o["rotation"]; R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]); t=np.array(o["translation"]); t=t-R@com if o.get("translation_origin","COM").upper()=="COM" else t; add(p,R,t,o["template_name"])
V=np.vstack(V); V=np.c_[V[:,0],-V[:,2],V[:,1]]; F=np.vstack(F); os.makedirs(D+r"\out",exist_ok=True)
np.savez_compressed(D+r"\out\apt0.npz",v=V.astype(np.float32),f=F.astype(np.int32),o=np.zeros(len(F),np.int32),m=np.zeros(len(F),np.int32),on=np.array(["apt"]),mn=np.array(["無"]))
print(os.path.basename(f),"物件",len(O),"缺",miss,"面",len(F),"範圍",V.min(0).round(2),V.max(0).round(2))
