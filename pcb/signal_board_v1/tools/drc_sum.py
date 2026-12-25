import json,sys,collections
d=json.load(open(sys.argv[1],encoding='utf8')); sk=set(sys.argv[3].split(',')) if len(sys.argv)>3 else set()
for k in('violations','unconnected_items','schematic_parity'):
    L=d.get(k,[]); print(k,len(L),dict(collections.Counter((v['severity'][0]+':'+v['type']) for v in L)))
n=0
for v in d['violations']+d.get('schematic_parity',[]):
    if v['type'] in sk: continue
    n+=1
    if n<=int(sys.argv[2]): print(v['type'],v['description'][-60:],[(i['description'][:60],round(i['pos']['x']-30,1),round(i['pos']['y']-30,1)) for i in v['items']])
