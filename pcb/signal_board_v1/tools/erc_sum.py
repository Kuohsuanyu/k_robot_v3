import json,sys,collections
d=json.load(open(sys.argv[1],encoding='utf8')); c=collections.Counter(); L=[]
for s in d['sheets']:
    for v in s['violations']: c[v['severity'],v['type']]+=1; L.append((v['severity'],v['type'],s['path'],[ (i['description'][:90],i['pos']) for i in v['items']][:2]))
print(c); [print(*l) for l in L[:int(sys.argv[2]) if len(sys.argv)>2 else 25]]
