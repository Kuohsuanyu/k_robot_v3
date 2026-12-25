"""把通訊部分的連線逐腳位跟 2026-12-11 舊板 usb2can_4ch_pdb 比對。"""
import sys,xml.etree.ElementTree as E
def load(f):
    r=E.parse(f).getroot(); return {n.get('name'):frozenset((x.get('ref'),x.get('pin')) for x in n.iter('node')) for n in r.iter('net')}, {c.get('ref'):c.findtext('value') for c in r.iter('comp')}
a,va=load(sys.argv[1]); b,vb=load(sys.argv[2])
comm=[r for r in va if r[0] in 'URCYJDF' and r[1:].isdigit() and (int(r[1:])<300) and r not in('U4','U5','U6','U7','F2','J2','J3','J4')]
comm=[r for r in comm if r in vb]+['SW100','SW110']; J={'J10','J11','J12','J13'}
print('比對零件',len(comm),'缺',[r for r in va if r[1:].isdigit() and 0<int(r[1:])<300 and r not in vb])
cs=set(comm)-J; f=lambda d:{frozenset(p for p in s if p[0] in cs) for s in d.values()}-{frozenset()}
A,B=f(a),f(b); one=lambda S:{s for s in S if len(s)>1}
print('只在舊板',[sorted(s) for s in one(A)-one(B)]); print('只在新板',[sorted(s) for s in one(B)-one(A)])
print('網路數',len(b),'零件數',len(vb))
for n,s in sorted(b.items()):
    if not n.startswith('unconnected') and ('OUT' in n or 'VIN' in n or 'FUSED' in n or 'SW' in n or 'FB' in n or n in('+12V','+5V') or '_H' in n or '_L'==n[-2:] or 'Net-(Q1' in n or 'Net-(U4' in n[:8] and n[8]=='0' or 'U600' in n): print(n,' '.join('.'.join(x) for x in sorted(s)))
