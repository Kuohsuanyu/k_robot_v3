"""網表 xml → review/netlist.txt (給人或 AI 審查用)。用法: netlist_txt.py netlist.xml"""
import sys,xml.etree.ElementTree as E
r=E.parse(sys.argv[1]).getroot(); o=['# 零件: ref | value | footprint | LCSC']
for c in r.iter('comp'):
    l=next((f.text for f in c.iter('field') if f.get('name')=='LCSC'),''); o.append(f"{c.get('ref')} | {c.findtext('value')} | {c.findtext('footprint').split(':')[1]} | {l}")
o.append('\n# 網路')
for n in r.iter('net'): o.append(n.get('name').split('/')[-1]+': '+', '.join(f"{x.get('ref')}.{x.get('pin')}({x.get('pinfunction') or ''})" for x in n.iter('node')))
open('review/netlist.txt','w',encoding='utf8').write('\n'.join(o))
