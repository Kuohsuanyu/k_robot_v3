#!/bin/bash
# 放零件 → 匯出 → Freerouting 自動佈線。需先跑 check.sh 產生網表
cd "$(dirname "$0")"; K=~/AppData/Local/Programs/KiCad/10.0; T=$(cygpath -m $TEMP)
"$K/bin/python.exe" tools/pcb_place.py "$T/new.xml" "$(cygpath -m $K)" && "$K/bin/python.exe" tools/dsn.py export signal_board_v1.kicad_pcb "$T/sb.dsn" || exit 1
python -c "
import re;f=r'$T/sb.dsn';t=open(f,encoding='utf8').read()
for l in('In1.Cu','In2.Cu'): t=re.sub(r'(\(layer '+l+r'\s+\(type )signal',r'\1power',t)
open(f,'w',encoding='utf8').write(t)"
mkdir -p "$T/fr"; cd "$T/fr"; rm -f ../sb.ses
"/c/Program Files/Eclipse Adoptium/jre-25.0.5.10002-hotspot/bin/java.exe" -jar ~/.kicad-mcp/freerouting.jar -de ../sb.dsn -do ../sb.ses -mp ${1:-3} --gui.enabled=false --router.optimizer.enabled=false > fr.log 2>&1
grep -E "pass #|unrouted" fr.log | tail -1 | cut -c60-260
