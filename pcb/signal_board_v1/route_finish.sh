#!/bin/bash
# 匯入 Freerouting 結果 → 補過孔、填銅 → DRC
cd "$(dirname "$0")"; K=~/AppData/Local/Programs/KiCad/10.0; T=$(cygpath -m $TEMP)
cp signal_board_v1.kicad_pro "$T/sb_r.kicad_pro"
"$K/bin/python.exe" tools/dsn.py import signal_board_v1.kicad_pcb "$T/sb.ses" "$T/sb_r.kicad_pcb" && "$K/bin/python.exe" tools/pcb_finish.py "$T/sb_r.kicad_pcb" "$T/sb_f.kicad_pcb" && cp "$T/sb_f.kicad_pcb" signal_board_v1.kicad_pcb
"$K/bin/kicad-cli.exe" pcb drc --schematic-parity --format json --severity-all -o "$T/drc.json" signal_board_v1.kicad_pcb >/dev/null
python tools/drc_sum.py "$T/drc.json" ${1:-20} lib_footprint_mismatch,lib_footprint_issues,silk_overlap,silk_over_copper,silk_edge_clearance
python - "$T/drc.json" <<'P'
import json,sys
for v in json.load(open(sys.argv[1],encoding='utf8'))['unconnected_items'][:25]: print('未接',[(i['description'][:60],round(i['pos']['x']-30,1),round(i['pos']['y']-30,1)) for i in v['items']])
P
