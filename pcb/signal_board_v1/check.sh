#!/bin/bash
# 重新產生電路圖並檢查 (ERC)、匯出 PDF
cd "$(dirname "$0")"; CLI=~/AppData/Local/Programs/KiCad/10.0/bin/kicad-cli.exe
python tools/gen_sch.py || exit 1
"$CLI" sch erc --format json --severity-all -o "$TEMP/erc.json" signal_board_v1.kicad_sch >/dev/null & 
"$CLI" sch export pdf -o signal_board_v1_電路圖.pdf signal_board_v1.kicad_sch >/dev/null &
"$CLI" sch export netlist --format kicadxml -o "$TEMP/new.xml" signal_board_v1.kicad_sch >/dev/null & wait
python tools/erc_sum.py "$TEMP/erc.json" 12
