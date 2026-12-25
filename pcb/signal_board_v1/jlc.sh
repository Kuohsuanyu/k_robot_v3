#!/bin/bash
# 產生 JLC 下單檔：jlc/gerber.zip、BOM.csv、CPL.csv。料號封裝資料快取在 $TEMP/ee_sb
cd "$(dirname "$0")"; K=~/AppData/Local/Programs/KiCad/10.0/bin; T=$(cygpath -m $TEMP); B=signal_board_v1; mkdir -p jlc "$T/ee_sb"; rm -rf "$T/gb"; mkdir -p "$T/gb"
"$K/kicad-cli.exe" sch export bom --fields 'Value,Reference,Footprint,LCSC,${QUANTITY}' --labels 'Comment,Designator,Footprint,LCSC,Qty' --group-by 'Footprint,LCSC' --ref-range-delimiter '' --exclude-dnp -o jlc/BOM.csv $B.kicad_sch >/dev/null
for c in $(grep -oE '"C[0-9]+"' jlc/BOM.csv | tr -d '"' | sort -u); do [ -s "$T/ee_sb/$c.json" ] || curl -s -m 30 "https://easyeda.com/api/products/$c/components?version=6.4.19.5" -o "$T/ee_sb/$c.json"; done
"$K/python.exe" tools/jlc_cpl.py $B.kicad_pcb jlc/BOM.csv "$T/ee_sb" jlc/CPL.csv | tail -1
"$K/kicad-cli.exe" pcb export gerbers --layers F.Cu,In1.Cu,In2.Cu,B.Cu,F.Paste,B.Paste,F.Silkscreen,B.Silkscreen,F.Mask,B.Mask,Edge.Cuts --subtract-soldermask --no-x2 -o "$T/gb/" $B.kicad_pcb >/dev/null
"$K/kicad-cli.exe" pcb export drill --format excellon --excellon-separate-th -o "$T/gb/" $B.kicad_pcb >/dev/null
python -c "
import zipfile,glob,os
with zipfile.ZipFile('jlc/gerber.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(glob.glob(r'$T/gb/*')): z.write(f,os.path.basename(f)); print(os.path.basename(f),os.path.getsize(f))"
# 兩種料單：BOM/CPL = 端子座也由 JLC 焊；*_省錢 = 端子座、保險絲座、120R 排針自己焊。SWD 排針 (C2935945) 都不裝，平常用 USB 燒錄
python - <<'P'
import csv
THT={'C668119','C475106','C474933','C474952','C474932','C492401'}; SWD={'C2935945'}
R=list(csv.DictReader(open('jlc/BOM.csv',encoding='utf-8-sig'))); C=list(csv.DictReader(open('jlc/CPL.csv',encoding='utf-8-sig')))
def save(sfx,skip):
    r=[x for x in R if x['LCSC'] not in skip]; off={d for x in R if x['LCSC'] in skip for d in x['Designator'].split(',')}; c=[x for x in C if x['Designator'] not in off]
    for n,rows in(('BOM',r),('CPL',c)):
        with open(f'jlc/{n}{sfx}.csv','w',newline='',encoding='utf8') as g: w=csv.DictWriter(g,rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(sfx or '完整',len(r),'種',sum(int(x['Qty']) for x in r),'顆 / 座標',len(c))
save('_省錢',SWD|THT); save('',SWD)
P
