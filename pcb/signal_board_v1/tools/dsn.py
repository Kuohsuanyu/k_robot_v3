import pcbnew,sys
b=pcbnew.LoadBoard(sys.argv[2])
if sys.argv[1]=='export': print(pcbnew.ExportSpecctraDSN(b,sys.argv[3]))
else: print(pcbnew.ImportSpecctraSES(b,sys.argv[3])); pcbnew.SaveBoard(sys.argv[4],b)
