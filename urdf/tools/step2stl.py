"""STEP → STL (mm, 零件座標), 給 URDF/MJCF 當 visual mesh. 用 cadskills 環境 (build123d)."""
import os, sys, glob
from build123d import import_step, export_stl
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for f in sorted(glob.glob(os.path.join(src, "*.step"))):
    name = os.path.splitext(os.path.basename(f))[0]
    shp = import_step(f)
    big = name.startswith(("wheel_spokes", "wheel_tire", "RS0"))
    export_stl(shp, os.path.join(dst, name + ".stl"),
               tolerance=0.3 if big else 0.1, angular_tolerance=0.5 if big else 0.3)
    bb = shp.bounding_box()
    print(f"{name:30s} {os.path.getsize(os.path.join(dst, name + '.stl'))//1024:6d} KB  bb {bb.min} {bb.max}")
