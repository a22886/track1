"""Optional conversion from the course SO101 assets. The runtime already includes the reduced meshes."""

from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from shutil import copyfile
import trimesh
import meshoptimizer as mo
import numpy as np

root = Path(sys.argv[1])
dst = Path(__file__).resolve().parent / "track1_gym" / "robot"
(dst / "assets").mkdir(exist_ok=True, parents=True)
copyfile(root / "so101.urdf", dst / "so101.urdf")
for file in sorted((root / "assets").glob("*.stl")):
    mesh = trimesh.load_mesh(file, process=True)
    v = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    tri = np.ascontiguousarray(mesh.faces.ravel(), dtype=np.uint32)
    new = np.empty_like(tri)
    n = (
        2800
        if file.stem.startswith("Wrist_Cam")
        else (640 if file.stem.startswith("sts3215") else 1200)
    )
    count = mo.simplify(new, tri, v, target_index_count=n * 3, target_error=0.04)
    result = trimesh.Trimesh(v, new[:count].reshape(-1, 3), process=True)
    delta = np.abs(mesh.bounds - result.bounds).max() * (
        1 if file.stem.startswith("Wrist_Cam") else 1000
    )
    print(file.name, len(mesh.faces), len(result.faces), round(delta, 3), "mm")
    assert delta < 1.0
    (dst / "assets" / file.name).write_bytes(result.export(file_type="stl"))
# PhysX-only loading should never require a graphics device for a material.

tree = ET.parse(dst / "so101.urdf")
root_node = tree.getroot()
for link in root_node.findall("link"):
    for v in link.findall("visual"):
        link.remove(v)
for v in root_node.findall("material"):
    root_node.remove(v)
ET.indent(tree, space="  ")
tree.write(dst / "physics.urdf", encoding="utf-8", xml_declaration=True)
