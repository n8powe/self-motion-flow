"""Run with python -S; restrict site-package imports to NumPy and Pillow."""
import importlib.machinery
import json
from pathlib import Path
import sys
import sysconfig
sys.path.extend([sysconfig.get_paths()["purelib"],str(Path(__file__).resolve().parents[1])])

class OnlyLoaderDependencies:
    def find_spec(self,fullname,path=None,target=None):
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if spec and spec.origin and "site-packages" in spec.origin.lower() and fullname.split(".")[0] not in ("numpy","PIL"):
            raise RuntimeError(f"Unexpected dependency {fullname}")
        return None

sys.meta_path.insert(0,OnlyLoaderDependencies())
from smf.flow import load_field
parent=Path(sys.argv[1])
s=json.loads((parent/"scene.json").read_text())
for c in s["conditions"]:
    for k in [1,2,3,9]:
        f=load_field(parent,c,0,k)
        assert f["approximate"]==(k not in s["flow_steps"])
        assert f["rgb_t"].shape==(*f["depth"].shape,3)
        print(c,k,f["flow"].shape,f["approximate"])
