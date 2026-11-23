import os
import subprocess
from pathlib import Path

def test_view_aware_placement():
    subprocess.run([os.environ.get("BLENDER","blender"),"-b","--factory-startup","--python-exit-code","1","-P",
                    str(Path(__file__).with_name("check_view_placement.py"))],check=True)
