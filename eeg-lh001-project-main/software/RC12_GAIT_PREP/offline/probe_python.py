"""Read-only probe; prints exactly one JSON object for the PowerShell launcher."""
import json
import struct
import sys
import sysconfig
import _tkinter
import venv
import ensurepip
import tkinter as tk

assert sys.version_info[:2] in ((3,11),(3,12)), 'Python 3.11 or 3.12 required'
assert struct.calcsize('P')==8 and sysconfig.get_platform()=='win-amd64', 'Windows x64 required'
root=tk.Tk()
root.withdraw()
root.update()
root.destroy()
print(json.dumps(dict(exe=sys.executable,minor=sys.version_info.minor,version=sys.version,base=sys.base_prefix)))
