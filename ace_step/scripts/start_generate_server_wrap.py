import sys, time, traceback
from pathlib import Path
sys.path.insert(0, r"E:\python_project\基于EEG神经标志的音乐风格安抚效应量化研究\ace_step\scripts")
log = Path(r"E:\python_project\基于EEG神经标志的音乐风格安抚效应量化研究\ace_step\logs\generate_server_debug.log")
log.parent.mkdir(parents=True, exist_ok=True)
def w(msg):
    with log.open("a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S") + " " + msg + "\n")
        f.flush()
w("wrapper start")
try:
    w("importing server module")
    import expa_generate_server as srv
    w("imported, calling main")
    srv.main()
    w("main returned")
except Exception:
    w(traceback.format_exc())
    raise
