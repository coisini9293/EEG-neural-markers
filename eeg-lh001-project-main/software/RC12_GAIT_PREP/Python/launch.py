"""Default to the unified formal platform; preserve startup traceback for support."""
from pathlib import Path
import sys,traceback,json,hashlib

def verify_bundle(root):
    manifest=root/'BUNDLE_MANIFEST.json'
    if not manifest.exists():raise RuntimeError('缺少整包校验文件，请完整解压RC12，不能只复制.py文件。')
    for name,digest in json.loads(manifest.read_text(encoding='utf-8'))['files'].items():
        path=root/name
        if not path.is_file():raise RuntimeError('缺少配套文件：'+name+'；请完整解压RC12。')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise RuntimeError('文件混版或源码被修改：'+name+'；请从同一个RC12整包恢复。')

def main():
    try:
        if not (3,11)<=sys.version_info[:2]<(3,13):
            raise RuntimeError('请使用64位Python 3.11或3.12，并运行 INSTALL_WINDOWS.bat')
        verify_bundle(Path(__file__).resolve().parent)
        if '--check' in sys.argv[1:]:
            import struct
            if struct.calcsize('P')!=8:raise RuntimeError('64-bit Python is required.')
            import tkinter,numpy,scipy,matplotlib,pygame,mutagen,imageio_ffmpeg
            import EEG_Timing_Test,eeg_timing_control,eeg_timing_analysis
            import EEG_RLD_Suite,eeg_rld_suite_analysis
            import EEG_Alpha_Fixed,eeg_alpha_analysis
            import EEG_MI_Bridge,eeg_bridge_qc,eeg_mi_pilot_analysis
            import EEG_Gait_Preparation
            import eeg_gaitprep_analysis,eeg_gaitprep_longitudinal
            import EEG_PLATFORM_V20_CAPTURE
            print('PASS: bundle and runtime dependencies; Python '+sys.version.split()[0])
            print('Interpreter: '+sys.executable)
            return 0
        if '--gait-prep' in sys.argv[1:]:
            # Historical shortcut now returns to the same formal host.
            # Experiment choice belongs to the host's plugin selector.
            from EEG_PLATFORM_V20_CAPTURE import main as platform_main
            platform_main()
            return 0
        if '--mi-bridge' in sys.argv[1:]:
            from EEG_MI_Bridge import main as bridge_main
            bridge_main()
            return 0
        if '--alpha' in sys.argv[1:]:
            from EEG_Alpha_Fixed import main as alpha_main
            alpha_main()
            return 0
        if '--suite' in sys.argv[1:] or '--rld' in sys.argv[1:]:
            from EEG_RLD_Suite import main as suite_main
            suite_main(only_rld='--rld' in sys.argv[1:])
            return 0
        if '--timing' in sys.argv[1:]:
            from EEG_Timing_Test import main as run
        else:
            from EEG_PLATFORM_V20_CAPTURE import main as run
        run()
    except Exception:
        detail=traceback.format_exc()
        path=Path(__file__).resolve().parent/'startup_error.log'
        path.write_text(detail,encoding='utf-8')
        print(detail);print('启动日志：',path)
        if '--check' in sys.argv[1:]:return 1
        try:
            import tkinter as tk
            from tkinter import messagebox
            root=tk.Tk();root.withdraw()
            messagebox.showerror('启动失败',detail[-1400:]+'\n请保留 startup_error.log。')
            root.destroy()
        except Exception:pass
        return 1
    return 0

if __name__=='__main__':sys.exit(main())
