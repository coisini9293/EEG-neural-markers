"""Decode experiment audio to measured PCM WAV; no invented duration or fallback stimulus."""
from pathlib import Path
import hashlib,json,os,subprocess,wave

def wav_seconds(path):
    with wave.open(str(path),'rb') as f:
        if f.getframerate()<=0 or f.getnframes()<=0:raise ValueError('音频为空')
        return f.getnframes()/f.getframerate()

def prepare_audio(source,cache=None,allow_test=False):
    source=Path(source).expanduser().resolve()
    if not source.is_file():raise FileNotFoundError('音乐文件不存在：'+str(source))
    if not allow_test and 'TEST_ONLY' in source.name.upper():raise ValueError('测试音频不能用于真人实验')
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    cache=Path(cache or Path(__file__).resolve().parent/'music'/'prepared');cache.mkdir(parents=True,exist_ok=True)
    target=cache/(digest[:24]+'.wav');sidecar=target.with_suffix('.json')
    if target.is_file():
        try:return target,wav_seconds(target)
        except (wave.Error,EOFError,ValueError):target.unlink()
    try:
        import imageio_ffmpeg
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:raise RuntimeError('音频解码组件未安装，请运行INSTALL_WINDOWS.bat：'+str(exc)) from exc
    tmp=target.with_suffix('.working.wav')
    args=[ffmpeg,'-nostdin','-hide_banner','-loglevel','error','-y','-i',str(source),'-vn','-map_metadata','-1','-ac','2','-ar','44100','-c:a','pcm_s16le',str(tmp)]
    try:
        proc=subprocess.run(args,capture_output=True,timeout=180,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if proc.returncode:raise ValueError('音频无法解码：'+proc.stderr.decode('utf-8',errors='replace')[-600:])
        duration=wav_seconds(tmp);os.replace(tmp,target)
        sidecar.write_text(json.dumps(dict(original_file=str(source),original_sha256=digest,pcm_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),duration_s=duration,format='PCM_S16LE_44100_STEREO',processing='decode/resample only; no loudness normalization, no looping, no padding'),ensure_ascii=False,indent=2),encoding='utf-8')
        return target,duration
    finally:
        if tmp.exists():tmp.unlink()

def portable_audio_path(path,config_dir):
    return os.path.relpath(Path(path),Path(config_dir)).replace('\\','/')

def resolve_audio_path(value,config_dir):
    p=Path(str(value)).expanduser()
    return (Path(config_dir)/p).resolve() if not p.is_absolute() else p
