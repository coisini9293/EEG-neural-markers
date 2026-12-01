"""Operator UX helpers; no changes to EEG thresholds, labels or analysis windows."""
import json
import time
from pathlib import Path

INSTRUCTION_REVISION='2026-11-12.2'
STEP_KEYS=('step_distance_cm','stance_width_cm','floor_mark_id','footwear_note')

def step_geometry(settings):
    result={'measurement_definition':'forward displacement between stepping-foot heel start and heel target; stance width between heel centers',
            'target_is_measured_movement':False}
    for key in STEP_KEYS:
        value=str(settings.get(key,'')).strip()
        if key.endswith('_cm'):
            try:number=float(value) if value else None
            except ValueError:raise ValueError('地面标记距离请填写厘米数字；没有测量就留空。') from None
            if number is not None and not (0<number<=100):
                raise ValueError('请核对地面标记距离（0—100厘米）；它不是建议的迈步距离。')
            result[key]=number
        else:result[key]=value or None
    result['measurement_status']='target_measured' if result['step_distance_cm'] is not None else 'unknown'
    return result

def preference_key(settings):
    # Only non-sensitive, per-subject geometry/side; never cache QC or consent.
    return str(settings.get('subject_id',''))+'|'+str(settings.get('mapping_id',''))

def load_preferences(path,settings):
    try:
        data=json.loads(Path(path).read_text(encoding='utf-8'))
        row=data.get(preference_key(settings),{})
        return {k:str(row[k]) for k in (*STEP_KEYS,'side') if k in row}
    except (OSError,ValueError,TypeError,AttributeError):return {}

def save_preferences(path,settings):
    path=Path(path)
    try:data=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):data={}
    if not isinstance(data,dict):data={}
    data[preference_key(settings)]={k:str(settings.get(k,'')) for k in (*STEP_KEYS,'side')}
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)

class FreshPressGate:
    """Key down before a gate or OS auto-repeat cannot approve a new gate.

    Confirm on key release; a deliberate fresh press is required after arming.
    Tk's autorepeat release/press pair is handled by the UI with after_idle.
    """
    def __init__(self,clock=time.monotonic):
        self.clock=clock;self.down=set();self.pending=set();self.armed_at=None
    def arm(self):self.armed_at=self.clock();self.pending.clear()
    def disarm(self):self.armed_at=None;self.pending.clear()
    def press(self,key):
        fresh=key not in self.down;self.down.add(key)
        if fresh and self.armed_at is not None and self.clock()-self.armed_at>=.35:self.pending.add(key)
    def release(self,key):
        accept=key in self.pending and self.armed_at is not None
        self.pending.discard(key);self.down.discard(key)
        if accept:self.disarm()
        return accept
    def lose_focus(self):
        self.down.clear();self.pending.clear()

def teaching_pages(side, rest_every_trials=8):
    foot='右脚' if side=='right' else '左脚'
    return [
      ('先布置三个脚印',f'地面贴左、右脚的起始轮廓，再贴{foot}的目标轮廓。\n\n目标是舒适的小步，先试走再固定；以后都用同一个目标。\n记录该脚脚跟从起点到目标向前移动多少厘米。\n另一只脚一直留在原位置。'),
      ('两种指令，只有一种迈步',f'看到「准备迈步」：先不动，等「执行」出现，再把{foot}放到目标脚印并站稳。\n\n看到「继续静站」：全轮都不迈步，出现「执行」也不动。\n\n加号表示安静等待，不是迈步信号。'),
      ('迈步后才需要返回',f'迈步轮出现「返回起点」：把{foot}放回起始脚印。\n静站轮出现「放松静站」：留在原位，不需要返回。\n\n操作者确认站稳，按一下并松开空格或回车，开始下一轮。\n每{rest_every_trials}轮坐休至少60秒（末轮后结束）；受试者不按键、不说话，不适可立即停止。'),
      ('现在看两个完整示范','先示范一轮迈步，再示范一轮静站，采用真实阶段时长。\n\n演示不连接设备、不生成脑电数据。\n可在安全场地试做；正式采集前应能复述两种规则。')]

def screen_fonts(width,height):
    # Negative pixel sizes prevent DPI scaling from overflowing the fixed layout.
    return max(28,min(64,int(min(width/13,height/8)))),max(17,min(30,int(min(width/30,height/19))))
