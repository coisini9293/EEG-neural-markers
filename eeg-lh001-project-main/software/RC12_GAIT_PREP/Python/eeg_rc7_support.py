"""RC7 collection workflow: explicit source, persistent wear checks, paired music, flexible visits."""
from pathlib import Path
from datetime import datetime
import json,queue,threading,time
import tkinter as tk
from tkinter import ttk,messagebox,filedialog,simpledialog
from eeg_v20_export import write_json
from eeg_v20_ui_support import scroll_content
from eeg_audio import prepare_audio,portable_audio_path,resolve_audio_path

ROOT=Path(__file__).resolve().parent
REAL_SOURCE='HUMAN_VALIDATION'

def upgrade_plan(plan):
    plan.setdefault('music_order','AB' if plan.get('music_condition','A')=='A' else 'BA')
    plan.setdefault('music_completed_sessions',{})
    plan['schema_version']='eeg_rc7_plan_v2'
    return plan

def next_music_session(plan):
    done=plan.get('music_completed_sessions',{})
    return next((i for i in (1,2) if not done.get(str(i))),2)

def recorded_tasks(plan):
    done={**plan.get('completed',{}),**plan.get('validation_recorded',{})}
    music='music_attention_cpt_v3'
    if all(plan.get('music_completed_sessions',{}).get(str(i))for i in (1,2)):done[music]=plan['music_completed_sessions']
    else:done.pop(music,None)
    return done

def wear_key(subject,layout,measurements,day=None):
    return json.dumps([day or datetime.now().date().isoformat(),subject.strip().upper(),layout,*map(str,measurements)],ensure_ascii=False)

class RC7Mixin:
    def __init__(self):
        self._wear_records={};self._wear_key=None;self._rc7_ready=False
        self._sim_authorized=False;self._audio_jobs=queue.Queue();self._audio_working=False
        self._wear_file=ROOT/'eeg_wear_confirmations.json'
        try:self._wear_records=json.loads(self._wear_file.read_text(encoding='utf-8'))
        except (OSError,ValueError):pass
        super().__init__()
        self.title('EEG RC8 断流修复　真人采集　目标250 Hz，实际速率单独显示　RLD关闭')
        self.plugin_sim_var.set(False);self.plugin_fast_var.set(False)
        self._rc7_ready=True
        for var in (self.subject_id,self.nz_iz,self.lpa_rpa,self.head_circ):var.trace_add('write',self._identity_changed)
        self._v191_run_number.trace_add('write',self._plan_changed)
        self.after(100,self._poll_audio)
        self.subject_id.set('')
        self._restore_wear_state()

    def _plan_changed(self,*_):
        if self._rc7_ready and not self.plugin_running:
            self._v191_plan=None;self._v191_plan_file=None
            self._v191_plan_path_var.set('轮次已更改，开始前将自动读取或创建该轮计划。')

    def _identity_changed(self,*_):
        if not self._rc7_ready or self.plugin_running:return
        self._plan_changed();self._validation_ack=None
        self.ref_confirm_var.set(False);self.rld_confirm_var.set(False)
        self._restore_wear_state()

    def _current_wear_key(self):
        return wear_key(self.subject_id.get(),self.selected_task,[self.nz_iz.get(),self.lpa_rpa.get(),self.head_circ.get()])

    def _restore_wear_state(self):
        key=self._current_wear_key()
        if key==self._wear_key and hasattr(self,'wear_checks'):return
        self._wear_key=key
        values=self._wear_records.get(key,{}).get('checks',[False]*4)
        self.wear_checks=[tk.BooleanVar(self,value=bool(v)) for v in values[:4]]
        if len(self.wear_checks)!=4:self.wear_checks=[tk.BooleanVar(self,value=False)for _ in range(4)]

    def save_wear_state(self):
        self._wear_records[self._current_wear_key()]={'checks':[bool(v.get())for v in self.wear_checks],'saved_at':datetime.now().isoformat(timespec='seconds')}
        write_json(self._wear_file,self._wear_records)
        self._notice('佩戴确认已保存，同一受试者、当天、同一布局切页后保留。重新戴帽请点“重新佩戴”。')

    def reset_wear_state(self):
        for v in self.wear_checks:v.set(False)
        self.ref_confirm_var.set(False);self.rld_confirm_var.set(False);self._validation_ack=None
        self.save_wear_state();self.show_wear_page()

    def choose_task(self,name):
        import EEG_PLATFORM_V19_1_RESEARCH as base
        if self.plugin_running or self.preflight_active or self._busy:return self._notice('记录保存完成后再切换实际电极布局。')
        if name not in base.TASKS:return
        changed=self.selected_task!=name
        self.selected_task=name;self.PHYSICAL_LAYOUT=name
        if changed:self._identity_changed()
        self.show_subject_page()

    def show_wear_page(self):
        self.PHYSICAL_LAYOUT=self.selected_task;self._restore_wear_state()
        return super().show_wear_page()

    def capture_session_root(self,is_sim):
        return ROOT/('simulation_sessions' if is_sim else 'bench_sessions' if self._bench_run else 'eeg_sessions')

    def set_capture_mode(self,sim=False):
        if self.plugin_running or self.preflight_active or self._busy:return self._notice('采集或保存中不能切换数据来源。')
        if sim and not self._sim_authorized:return
        self.plugin_sim_var.set(bool(sim));self.plugin_fast_var.set(bool(sim))
        self._plan_changed()
        self._notice('软件演练：只产生模拟数据，保存到simulation_sessions，不计入真人完成情况。' if sim else '已切回真人完整采集。设备未连接时不会自动改成模拟。')
        if not sim:self._sim_authorized=False

    def enter_simulation(self):
        if self.plugin_running or self._busy:return
        word=simpledialog.askstring('进入软件演练','此模式不采集志愿者脑电，不计入真人任务。\n请输入“演练”进入；完成后自动回到真人模式。',parent=self)
        if word!='演练':return
        self._sim_authorized=True;self.set_capture_mode(True)

    def show_plugin_page(self):
        # Legacy page contains many stacked controls. All remain reachable on laptops.
        self.clear_body();original=self.body;inner,canvas=scroll_content(self,original)
        self.body=inner
        try:super().show_plugin_page()
        finally:self.body=original
        self._plugin_scroll=canvas
        # Keep four experiment units visible without ASCII separator syntax.
        self.v191_show_plan_text()

    def _v191_recorded_tasks(self,plan):return recorded_tasks(plan)

    def v191_show_plan_text(self):
        p=self._v191_plan
        if not p:return
        names={'focus_digit_count_v5':'数字计数','focus_redball_v4':'红球','music_attention_cpt_v3':'音乐两次'}
        sequence=' → '.join(names.get(x,x)for x in p['task_order'])
        n=sum(bool(p.get('music_completed_sessions',{}).get(str(i)))for i in (1,2))
        done=recorded_tasks(p)
        count=sum(x in done for x in ('focus_digit_count_v5','focus_redball_v4'))+n
        order='A后B' if p['music_order']=='AB' else 'B后A'
        self._v191_plan_path_var.set(f"受试者{p['subject_id']}，{p['day']}，当天第{p['run_number']}轮。\n先做验收，任务顺序：{sequence}。音乐先{order}，已完成{n}/2次。\n本轮已记录{count}/4次正式任务，信号质量另行审核；中断和模拟不算完成。")

    def v191_select_next_task(self):
        p=self._v191_plan or self.v191_prepare_plan()
        if not p:return
        target=next((x for x in p['task_order']if x not in recorded_tasks(p)),None)
        if not target:return self._notice('本轮数字、红球和音乐两次均已记录。换人请改受试者编号，同一人再做请增加轮次。')
        for i,plugin in enumerate(self.plugin_files):
            if plugin['info']['id'].startswith(target):
                self.plugin_selected=plugin
                if hasattr(self,'plugin_combo') and self.plugin_combo.winfo_exists():self.plugin_combo.current(i);self.plugin_selected_changed()
                self.v191_show_plan_text();return
        self._notice('未找到对应插件，请用“插件管理”查看加载错误。')

    def start_plugin_protocol(self):
        if self._audio_working:return self._notice('音乐正在后台准备，完成后再开始。')
        if self._busy or self._connecting or self.plugin_running:return super().start_plugin_protocol()
        if self.plugin_sim_var.get() and not self._sim_authorized:
            self.set_capture_mode(False)
            return self._notice('已阻止未经明确选择的模拟采集，现已回到真人模式。')
        if not self.plugin_sim_var.get():
            snap=self.stream.snapshot()
            if not snap.get('connected') or snap.get('age_s',float('inf'))>1 or snap.get('total_frames',0)<20:
                return messagebox.showinfo('尚未收到稳定的真人数据','请点击“重连设备”，待实际帧数持续增加后再开始。\n程序不会改用模拟数据。')
        self.PHYSICAL_LAYOUT=self.selected_task
        day=datetime.now().date().isoformat();p=self._v191_plan
        if p and (p['subject_id']!=self.subject_id.get().strip().upper() or p['day']!=day or str(p['run_number'])!=self._v191_run_number.get()):self._plan_changed()
        if self._v191_plan is None:
            self.v191_prepare_plan()
            if self._v191_plan is None:return
        self.plugin_present_enabled.set(True)
        result=super().start_plugin_protocol()
        if self.plugin_running:
            win=self.participant_window
            if win and win.exists():
                if not win.fullscreen:win.toggle_fullscreen()
                if self.plugin_sim_var.get():
                    win.win.title('软件演练：模拟脑电，不是真人记录')
                    badge=tk.Label(win.win,text='软件演练：模拟数据，不是真人脑电',bg='#b91c1c',fg='white',font=('Microsoft YaHei',16,'bold'))
                    badge.place(relx=.5,rely=0,anchor='n');win._sim_badge=badge
                elif hasattr(win,'_sim_badge'):win._sim_badge.destroy();del win._sim_badge
            folder=Path(self.plugin_session_dir)
            meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
            meta['wear_confirmation']=self._wear_records.get(self._current_wear_key(),{})
            meta['source_selection']='EXPLICIT_SOFTWARE_REHEARSAL' if self.plugin_sim_var.get() else 'REAL_CAPTURE_DEFAULT'
            write_json(folder/'metadata.json',meta)
        return result

    def _export_complete(self,result):
        s=result['summary'];p=self._v191_plan
        if p and s['plugin']['id'].startswith('music_attention') and s['data_source']==REAL_SOURCE and s['status'].startswith('COMPLETED'):
            run=getattr(self.plugin_selected['module'],'RUN',{})
            no=int(run.get('session_number',0));cond=run.get('condition')
            if no in (1,2) and cond==p['music_order'][no-1]:
                p.setdefault('music_completed_sessions',{}).setdefault(str(no),[]).append(dict(session=Path(result['folder']).name,condition=cond,status=s['status'],completed_at=datetime.now().isoformat()))
        out=super()._export_complete(result)
        state={'COMPLETED':'流程完成，已保存','COMPLETED_QC_REJECTED':'流程完成，已保存；质量待复核','ABORTED':'实验中断，已保存已有数据','RECORD_ERROR':'记录异常，已有数据已保留','ANALYSIS_FAILED':'数据已保存，自动分析需复核'}.get(s['status'],s['status'])
        self.plugin_stage_var.set(state)
        if s['data_source']=='SIMULATED':
            # Export feedback can still be busy; reset source immediately without touching recorder.
            self.plugin_sim_var.set(False);self.plugin_fast_var.set(False);self._sim_authorized=False
            self._v191_plan=None;self._v191_plan_file=None
            self._v191_plan_path_var.set('软件演练已保存到simulation_sessions，已自动回到真人完整采集。')
        win=getattr(self,'participant_window',None)
        if win and win.exists():
            win.exit_fullscreen();win.win.withdraw()
        return out

    def prepare_audio_files(self):
        if self.plugin_running or self._busy or self._audio_working:return
        win=tk.Toplevel(self);win.title('音乐准备：自动解码并保存可迁移的WAV');win.geometry('800x400')
        ttk.Label(win,text='选择音乐后在后台转换为标准WAV。真实解码测量时长，不依赖MP3标签。\nA/B是实验条件，不代表已经验证哪首能提高专注。',wraplength=750).pack(padx=16,pady=12)
        status=tk.StringVar(value='先配置需要使用的音乐。音乐CPT短版每首至少120秒。')
        ttk.Label(win,textvariable=status,wraplength=750).pack(padx=16,pady=8)
        for filename,key,title in [('music_cpt_settings.json','target_audio','音乐CPT：选择A'),('music_cpt_settings.json','control_audio','音乐CPT：选择B'),('sleep_music_files.json','fixed','睡眠音乐：选择A'),('sleep_music_files.json','project','睡眠音乐：选择B')]:
            ttk.Button(win,text=title,command=lambda f=filename,k=key,t=title:self._choose_audio(f,k,t,status)).pack(fill='x',padx=30,pady=5)
        ttk.Button(win,text='关闭',command=win.destroy).pack(pady=8)

    def _choose_audio(self,filename,key,title,status):
        if self._audio_working:return
        fn=filedialog.askopenfilename(parent=self,title=title,filetypes=[('音频','*.mp3 *.wav *.ogg *.flac *.m4a'),('全部文件','*.*')])
        if not fn:return
        self._audio_working=True;status.set('正在后台解码，请稍候；完成后会显示准确时长。')
        def worker():
            try:
                path,duration=prepare_audio(fn)
                self._audio_jobs.put((filename,key,path,duration,status,None))
            except Exception as e:self._audio_jobs.put((filename,key,None,0,status,str(e)))
        threading.Thread(target=worker,name='AUDIO_PREPARE',daemon=True).start()

    def _poll_audio(self):
        self.after(100,self._poll_audio)
        try:
            filename,key,path,duration,status,error=self._audio_jobs.get_nowait()
        except queue.Empty:return
        self._audio_working=False
        if error:status.set('准备失败：'+error);self._notice('音乐准备失败：'+error);return
        cfg=ROOT/'eeg_plugins'/filename
        d=json.loads(cfg.read_text(encoding='utf-8-sig'))if cfg.exists()else{}
        d[key]=portable_audio_path(path,cfg.parent);write_json(cfg,d)
        status.set(f'已保存，实际时长{duration:.2f}秒。文件随完整工程目录一起迁移。')
        self._notice(f'音乐准备完成：{duration:.2f}秒。')

    def _audio_ready(self,plugin):
        if self.plugin_sim_var.get():return
        pid=plugin['info']['id']
        if not (pid.startswith('music_attention') or pid=='sleep_music'):return
        import pygame
        if not pygame.mixer.get_init():pygame.mixer.init(frequency=44100,size=-16,channels=2,buffer=512)
        if pid=='sleep_music':return super()._audio_ready(plugin)
        p=self._v191_plan;no=next_music_session(p);cond=p['music_order'][no-1]
        cfg=ROOT/'eeg_plugins/music_cpt_settings.json';d=json.loads(cfg.read_text(encoding='utf-8-sig'))
        d.update(session_number=no,condition_order_override=p['music_order'],participant_id='',ask_session_on_real_run=False,show_assignment_dialog=False)
        write_json(cfg,d)
        # Resolves missing files before opening the participant screen or starting EEG recording.
        mode=str(d.get('protocol','short'));duration={'short':120,'pilot':120,'mini':90,'standard':180,'formal':600}.get(mode,120)
        path,_=plugin['module']._resolve_audio_file(d,cond,False,duration)
        pygame.mixer.music.load(str(path));pygame.mixer.music.stop()
