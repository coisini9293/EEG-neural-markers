"""Formal RC12 collection with RLD safety guards and a separate engineering UI.

The formal quality page does not expose RLD ON, automatic comparisons or bench
controls. Hiding those widgets never disables status checks or OFF cleanup.
"""
from pathlib import Path
import json
import queue
import time
import tkinter as tk
from tkinter import ttk,messagebox
from tkinter.scrolledtext import ScrolledText
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from eeg_rld_control import RldController, SnapshotComparison, live_metrics, supported
from eeg_rld_pair import PairComparison
from eeg_rld_auto import AutomaticRldExperiment,NOMINAL_SECONDS

ROOT=Path(__file__).resolve().parent


class RLDControlMixin:
    def __init__(self):
        self._rld_controller=None;self._rld_deferred=None;self._rld_metric_time=0
        self._rld_last_alert='';self._rld_inflight=False
        self._rld_engineering_window=None;self._rld_engineering_active=False
        self._rld_auto_active=False;self._rld_auto=None;self._rld_auto_events=queue.Queue()
        self._rld_auto_text_value='开始后自动完成：关→开→关，共21段；每段等待10秒、分析20秒。结果直接给文字说明。'
        super().__init__()
        self._rld_controller=RldController()
        self._rld_comparison=SnapshotComparison(ROOT/'rld_windows')
        self._rld_pair=PairComparison(ROOT/'rld_pair_comparisons')
        self._rld_pair_text_value='先点“保存当前为基准”，再与相反RLD状态的当前数据比较。两段均取约5秒原始数据，直接显示文字说明。'
        self._rld_isolated=tk.BooleanVar(self,value=False)
        self._rld_hardware=tk.BooleanVar(self,value=False)
        self._rld_bound_connection=None
        self._rld_seconds=tk.StringVar(self,value='120')
        self._rld_mains=tk.StringVar(self,value='50')
        self._rld_channel=tk.StringVar(self,value='CH0 Fp1')
        self._rld_fixed=tk.BooleanVar(self,value=False)
        self._rld_scale=tk.StringVar(self,value='2000')
        self._rld_auto_status=tk.StringVar(self,value='10轮／21段，计划10分30秒；按实际场景记录。')
        self._rld_auto_progress=tk.DoubleVar(self,value=0)
        self._rld_status=tk.StringVar(self,value='RLD：未连接；按钮不代表寄存器状态。')
        self._rld_metrics=tk.StringVar(self,value='原始PSD与功率：等待稳定窗口。')
        self._rld_capture_note=tk.StringVar(self,value='按OFF1 → ON → OFF2保存约5秒窗口；切换后等待约10秒。')
        self.after(100,self._rld_tick)
        self.title('脑电 RC12 统一采集平台 · 正式实验')

    @staticmethod
    def _rld_widget_live(widget):
        try:return widget is not None and bool(widget.winfo_exists())
        except tk.TclError:return False

    def build_rld_controls(self,panel):
        """Compatibility hook: formal Step 4 intentionally has no RLD tools."""
        return None

    def _rld_require_engineering(self):
        if not self._rld_engineering_active or not self._rld_widget_live(self._rld_engineering_window):
            raise ValueError('此操作仅在独立工程诊断窗口中提供；正式实验保持RLD关闭。')

    def open_rld_engineering(self):
        """Explicit tools-menu entry; never called while building Step 4."""
        if self._rld_normal_recording():
            self._notice('请先停止并保存正式任务，再打开工程诊断。');return False
        if self._rld_widget_live(self._rld_engineering_window):
            self._rld_engineering_window.deiconify();self._rld_engineering_window.lift();return True
        self._rld_isolated.set(False);self._rld_hardware.set(False)
        win=tk.Toplevel(self);self._rld_engineering_window=win;self._rld_engineering_active=True
        win.title('RC12 工程诊断 · 与正式实验分开')
        win.geometry('570x760');win.minsize(440,400)
        win.protocol('WM_DELETE_WINDOW',self._rld_close_engineering)
        ttk.Label(win,text='工程诊断会改变RLD状态。结束并确认关闭后才能返回正式采集。',
                  wraplength=520,justify='left').pack(fill='x',padx=14,pady=10)
        footer=ttk.Frame(win);footer.pack(side='bottom',fill='x',padx=10,pady=8)
        ttk.Button(footer,text='结束工程诊断并确认RLD关闭',command=self._rld_close_engineering).pack(fill='x')
        area=ttk.Frame(win);area.pack(fill='both',expand=True)
        canvas=tk.Canvas(area,highlightthickness=0);scroll=ttk.Scrollbar(area,command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set);scroll.pack(side='right',fill='y');canvas.pack(side='left',fill='both',expand=True)
        body=ttk.Frame(canvas);item=canvas.create_window((0,0),window=body,anchor='nw')
        body.bind('<Configure>',lambda event:canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>',lambda event:canvas.itemconfigure(item,width=event.width))
        self._build_rld_engineering_controls(body)
        return True

    def _rld_close_engineering(self):
        if not self._rld_engineering_active:return True
        if self._rld_auto_active:
            self._rld_deferred='engineering_close';self._rld_auto_stop();return False
        snap=self._rld_controller.snapshot()
        if snap['busy'] or self._rld_inflight:
            self._rld_deferred='engineering_close'
            self._notice('正在等待工程操作完成，随后确认RLD关闭。');return False
        self._rld_controller.bind(self.stream)
        if supported(self.stream.status) and self.stream.snapshot().get('connected'):
            if not self._rld_controller.formal_allowed(self.stream):
                self._rld_deferred='engineering_close';self._rld_command('off');return False
        elif supported(self.stream.status) and not self._rld_controller.formal_allowed(self.stream):
            self._notice('设备已断开，无法确认RLD关闭；请断电。正式采集仍须重新读回确认。')
        self._rld_finish_engineering_close()
        return True

    def _rld_finish_engineering_close(self):
        self._rld_deferred=None;self._rld_engineering_active=False
        self._rld_isolated.set(False);self._rld_hardware.set(False);self._rld_fixed.set(False)
        win=self._rld_engineering_window;self._rld_engineering_window=None
        if self._rld_widget_live(win):win.destroy()

    def _build_rld_engineering_controls(self,panel):
        if self._rld_controller is None:return
        self._rld_require_engineering()
        box=ttk.LabelFrame(panel,text='RLD开关 · 真人 / 离体场景')
        box.pack(fill='x',padx=8,pady=(4,8))
        ttk.Label(box,textvariable=self._rld_status,wraplength=310,justify='left').pack(fill='x',padx=7,pady=5)
        ttk.Checkbutton(box,text='离体等效负载（真人佩戴时不勾选）',variable=self._rld_isolated,
                        command=self._rld_isolation_changed).pack(anchor='w',padx=5,pady=2)
        ttk.Checkbutton(box,text='真人：已核实公共电极仅一路RLD输出，\n另一路已隔离；输入限流、独立电池/Wi-Fi，\n未连接USB、充电器或有线仪器',variable=self._rld_hardware,
                        command=self._rld_isolation_changed).pack(anchor='w',padx=5,pady=2)
        row=ttk.Frame(box);row.pack(fill='x',padx=5,pady=3)
        self._rld_on_button=ttk.Button(row,text='开启RLD',width=15,command=lambda:self._rld_command('on'))
        self._rld_on_button.pack(side='left',padx=2)
        self._rld_off_button=ttk.Button(row,text='关闭RLD',width=9,command=lambda:self._rld_command('off'))
        self._rld_off_button.pack(side='left',padx=2)
        self._rld_read_button=ttk.Button(row,text='读回寄存器',width=12,command=lambda:self._rld_command('readback'))
        self._rld_read_button.pack(side='left',padx=2)
        row=ttk.Frame(box);row.pack(fill='x',padx=7,pady=3)
        ttk.Label(row,text='自动关闭秒数').pack(side='left')
        self._rld_seconds_spin=ttk.Spinbox(row,textvariable=self._rld_seconds,from_=10,to=180,width=5)
        self._rld_seconds_spin.pack(side='left',padx=4)
        ttk.Label(row,text='工频').pack(side='left')
        self._rld_mains_combo=ttk.Combobox(row,textvariable=self._rld_mains,values=['50','60'],state='readonly',width=4)
        self._rld_mains_combo.pack(side='left',padx=3)
        auto=ttk.LabelFrame(box,text='10轮自动对照 · 约10分30秒')
        auto.pack(fill='x',padx=5,pady=6)
        row=ttk.Frame(auto);row.pack(fill='x',padx=3,pady=4)
        self._rld_auto_start_button=ttk.Button(row,text='开始10轮自动对照',width=19,command=self._rld_auto_start)
        self._rld_auto_start_button.pack(side='left',padx=2)
        self._rld_auto_stop_button=ttk.Button(row,text='中止并关闭RLD',width=16,command=self._rld_auto_stop)
        self._rld_auto_stop_button.pack(side='left',padx=2)
        ttk.Label(auto,textvariable=self._rld_auto_status,wraplength=300).pack(fill='x',padx=5,pady=3)
        ttk.Progressbar(auto,variable=self._rld_auto_progress,maximum=NOMINAL_SECONDS).pack(fill='x',padx=5,pady=3)
        self._rld_auto_text=ScrolledText(auto,height=10,width=1,wrap='word',font=('Microsoft YaHei',9),
                                        background='#edf4fc',foreground='#243443',relief='flat',padx=5,pady=5)
        self._rld_auto_text.pack(fill='x',padx=4,pady=3);self._rld_auto_show(self._rld_auto_text_value)
        ttk.Button(auto,text='打开自动结果',command=self._rld_auto_open).pack(anchor='w',padx=5,pady=(2,5))
        pair=ttk.LabelFrame(box,text='两段数据对比 · 直接显示文字结论')
        pair.pack(fill='x',padx=5,pady=6)
        row=ttk.Frame(pair);row.pack(fill='x',padx=3,pady=4)
        self._rld_pair_save_button=ttk.Button(row,text='保存当前为基准',width=17,command=lambda:self._rld_pair_capture('baseline'))
        self._rld_pair_save_button.pack(side='left',padx=2)
        self._rld_pair_compare_button=ttk.Button(row,text='与当前数据对比',width=17,command=lambda:self._rld_pair_capture('compare'))
        self._rld_pair_compare_button.pack(side='left',padx=2)
        self._rld_pair_text=ScrolledText(pair,height=11,width=1,wrap='word',font=('Microsoft YaHei',9),
                                        background='#f1f6f3',foreground='#243443',relief='flat',padx=5,pady=5)
        self._rld_pair_text.pack(fill='x',padx=4,pady=3)
        self._rld_pair_show(self._rld_pair_text_value)
        row=ttk.Frame(pair);row.pack(fill='x',padx=3,pady=(2,5))
        ttk.Button(row,text='重新保存基准',command=self._rld_pair_reset).pack(side='left',padx=2)
        ttk.Button(row,text='打开文字报告',command=self._rld_pair_open).pack(side='left',padx=2)
        ttk.Label(pair,text='保存/对比只读取数据，不会自动切换RLD。',wraplength=300).pack(fill='x',padx=5,pady=(0,4))
        row=ttk.Frame(box);row.pack(fill='x',padx=7,pady=3)
        ttk.Label(row,text='原始PSD通道').pack(side='left')
        names=[f'CH{i} {name}' for i,name in enumerate(self.stream.CHANNELS if hasattr(self.stream,'CHANNELS') else
               ['Fp1','F3','F7','C3','T7','P3','O1','Fz','Fp2','F4','F8','C4','T8','P4','O2','Cz'])]
        ttk.Combobox(row,textvariable=self._rld_channel,values=names,state='readonly',width=13).pack(side='left',padx=4)
        row=ttk.Frame(box);row.pack(fill='x',padx=7,pady=3)
        ttk.Checkbutton(row,text='固定波形比例 ±',variable=self._rld_fixed).pack(side='left')
        ttk.Combobox(row,textvariable=self._rld_scale,values=['100','500','2000','10000','50000'],state='readonly',width=7).pack(side='left')
        ttk.Label(row,text='µV（仅显示限幅）').pack(side='left')
        self._rld_fig=Figure(figsize=(3.8,1.65),dpi=85)
        self._rld_axis=self._rld_fig.add_subplot(111)
        self._rld_axis.set_title('原始PSD · 未陷波',fontsize=9)
        self._rld_axis.set_xlim(1,90);self._rld_axis.set_xlabel('Hz',fontsize=8)
        self._rld_axis.set_ylabel('dB µV²/Hz',fontsize=8)
        self._rld_axis.tick_params(labelsize=7);self._rld_axis.grid(alpha=.2)
        self._rld_axis.axvline(50,ls='--',lw=.7,color='#aa7555');self._rld_axis.axvline(60,ls='--',lw=.7,color='#559988')
        self._rld_psd_line,=self._rld_axis.plot([],[],lw=.9)
        self._rld_fig.subplots_adjust(left=.18,right=.97,bottom=.26,top=.81)
        self._rld_canvas=FigureCanvasTkAgg(self._rld_fig,master=box)
        self._rld_canvas.get_tk_widget().pack(fill='x',padx=4)
        ttk.Label(box,textvariable=self._rld_metrics,wraplength=310,justify='left').pack(fill='x',padx=7,pady=4)
        ttk.Label(box,text='可选：原有三阶段重复性对照',wraplength=310).pack(fill='x',padx=7,pady=(4,0))
        row=ttk.Frame(box);row.pack(fill='x',padx=5,pady=3)
        self._rld_capture_buttons=[]
        for label in ('OFF1','ON','OFF2'):
            button=ttk.Button(row,text='保存 '+label,command=lambda x=label:self._rld_capture(x));button.pack(side='left',padx=2)
            self._rld_capture_buttons.append(button)
        row=ttk.Frame(box);row.pack(fill='x',padx=5,pady=3)
        ttk.Button(row,text='开始新对照',command=self._rld_new_comparison).pack(side='left',padx=2)
        ttk.Button(row,text='打开对照结果',command=self._rld_open_report).pack(side='left',padx=2)
        ttk.Label(box,textvariable=self._rld_capture_note,wraplength=310,justify='left').pack(fill='x',padx=7,pady=4)
        ttk.Label(box,text='两颗芯片接收同一配置，只能读回链首。上述接线确认由操作者提供，软件无法检测第二路输出是否隔离。',
                  wraplength=310,foreground='#9b4522',justify='left').pack(fill='x',padx=7,pady=(0,6))
        self._rld_update_controls()

    def _rld_context(self):
        isolated=bool(self._rld_isolated.get())
        human=not isolated
        return dict(isolated=isolated,human_ack=human,hardware_ack=bool(self._rld_hardware.get()))

    def _rld_context_ready(self):
        return bool(self._rld_engineering_active and self._rld_widget_live(self._rld_engineering_window)
                    and (self._rld_isolated.get() or self._rld_hardware.get()))

    def _rld_source(self):
        return 'DEVICE_BENCH' if self._rld_isolated.get() else 'HUMAN_VALIDATION'

    def _rld_normal_recording(self):
        return bool(getattr(self,'_managed_plugin_busy',False) or getattr(self,'_managed_transport_owned',False) or
                    getattr(self,'plugin_running',False) or getattr(self,'preflight_active',False) or
                    self.stream.recording_status().get('active') or getattr(self,'_busy',False) or getattr(self,'_connecting',False)
                    or self._rld_auto_active)

    def _rld_auto_show(self,text):
        self._rld_auto_text_value=text
        widget=getattr(self,'_rld_auto_text',None)
        if self._rld_widget_live(widget):
            widget.config(state='normal');widget.delete('1.0','end');widget.insert('1.0',text)
            widget.config(state='disabled');widget.yview_moveto(0)

    def _rld_make_automatic(self):
        return AutomaticRldExperiment(ROOT/'rld_auto_experiments',progress=self._rld_auto_events.put)

    def _rld_auto_start(self):
        try:
            self._rld_require_engineering()
            if self._rld_normal_recording():raise ValueError('请先停止其他任务并保存。')
            if not self._rld_context_ready():raise ValueError('真人佩戴请选择对应硬件确认；离体负载请选择离体。')
            snap=self._rld_controller.snapshot();state=snap['state']
            if (snap['busy'] or self._rld_inflight or snap['age']>=4 or snap['error'] or not supported(state)
                    or state.get('rld_fault') or state.get('rld_drive_enabled') is not False):
                raise ValueError('先连接配套固件并确认RLD关闭，再开始自动对照。')
            while not self._rld_auto_events.empty():self._rld_auto_events.get_nowait()
            run=self._rld_make_automatic();mains=int(self._rld_mains.get());context=self._rld_context()
            self._rld_controller.submit('auto_run',function=lambda stream,publish:run.run(stream,publish,mains=mains,**context))
            self._rld_auto=run;self._rld_auto_active=True;self._rld_inflight=True
            self._rld_auto_progress.set(0);self._rld_auto_status.set('自动对照已开始，正在建立记录并关闭RLD……')
            self._rld_auto_show('自动记录进行中。21段全部保留原始数据；完成后按每个开启段的前后关闭基准生成10轮文字结论。')
        except Exception as exc:self._rld_auto_show('未开始：'+str(exc))
        self._rld_update_controls()

    def _rld_auto_stop(self):
        if self._rld_auto_active and self._rld_auto is not None:
            self._rld_auto.cancel.set();self._rld_auto_status.set('正在中止、保存已收到的数据并读回关闭RLD，请稍候……')

    def _rld_auto_open(self):
        import os,sys,webbrowser
        folder=self._rld_auto.folder if self._rld_auto is not None else None
        if folder and folder.is_dir():
            if sys.platform=='win32':os.startfile(folder)
            else:webbrowser.open(folder.resolve().as_uri())
        else:self._notice('还没有自动对照结果。')

    def _rld_auto_complete(self,result,error):
        self._rld_auto_active=False
        confirmed=bool(result and result.get('off_confirmed'))
        if error:
            self._rld_auto_show('自动对照未完成：'+error+'\n关闭状态未确认，请断电。')
            self._rld_auto_status.set('实验未开始或异常退出｜RLD状态未确认')
        else:
            self._rld_auto_show(result['text'])
            self._rld_auto_status.set(('实验完成' if result['complete'] else '实验未完成，部分数据已保留')+
                                      ('｜RLD已读回关闭' if confirmed else '｜关闭状态未知，请断电'))
            if result['complete']:self._rld_auto_progress.set(NOMINAL_SECONDS)
            self._notice('自动对照结果：'+result['folder'])
        if self._rld_deferred:
            target=self._rld_deferred;self._rld_deferred=None
            if not confirmed:
                if target=='close':
                    messagebox.showwarning('关闭状态未知','未确认RLD关闭，请断电。已保存的结果保留。',parent=self)
                    self._rld_finish_close();return True
                self._notice('自动对照已停止，但未确认RLD关闭；请断电后重连。')
            elif target=='close':self._rld_finish_close();return True
            elif target=='engineering_close':self._rld_finish_engineering_close()
            elif target=='disconnect':super().disconnect_device()
            elif target=='connect':super().connect_device()
        return False

    def _rld_command(self,action):
        if self._rld_auto_active:
            if action=='off':return self._rld_auto_stop()
            return self._notice('自动对照进行中，请使用“中止并关闭RLD”。')
        try:
            if action=='on':self._rld_require_engineering()
            if self._rld_normal_recording() and action!='off':raise ValueError('请先停止任务并保存，再操作RLD。')
            if action=='on' and not self._rld_context_ready():raise ValueError('请按实际场景确认RLD连接条件。')
            self._rld_controller.bind(self.stream)
            seconds=int(self._rld_seconds.get()) if action=='on' else 120
            if action=='on' and not 10<=seconds<=180:raise ValueError('自动关闭时间为10～180秒。')
            kwargs=dict(seconds=seconds,**self._rld_context()) if action=='on' else {}
            self._rld_controller.submit(action,**kwargs);self._rld_inflight=True
            self._rld_status.set('RLD：命令已发送，等待扫描边界执行与寄存器读回……')
        except Exception as exc:self._notice(str(exc))
        self._rld_update_controls()

    def _rld_isolation_changed(self):
        # A changed declaration cannot relabel a running experiment. Stop and retain its original plan.
        if self._rld_auto_active:return self._rld_auto_stop()
        if True:
            state=self._rld_controller.snapshot()['state']
            if state.get('rld_drive_enabled') or state.get('rld_requested_on'):
                self._rld_command('off')

    def _rld_capture(self,label):
        try:
            self._rld_require_engineering()
            if not self._rld_context_ready():raise ValueError('请先确认实际采集场景。')
            if self._rld_normal_recording():raise ValueError('请先停止其他任务并保存。')
            mains=int(self._rld_mains.get());session=self._rld_comparison;source=self._rld_source()
            self._rld_controller.submit('capture',function=lambda stream,state:session.capture(label,stream,state,mains,source=source))
            self._rld_inflight=True;self._rld_capture_note.set('正在后台校验窗口、保存原始EG23并计算功率……')
        except Exception as exc:self._notice(str(exc))
        self._rld_update_controls()

    def _rld_pair_show(self,text):
        self._rld_pair_text_value=text
        widget=getattr(self,'_rld_pair_text',None)
        if self._rld_widget_live(widget):
            widget.config(state='normal');widget.delete('1.0','end');widget.insert('1.0',text)
            widget.config(state='disabled');widget.yview_moveto(0)

    def _rld_pair_capture(self,action):
        try:
            self._rld_require_engineering()
            if self._rld_normal_recording():raise ValueError('请先停止其他任务并保存。')
            self._rld_controller.bind(self.stream)
            session=self._rld_pair;mains=int(self._rld_mains.get());isolated=bool(self._rld_isolated.get());source=self._rld_source()
            function=session.save_baseline if action=='baseline' else session.compare_current
            self._rld_controller.submit('pair_'+action,function=lambda stream,state:function(stream,state,mains,isolated,source=source))
            self._rld_inflight=True;self._rld_pair_show('正在读取当前状态、校验原始窗口并计算，请稍候……')
        except Exception as exc:self._rld_pair_show('未完成：'+str(exc))
        self._rld_update_controls()

    def _rld_pair_reset(self):
        if self._rld_inflight or self._rld_controller.snapshot()['busy']:return self._notice('请等待当前操作完成。')
        self._rld_pair=PairComparison(ROOT/'rld_pair_comparisons')
        self._rld_pair_show('已清除本轮基准。先点“保存当前为基准”；之前保存的文件保留。')
        self._rld_update_controls()

    def _rld_pair_open(self):
        import os,sys,webbrowser
        path=self._rld_pair.latest_result
        if path and path.is_file():
            if sys.platform=='win32':os.startfile(path)
            else:webbrowser.open(path.resolve().as_uri())
        else:self._notice('还没有完成两段数据比较。')

    def _rld_new_comparison(self):
        if self._rld_controller.snapshot()['busy']:return self._notice('当前操作完成后才能开始新对照。')
        self._rld_comparison=SnapshotComparison(ROOT/'rld_windows')
        self._rld_capture_note.set('新对照：先关闭RLD，稳定后保存OFF1；已有文件保留。')
        self._rld_update_controls()

    def _rld_open_report(self):
        import webbrowser
        folder=self._rld_comparison.folder
        if folder and (folder/'report.html').exists():webbrowser.open((folder/'report.html').resolve().as_uri())
        else:self._notice('还没有保存本轮窗口。')

    def _rld_update_controls(self):
        if not hasattr(self,'_rld_on_button') or not self._rld_widget_live(self._rld_on_button):return
        snap=self._rld_controller.snapshot();state=snap['state'];connected=self.stream.snapshot().get('connected')
        capable=supported(state or self.stream.status);idle=not snap['busy'] and not self._rld_inflight
        fresh=snap['age']<4 and not snap['error'];free=not self._rld_normal_recording()
        self._rld_on_button.config(state='normal' if connected and capable and fresh and idle and free and self._rld_context_ready()
                                   and not state.get('rld_fault') and state.get('rld_drive_enabled') is False else 'disabled')
        for button in (self._rld_off_button,self._rld_read_button):
            button.config(state='normal' if (self._rld_auto_active and button is self._rld_off_button)
                          or connected and capable and idle and (free or button is self._rld_off_button) else 'disabled')
        count=len(self._rld_comparison.stages)
        for i,button in enumerate(self._rld_capture_buttons):
            expected=i==1
            button.config(state='normal' if connected and capable and fresh and idle and free and self._rld_context_ready()
                          and count==i and state.get('rld_drive_enabled') is expected and not state.get('rld_fault') else 'disabled')
        pair_ready=connected and capable and fresh and idle and free and not state.get('rld_fault')
        self._rld_pair_save_button.config(state='normal' if pair_ready else 'disabled')
        baseline=self._rld_pair.baseline
        self._rld_pair_compare_button.config(state='normal' if pair_ready and baseline is not None
                                              and state.get('rld_drive_enabled') is not baseline['rld_on'] else 'disabled')
        self._rld_mains_combo.config(state='readonly' if count==0 and baseline is None and idle else 'disabled')
        self._rld_auto_start_button.config(state='normal' if pair_ready and self._rld_context_ready()
                                           and state.get('rld_drive_enabled') is False else 'disabled')
        self._rld_auto_stop_button.config(state='normal' if self._rld_auto_active else 'disabled')
        self._rld_seconds_spin.config(state='disabled' if self._rld_auto_active else 'normal')

    def _rld_tick(self):
        if self._rld_controller is None:return
        self.after(100,self._rld_tick)
        # The managed recorder has stopped/joined this controller before taking
        # ownership. Never rebind it or consume its stale events during capture.
        if getattr(self,'_managed_transport_owned',False):return
        self._rld_controller.bind(self.stream)
        connection=getattr(self.stream,'connection_id',None)
        if self._rld_bound_connection is not None and connection!=self._rld_bound_connection:
            self._rld_hardware.set(False);self._rld_isolated.set(False)
        self._rld_bound_connection=connection
        try:
            while True:
                action,result,error=self._rld_controller.events.get_nowait()
                if action!='poll':self._rld_inflight=False
                if action=='auto_run':
                    if self._rld_auto_complete(result,error):return
                elif error:
                    if action!='poll':self._notice('RLD操作未确认：'+error);self._rld_capture_note.set(error)
                    if action.startswith('pair_'):self._rld_pair_show('未完成：'+error)
                    if self._rld_deferred:
                        target=self._rld_deferred;self._rld_deferred=None
                        if target=='close':
                            messagebox.showwarning('关闭状态未知','未能确认RLD关闭，请断电。固件正常运行时最多180秒自动关闭。',parent=self)
                            self._rld_finish_close();return
                        self._notice('未确认关闭RLD，暂不重连/断开。请断电后重试。')
                elif action.startswith('pair_'):
                    self._rld_pair_show(result['text'])
                    self._notice('两段对照数据已保存：'+result['folder'])
                elif action=='capture':
                    self._rld_capture_note.set(result['stage']+'已保存；'+result['verdict']+'\n'+result['folder'])
                elif action!='poll':
                    self._notice('RLD命令已读回确认；只覆盖链首芯片。')
                    if self._rld_deferred and action=='off':
                        target=self._rld_deferred;self._rld_deferred=None
                        if target=='close':self._rld_finish_close();return
                        if target=='engineering_close':self._rld_finish_engineering_close()
                        if target=='disconnect':super().disconnect_device()
                        if target=='connect':super().connect_device()
        except queue.Empty:pass
        if self._rld_deferred=='engineering_close' and not self._rld_auto_active:
            pending=self._rld_controller.snapshot()
            if not pending['busy'] and not self._rld_inflight:
                self._rld_close_engineering()
        try:
            while True:
                progress=self._rld_auto_events.get_nowait()
                if self._rld_auto_active and not self._rld_auto.cancel.is_set():
                    seconds=int(progress['remaining_s']);mode='开启' if progress['on'] else '关闭'
                    self._rld_auto_status.set(f"第{progress['segment']}/21段｜RLD{mode}｜{progress['phase']}\n"
                                              f"计划剩余{seconds//60}分{seconds%60:02d}秒｜已记录{progress['frames']}帧")
                    self._rld_auto_progress.set(progress['elapsed_s'])
        except queue.Empty:pass
        snap=self._rld_controller.snapshot();state=snap['state'];device=self.stream.snapshot()
        if not self._rld_inflight or self._rld_auto_active:
            if not device.get('connected'):text='RLD：设备未连接，当前状态未知。'
            elif not supported(state or self.stream.status):text='RLD：旧固件仅可预览；请先刷本包运行时控制固件。'
            elif snap['error'] or snap['age']>=4:text='RLD：状态未知／超时；不能把旧读回当作已关闭。'
            else:
                mode='故障锁定' if state.get('rld_fault') else '开启' if state.get('rld_drive_enabled') else '关闭'
                remaining=max(0,(state.get('rld_deadline_us',0)-state.get('uptime_us',0))/1e6-snap['age']) if state.get('rld_drive_enabled') else 0
                read_age=max(0,(state.get('uptime_us',0)-state.get('rld_read_at_us',0))/1e6+snap['age'])
                scene="离体负载" if self._rld_isolated.get() else "真人佩戴"
                text=f"RLD：{mode}｜场景：{scene}（操作者选择）｜链首读回0x{state.get('rld_head_readback',0):02X}"
                if remaining:text+=f'｜约{remaining:.0f}秒后关闭'
                text+=f'\n最近寄存器读回距今{read_age:.1f}秒；只读取链首。'
            self._rld_status.set(text)
        self._rld_update_controls()
        # An in-flight ON may finish after the operator unticks the bench declaration.
        state_now=self._rld_controller.snapshot()
        if (not self._rld_context_ready() and not state_now['busy'] and not self._rld_inflight
                and (state_now['state'].get('rld_drive_enabled') or state_now['state'].get('rld_requested_on'))):
            self._rld_command('off')
        if self._rld_engineering_active and time.monotonic()-self._rld_metric_time>=1:
            self._rld_metric_time=time.monotonic();self._rld_refresh_psd(snap,device)

    def _rld_refresh_psd(self,control,device):
        if not hasattr(self,'_rld_canvas') or not self._rld_widget_live(self._rld_canvas.get_tk_widget()):return
        try:
            if not device.get('connected') or device.get('age_s',999)>1 or control['age']>=4 or control['error']:
                raise ValueError('等待新数据和可靠的设备状态。')
            ch=int(self._rld_channel.get().split()[0][2:])
            metrics=live_metrics(self.stream.rld_window(),control['state'],ch)
            self._rld_psd_line.set_data(metrics['f'],metrics['psd_db'])
            visible=(metrics['f']>=1)&(metrics['f']<=90)
            low=float(np.min(metrics['psd_db'][visible]));high=float(np.max(metrics['psd_db'][visible]))
            self._rld_axis.set_ylim(low-3,max(low+10,high+3))
            self._rld_metrics.set(f"CH{ch}｜实际{metrics['fs']:.2f}Hz｜{metrics['frames']}帧\n"
                                  f"50Hz功率 {metrics['p50']:.2f} µV²；60Hz {metrics['p60']:.2f} µV²\n"
                                  f"近满量程 {metrics['near_pct']:.2f}%（无陷波；不是接触阻抗）")
        except Exception as exc:
            self._rld_psd_line.set_data([],[]);self._rld_metrics.set('PSD：'+str(exc))
        self._rld_canvas.draw_idle()

    def refresh_quality(self,snap,status):
        super().refresh_quality(snap,status)
        if (not self._rld_engineering_active or self._rld_controller is None
                or not self._rld_fixed.get() or not hasattr(self,'quality_lines')):return
        try:
            if not self._rld_widget_live(self.quality_canvas.get_tk_widget()):return
            gain=status.get('afe_pga_gain');fs=snap.get('fps')
            if not isinstance(gain,(int,float)) or gain<=0 or not isinstance(fs,(int,float)) or fs<=0:return
            scale_uv=2.5e6/(gain*8388607)
            limit=max(1,float(self._rld_scale.get())/scale_uv)
            for ch,arr in enumerate(snap['data']):
                if len(arr):
                    dev=arr-np.median(arr);x=np.arange(-len(arr)+1,1)/fs
                    self.quality_lines[ch].set_data(x,np.clip(dev/limit,-1,1)*.42+15-ch)
            self.quality_ax.set_title(f'原始波形固定比例 ±{self._rld_scale.get()}µV｜显示限幅、逐通道去中位数',fontsize=9)
            self.quality_canvas.draw_idle()
        except (ValueError,tk.TclError):pass

    def _v191_check_device_human_mode(self):
        if self._rld_engineering_active:
            self._notice('请先结束独立工程诊断并确认RLD关闭，再开始正式任务。');return False
        if self._rld_auto_active:
            self._notice('自动RLD对照正在运行，不能同时开始普通任务。');return False
        if self._rld_controller is not None:
            if self._rld_isolated.get() or self._rld_inflight or not self._rld_controller.formal_allowed(self.stream):
                self._notice('离体对照期间或RLD关闭未可靠确认，不能开始人体/任务记录。先关闭、读回并退出离体模式。')
                return False
            if self._rld_comparison.stages:self._rld_new_comparison()
            if self._rld_pair.baseline is not None:self._rld_pair_reset()
        return super()._v191_check_device_human_mode()

    def _rld_cleanup_before(self,action):
        if self._rld_controller is None:return False
        if self._rld_auto_active:
            self._rld_deferred=action;self._rld_auto_stop();return True
        self._rld_controller.bind(self.stream)
        if supported(self.stream.status) and not self._rld_controller.formal_allowed(self.stream):
            if not self.stream.snapshot().get('connected'):
                if action=='close':
                    messagebox.showwarning('设备已断开','无法确认RLD当前状态，请断电。固件正常时最多180秒自动关闭。',parent=self)
                    self._rld_finish_close();return True
                self._notice('旧连接已断开，无法确认RLD状态；请断电。正在处理连接操作。')
                return False
            if self._rld_controller.snapshot()['busy']:
                self._notice('正在确认RLD操作，完成后再关闭或重连。');return True
            self._rld_deferred=action;self._rld_command('off')
            if not self._rld_inflight:self._rld_deferred=None
            return True
        return False

    def disconnect_device(self):
        if self._rld_auto_active:self._rld_cleanup_before('disconnect');return
        if self._rld_normal_recording():return super().disconnect_device()
        if self._rld_cleanup_before('disconnect'):return
        return super().disconnect_device()

    def connect_device(self):
        if self._rld_auto_active:self._rld_cleanup_before('connect');return
        if self._rld_normal_recording():return super().connect_device()
        if self._rld_cleanup_before('connect'):return
        return super().connect_device()

    def _close_now(self):
        if self._rld_cleanup_before('close'):return
        return self._rld_finish_close()

    def choose_task(self,name):
        if self._rld_auto_active:return self._notice('自动对照进行中，不能更改采集布局。')
        return super().choose_task(name)

    def _rld_finish_close(self):
        if self._rld_controller is not None:self._rld_controller.stop()
        # Cancel scheduling only. after_cancel() on the root would delete a
        # child widget's Tcl callback without removing that child's ownership
        # entry, causing a second deletion when matplotlib/Tk widgets die.
        for timer in self.tk.call('after','info'):
            try:self.tk.call('after','cancel',timer)
            except tk.TclError:pass
        return super()._close_now()
