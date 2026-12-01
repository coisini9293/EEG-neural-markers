# -*- coding: utf-8 -*-
"""Fast, hardware-free V19.1 engineering self-test. Safe for Windows CMD."""
from pathlib import Path
import sys, importlib.util
import numpy as np
from eeg_v191_schedule import allocate
from eeg_v191_qc import evaluate_session

ROOT=Path(__file__).resolve().parent

def plugin(name):
    file=ROOT/'eeg_plugins'/name
    spec=importlib.util.spec_from_file_location('v191_selftest_'+name[:-3],file)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def main():
    p=[allocate(f'P{x:03d}','2026-10-17',1,seed=234567) for x in range(1,6)]
    assert len({tuple(z['task_order']) for z in p})==5
    assert len({z['music_condition'] for z in p})==2
    d=np.random.default_rng(4).integers(-100,100,(2500,16),dtype=np.int32)
    d[500:2250,7]=-8388608
    ev=[{'code':'FOCUS','start_frame':0,'end_frame':2500,'analyze':True}]
    assert evaluate_session(d,ev)['overall_engineering_decision']=='REJECT'
    digit=plugin('PLUGIN_FocusDigitCount_V5_FIELD.py')
    for order in ('PASSIVE_FIRST','ACTIVE_FIRST'):
        digit.set_task_order(order,567)
        codes=[r['code'] for r in digit.build_protocol(True)]
        assert codes.index('FEEDBACK')==codes.index('FOCUS')+1
        assert (codes.index('PASSIVE_DIGITS')<codes.index('FOCUS'))==(order=='PASSIVE_FIRST')
    for item in sorted((ROOT/'eeg_plugins').glob('*.py')):
        m=plugin(item.name)
        assert m.PLUGIN_INFO['layout']=='广域脑电', item
        assert 'Pz' not in m.PLUGIN_INFO.get('required_channels',[]),item
    print('PASS: 5人随机顺序分配、A/B、触轨质控、数字两种顺序、六插件布局与源码导入')
    print('注意：这不是Windows双屏/音乐播放/固件/人体采集的实机验收。')

if __name__=='__main__':main()
