"""Conservative timing exclusions. No clock synchronization or missing samples invented."""
import csv
import json
import re
from pathlib import Path
import numpy as np

def transport_phase_review(folder, events):
    folder=Path(folder)
    with (folder/'sample_timestamps.csv').open(encoding='utf-8',newline='') as fp:
        rows=list(csv.DictReader(fp))
    windows=[]
    if rows:
        arrival=np.array([int(r['host_arrival_mono_ns']) for r in rows],dtype=np.int64)
        device=np.array([int(r['device_start_us']) for r in rows],dtype=np.int64)*1000
        offset=arrival-device;baseline=int(offset.min());excess=offset-baseline
        bad=np.flatnonzero(excess>100_000_000)
        spans=[(int(device[i])+baseline-100_000_000,int(arrival[i])+100_000_000) for i in bad]
        # A silence can matter even when no frame ever arrives afterwards.
        for i in np.flatnonzero(np.diff(arrival)>750_000_000):
            spans.append((int(arrival[i])-100_000_000,int(arrival[i+1])+100_000_000))
        record=json.loads((folder/'transport_record.json').read_text(encoding='utf-8'))
        for e in record.get('connection_end',{}).get('events',[]):
            if e.get('state')=='DISCONNECTED' and e.get('mono_ns',0)>=int(arrival[-1]):
                spans.append((int(arrival[-1])-100_000_000,int(e['mono_ns'])+100_000_000))
        for a,b in sorted(spans):
            if windows and a<=windows[-1][1]:windows[-1][1]=max(b,windows[-1][1])
            else:windows.append([a,b])
    affected=[]
    for e in events:
        a=e.get('start_mono_ns');b=e.get('end_mono_ns')
        if a is None or b is None:continue
        if any(int(a)<=y and int(b)>=x for x,y in windows):affected.append(e['code'])
    # A delayed MI cue invalidates that whole trial, including its task phase.
    trials={m.group(0) for code in affected if (m:=re.match(r'B\d+_T\d+',code))}
    affected=sorted(set(affected)|{e['code'] for e in events if any(e['code'].startswith(t+'_') for t in trials)})
    return dict(affected_phases=affected,windows=windows,
        rule='Conservative host-clock uncertainty windows; affected whole phases get model_label=exclude. MI cue/task share trial exclusion.',
        limitation='Minimum offset is not clock synchronization; excess includes drift. Original samples, phase codes and events are preserved.')
