# Experiment A ACE-Step pre-test freeze

- Frozen at: 2026-12-01 09:06:04 +0800 (Asia/Shanghai / box-local)
- Machine: coisini, GPU: NVIDIA GeForce RTX 4080 (16GB)
- Variant: acestep-v15-xl-turbo
- 本次在 coisini 本机跑，单价是否按 AutoDL 同配置尚未冻结，先记 gen_wall_time_sec / GPU 型号，不猜人民币
- Formal allowed: True
- T stop (overlap or not separable): False
- D stop (overlap or not separable): False
- T1 BPMs: [59.840425531914896, 59.840425531914896, 59.840425531914896, 60.483870967741936, 59.840425531914896]
- T2 BPMs: [80.35714285714286, 80.35714285714286, 80.35714285714286, 80.35714285714286, 80.35714285714286]
- T boxes: {'T1': [59.840425531914896, 70.42050691244239], 'T2': [70.42050691244239, 80.35714285714286], 'gap_bpm': 19.873271889400925}
- D boxes: {'D1': [4.982495106461821, 18.946951089309113], 'D2': [18.946951089309113, 27.257780940116188], 'gap_db': 1.5733283313893693}
- Envelope depths D1/D2: 1.5/10.0
- LUFS target: -23.5

- T boxes after 2 BPM intra-group pad (still non-overlapping): {"T1": [57.840425531914896, 62.483870967741936], "T2": [78.35714285714286, 82.35714285714286], "gap_bpm": 15.873271889400925, "pad_bpm": 2.0, "pad_note": "Intra-group min-max plus 2 BPM margin. Observed T1 59.84-60.48 and T2 80.36; margin does not close the 19.9 BPM inter-class gap. Not a widening to admit failed takes."}
