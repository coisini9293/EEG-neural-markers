# -*- coding: utf-8 -*-
"""Reproducible, logged study allocation. Not an EEG classifier.
Keeps preflight first. Counterbalance/restrict order within and across sessions.
"""
from __future__ import annotations
import datetime, hashlib, itertools, json, random, secrets
from pathlib import Path

TASKS=('focus_digit_count_v5','focus_redball_v4','music_attention_cpt_v3')
ALL_ORDERS=list(itertools.permutations(TASKS))


def allocate(subject, day=None, run_number=1, mode='BALANCED_RANDOM', seed=None):
    subject=str(subject).upper().strip()
    if not subject or not isinstance(run_number,int) or isinstance(run_number,bool) or not 1<=run_number<=9999:raise ValueError('需要受试者编号，轮次为1到9999')
    day=day or datetime.date.today().isoformat()
    datetime.date.fromisoformat(day)
    mode=mode.upper()
    if mode not in ('BALANCED_RANDOM','RANDOM','FIXED'):
        raise ValueError('mode must be BALANCED_RANDOM, RANDOM, or FIXED')
    # One cohort-day seed is shared by every subject in the same day/run.
    # The caller persists this seed; six permutations are randomly ordered
    # once per cohort-day, and subjects receive different positions.
    if seed is None: seed=secrets.randbits(32)
    seed=int(seed)
    group_rng=random.Random(seed)
    subject_seed=int(hashlib.sha256(
        f'{seed}|{subject}|{day}|{run_number}'.encode('utf-8')).hexdigest()[:12],16)
    rng=random.Random(subject_seed)
    digits=''.join(c for c in subject if c.isdigit())
    sidno=int(digits) if digits else int(hashlib.sha256(subject.encode()).hexdigest()[:8],16)
    if mode=='FIXED':
        order=list(TASKS)
    elif mode=='RANDOM':
        order=list(TASKS);rng.shuffle(order)
    else:
        perms=ALL_ORDERS[:];group_rng.shuffle(perms)
        idx=(sidno-1) % len(perms)
        order=list(perms[idx])
    redball_seed=rng.randrange(1,2**30)
    digit_seed=rng.randrange(1,2**30)
    # By design, parity alternates across consecutive days/visits.
    if mode == 'RANDOM':
        digit_order=rng.choice(('PASSIVE_FIRST','ACTIVE_FIRST'))
        digit_assignment_method='SEEDED_RANDOM'
    elif mode == 'FIXED':
        digit_order='PASSIVE_FIRST'
        digit_assignment_method='FIXED_PASSIVE_FIRST'
    else:
        # Across numbered participants, balanced within a cohort; alternating
        # across consecutive study days / repeated run numbers for a person.
        digit_order='PASSIVE_FIRST' if (sidno + datetime.date.fromisoformat(day).toordinal() + run_number) % 2 == 0 else 'ACTIVE_FIRST'
        digit_assignment_method='COUNTERBALANCED_BY_SUBJECT_DATE_RUN'
    music_condition='A' if ((sidno-1)//2 + datetime.date.fromisoformat(day).toordinal() + run_number) % 2 == 0 else 'B'
    music_order=('AB' if music_condition=='A' else 'BA')
    if mode=='FIXED':music_order='AB'
    elif mode=='RANDOM':music_order=rng.choice(('AB','BA'))
    music_condition=music_order[0]
    return {
        'schema_version':'eeg_v191_plan_v1',
        'subject_id':subject,'day':day,'run_number':run_number,
        'randomization_mode':mode,'allocation_seed':subject_seed,'cohort_day_seed':seed,
        'preflight_first':True,'task_order':order,
        'digit_task_order':digit_order,'digit_order_seed':digit_seed,
        'digit_assignment_method':digit_assignment_method,
        'redball_seed':redball_seed,'redball_scheme':'MIRRORED',
        'music_condition':music_condition,
        'music_session_number':1,
        'music_order':music_order,
        'music_completed_sessions':{},
        'cross_session_balance_note':'A/B balance must be checked and adjusted across visits using study register; each plan alone cannot ensure balance.',
        'order_validity_note':'ACTIVE_FIRST passive condition has target-knowledge carryover, must be reported as a design limitation.',
        'participant_feedback_required':True,
        'completed':{},
        'generated_at':datetime.datetime.now().isoformat(timespec='seconds')
    }


def save_plan(folder,plan):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    p=folder/f"{plan['day']}_{plan['subject_id']}_Run{plan['run_number']:02d}_plan.json"
    if p.exists():raise FileExistsError(f'Plan already exists: {p}')
    p.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    return p
