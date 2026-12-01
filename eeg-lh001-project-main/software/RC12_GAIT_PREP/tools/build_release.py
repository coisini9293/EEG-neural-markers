"""Refresh manifests and optionally create a verified offline ZIP after validation.

No user sessions, virtual environments, caches, or host logs are released.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

RELEASE = 'RC12_UNIFIED_1.4.0_20261112'
UPSTREAM = 'c332d9ce2a3f5a40b1ec5830bf43e37af5a22502'
PYTHON_FOLDERS = {'alpha_audio', 'eeg_plugins', 'music'}
ROOT_FOLDERS = {'Arduino', 'Python', 'offline', 'tests', 'tools', 'validation'}
SKIP_NAMES = {'__pycache__', '.pytest_cache', '.venv', '.matplotlib_cache', 'startup_error.log',
              'eeg_wear_confirmations.json', 'music_cpt_settings.json', 'sleep_music_files.json',
              'ankle_mi_settings.json', 'gaitprep_task_preferences.json'}
SKIP_SUFFIXES = {'.pyc', '.pyo', '.part', '.tmp'}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def included(root, path):
    parts = path.relative_to(root).parts
    if any(part in SKIP_NAMES or part.startswith('.venv') for part in parts): return False
    if path.suffix.lower() in SKIP_SUFFIXES: return False
    if len(parts) == 1:
        return path.suffix.lower() in {'.json', '.md', '.txt', '.bat'}
    if parts[0] not in ROOT_FOLDERS: return False
    if parts[0] == 'Python' and len(parts) > 2 and parts[1] not in PYTHON_FOLDERS: return False
    return True


def files(root):
    return sorted(p for p in root.rglob('*') if p.is_file() and included(root, p))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def verify_wheels(root):
    offline = root / 'offline'
    manifest = json.loads((offline / 'WHEEL_MANIFEST.json').read_text(encoding='utf-8'))
    if sha256(root / 'Python/requirements-offline.txt') != manifest['requirements_sha256']:
        raise ValueError('requirements-offline.txt differs from the wheel manifest')
    if not {'cp311', 'cp312'} <= set(manifest['variants']):
        raise ValueError('Both Windows Python 3.11 and 3.12 variants are required')
    checked = set()
    for variant in manifest['variants'].values():
        for relative, digest in variant.items():
            path = (offline / relative).resolve()
            if not path.is_relative_to(offline.resolve()): raise ValueError('Unsafe wheel path')
            if not path.is_file() or sha256(path) != digest:
                raise ValueError('Missing or altered wheel: ' + relative)
            checked.add(relative)
    return checked


def plugin_identity(path):
    """Read constant plugin identity without executing a plugin at build time."""
    module = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    info = next((node.value for node in module.body if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == 'PLUGIN_INFO'
                         for target in node.targets)), None)
    if isinstance(info, ast.Dict):
        fields = {ast.literal_eval(key): value for key, value in zip(info.keys, info.values)}
    elif isinstance(info, ast.Call) and isinstance(info.func, ast.Name) and info.func.id == 'dict':
        fields = {keyword.arg: keyword.value for keyword in info.keywords}
    else:
        raise ValueError('PLUGIN_INFO must declare a static dictionary: ' + path.name)
    identity = ast.literal_eval(fields['id'])
    if not isinstance(identity, str) or not identity:
        raise ValueError('Plugin id must be a nonempty constant string: ' + path.name)
    return identity


def refresh_plugins(py):
    plugins = {}
    identities = set()
    for path in sorted((py / 'eeg_plugins').glob('PLUGIN_*.py')):
        identity = plugin_identity(path)
        if identity in identities:
            raise ValueError('Duplicate plugin identity: ' + identity)
        identities.add(identity)
        plugins[path.name] = dict(id=identity, sha256=sha256(path))
    if not any('gait' in identity for identity in identities):
        raise ValueError('The unified release must include the real gait-preparation plugin')
    write_json(py / 'PLUGIN_RELEASE_MANIFEST.json', dict(release=RELEASE,
        legacy_base_release='R20261022-V20-RC8', extension_release=RELEASE, plugins=plugins))
    return plugins


def refresh(root):
    py = root / 'Python'
    required = ['EEG_Gait_Preparation.py', 'eeg_gaitprep_protocol.py', 'eeg_gaitprep_analysis.py',
                'eeg_gaitprep_longitudinal.py', 'launch.py']
    for name in required:
        if not (py / name).is_file(): raise ValueError('Missing required source: ' + name)
    plugins = refresh_plugins(py)
    release = dict(release=RELEASE, version='1.4.0', protocol_science_version='1.2.0', neural_analysis_version='1.1.0', model_version='1.1.0', instruction_revision='2026-11-12.2', release_date='2026-11-12',
        upstream_main_sha=UPSTREAM, firmware='UNCHANGED RC12',
        baseline_id='RC12_GAIN12_NOTIFY_RLD_OFF_20261110', gain=12,
        reference='ear clip REF; cap AFz/GND RLD', rld='OFF', timing_profile=2,
        default_mapping='wide16_v1', alternate_mapping='motor16_gaitprep_v1_only_if_physically_rewired',
        entry='START_WINDOWS.bat', ui_route='formal unified platform -> 6 plugins -> gait preparation',
        plugin_count=len(plugins), task='cued single-step preparation vs quiet standing',
        rld_engineering_ui='separate diagnostic entry, not part of formal acquisition',
        no_feet_recording=True, no_actuator_output=True,
        classification='fixed offline two-feature cross-day comparison; no online deployment',
        hardware_tested=False, human_protocol_validated=False, physical_screen_onset_measured=False,
        python_support=['Windows x64 Python 3.11 with Tk', 'Windows x64 Python 3.12 with Tk'],
        validation_record='validation/UX_1.4.0_VALIDATION.txt',
        prior_unified_validation='validation/UNIFIED_SOFTWARE_VALIDATION.txt',
        protocol_validation_record='validation/GAIT_SOFTWARE_VALIDATION.txt',
        prior_mi_release_record='RELEASE_MI.json (upstream task, not this release validation)')
    write_json(root / 'RELEASE_GAIT.json', release)
    write_json(root / 'RELEASE_UNIFIED.json', release)
    python_files = {p.relative_to(py).as_posix(): sha256(p) for p in files(root)
        if p.is_relative_to(py) and p.name != 'BUNDLE_MANIFEST.json'}
    write_json(py / 'BUNDLE_MANIFEST.json', dict(release=RELEASE, files=python_files))
    source = {p.relative_to(root).as_posix(): sha256(p) for p in files(root)
        if p.name != 'SOURCE_MANIFEST.json' and p.suffix.lower() != '.whl'}
    excluded = [p.relative_to(root).as_posix() for p in files(root) if p.suffix.lower() == '.whl']
    write_json(root / 'SOURCE_MANIFEST.json', dict(source_release=RELEASE,
        upstream_main_sha=UPSTREAM, files=source, binary_assets_listed_in='offline/WHEEL_MANIFEST.json',
        excluded_binary_assets=excluded, note='Source checksum only; delivery ZIP SHA256 is stored alongside the ZIP.'))
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--zip', dest='zip_path', type=Path, help='New destination ZIP; refuses to overwrite')
    args = parser.parse_args()
    root = args.root.resolve()
    source = refresh(root)
    print('Refreshed runtime/source manifests:', len(source), 'source files')
    if args.zip_path:
        wheels = verify_wheels(root)
        output = args.zip_path.resolve()
        if output.is_relative_to(root): raise ValueError('Place delivery ZIP outside source root')
        if output.exists(): raise FileExistsError('Existing deliverable is preserved: ' + str(output))
        output.parent.mkdir(parents=True, exist_ok=True)
        file_list = files(root)
        with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in file_list:
                archive.write(path, RELEASE + '/' + path.relative_to(root).as_posix())
        with zipfile.ZipFile(output) as archive:
            corrupt = archive.testzip()
            if corrupt: raise ValueError('ZIP integrity failed: ' + corrupt)
        report = dict(release=RELEASE, created_at=datetime.now(timezone.utc).isoformat(),
            filename=output.name, size_bytes=output.stat().st_size, sha256=sha256(output),
            files=len(file_list), wheels=len(wheels), zip_crc_verified=True,
            includes_python_interpreter=False, required_python='Windows x64 3.11/3.12 with Tk',
            hardware_validation=False)
        write_json(output.with_suffix(output.suffix + '.manifest.json'), report)
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
