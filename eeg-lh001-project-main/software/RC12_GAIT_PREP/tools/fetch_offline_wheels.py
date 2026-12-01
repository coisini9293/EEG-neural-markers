"""Restore exact upstream wheels from official PyPI; never install or change versions."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download(root, relative, expected):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Manifest path escapes offline directory: ' + relative)
    if path.is_file() and sha256(path) == expected:
        return 'VERIFIED ' + relative
    name, version = path.name.split('-')[:2]
    api = 'https://pypi.org/pypi/{}/{}/json'.format(
        urllib.parse.quote(name), urllib.parse.quote(version))
    with urllib.request.urlopen(api, timeout=45) as response:
        metadata = json.load(response)
    record = next((item for item in metadata['urls'] if item['filename'] == path.name), None)
    if not record or record['digests']['sha256'] != expected:
        raise RuntimeError('Official file is missing or hash differs: ' + path.name)
    url = record['url']
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != 'https' or parsed.hostname != 'files.pythonhosted.org':
        raise RuntimeError('Unexpected wheel host: ' + parsed.netloc)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.whl.part')
    with urllib.request.urlopen(url, timeout=90) as response, temporary.open('wb') as stream:
        for chunk in iter(lambda: response.read(1024 * 1024), b''):
            stream.write(chunk)
    if sha256(temporary) != expected:
        raise RuntimeError('Downloaded file failed SHA256: ' + path.name)
    temporary.replace(path)
    return 'DOWNLOADED ' + relative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve() / 'offline'
    manifest = json.loads((root / 'WHEEL_MANIFEST.json').read_text(encoding='utf-8'))
    entries = {}
    for variant in manifest['variants'].values():
        for path, digest in variant.items():
            if path in entries and entries[path] != digest:
                raise ValueError('Conflicting manifest entries: ' + path)
            entries[path] = digest
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(download, root, path, digest) for path, digest in entries.items()]
        for future in concurrent.futures.as_completed(futures):
            print(future.result(), flush=True)
    print('PASS: {} exact official wheels verified for Python 3.11 and 3.12'.format(len(entries)))


if __name__ == '__main__':
    main()
