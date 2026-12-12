"""Restore pinned checkpoints and historical evidence from the public Git snapshot.

Only Python's standard library is needed. Existing files with different bytes are
left intact unless --force is explicitly supplied. No network access is used.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(force=False):
    manifest = json.loads((ROOT / 'artifact_manifest.json').read_text())
    restored = []
    for item in manifest['files']:
        name = item['name']
        if Path(name).name != name or name in ('', '.', '..'):
            raise ValueError('Artifact destination must be a root-level filename')
        packed = ROOT / 'artifacts' / (name + '.gz')
        encoded = packed.read_bytes()
        if len(encoded) != item['gzip_bytes'] or digest(encoded) != item['gzip_sha256']:
            raise ValueError(f'Compressed artifact checksum mismatch: {packed.name}')
        data = gzip.decompress(encoded)
        if len(data) != item['bytes'] or digest(data) != item['sha256']:
            raise ValueError(f'Artifact checksum mismatch: {name}')
        target = ROOT / name
        if target.exists():
            if digest(target.read_bytes()) == item['sha256']:
                restored.append({'name': name, 'status': 'verified'})
                continue
            if not force:
                raise ValueError(f'Existing file differs: {name}; use --force to restore archived bytes')
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=ROOT, prefix='.restore-', delete=False) as out:
                temporary = Path(out.name)
                out.write(data)
            os.replace(temporary, target)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        restored.append({'name': name, 'status': 'restored'})
    return restored


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    print(json.dumps({'files': prepare(args.force)}, indent=2))
