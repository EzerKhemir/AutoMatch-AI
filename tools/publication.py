"""Explicit academic export/staging; no .gitignore is needed or generated."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]

def approved(root):
    paths = json.loads((root / 'publication_allowlist.json').read_text(encoding='utf-8'))['files']
    if len(paths) != len(set(paths)):
        raise ValueError('Duplicate allowlist entries')
    for name in paths:
        p = PurePosixPath(name)
        if p.is_absolute() or '..' in p.parts or chr(92) in name or ':' in name or any(c in name for c in '*?[]'):
            raise ValueError('Unsafe allowlist path: ' + name)
        if any(part in ['.git', '.gitignore', '.venv', '__pycache__', '.pytest_cache', '.codex', '.agents', '.env', '.cache', '.local_dev', '.jupyter', '.mplconfig', 'report_history', 'test_runs', 'notebook_runs'] for part in p.parts):
            raise ValueError('Private path in allowlist: ' + name)
        if p.name.startswith(('MISSION_', '.env', 'credentials', 'client_secret', 'service-account')) or p.name in ['AGENTS.md', 'CODEX.md', 'RAPPORT_BROUILLON.md', 'kaggle.json', 'secrets.toml', 'secrets.json', 'id_rsa', 'id_ed25519'] or p.suffix in ['.key', '.pem', '.p12', '.pfx'] or name.startswith('data/raw/'):
            raise ValueError('Internal document or original data in allowlist: ' + name)
    return paths

def audit(root, require_exact=True):
    paths = approved(root)
    for p in root.rglob('*'):
        if '.git' in p.relative_to(root).parts:
            continue
        if p.is_symlink():
            raise ValueError('Symlinks are not permitted: ' + str(p))
        if p.name == '.gitignore':
            raise ValueError('.gitignore is forbidden, even if untracked')
        if p.is_file() and require_exact and p.relative_to(root).as_posix() not in paths:
            raise ValueError('Unapproved file: ' + p.relative_to(root).as_posix())
    token_patterns = ['-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----', '\\bAKIA[0-9A-Z]{16}\\b', '\\bgh[pousr]_[A-Za-z0-9]{30,}\\b']
    for name in paths:
        p = root / name
        if not p.is_file() or p.is_symlink():
            raise ValueError('Missing or unsafe approved file: ' + name)
        if p.stat().st_size >= 100 * 1024**2:
            raise ValueError('File exceeds ordinary GitHub limit: ' + name)
        if p.suffix in ['.py', '.md', '.json', '.ipynb', '.txt', '.toml']:
            text = p.read_text(encoding='utf-8-sig')
            if any(re.search(pattern, text) for pattern in token_patterns):
                raise ValueError('Possible credential signature; review ' + name)
    for manifest in (root / 'reports/results').rglob('artifact_manifest.json'):
        for relative, expected in json.loads(manifest.read_text(encoding='utf-8')).items():
            p = root / relative.replace(chr(92), '/')
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
                raise ValueError('Scientific checksum mismatch: ' + relative)
    return paths

def main():
    parser = argparse.ArgumentParser(description='Allowlist-only academic publication')
    parser.add_argument('command', choices=['audit', 'export', 'stage'])
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    paths = audit(ROOT)
    if args.command == 'export':
        if args.destination is None:
            parser.error('--destination is required')
        destination = args.destination.resolve()
        if destination.exists() or destination.is_relative_to(ROOT):
            raise ValueError('Use a new destination outside the publication directory')
        destination.mkdir(parents=True)
        for name in paths:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        audit(destination)
        print('Exported', len(paths), 'approved files to', destination)
    elif args.command == 'stage':
        git_root = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=ROOT, text=True).strip()).resolve()
        if git_root != ROOT:
            raise ValueError('Initialize a repository in this publication directory first')
        current = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().strip('\0').split('\0')
        if any(name and name not in paths for name in current):
            raise ValueError('Index contains unapproved files; review before staging')
        subprocess.run(['git', 'add', '--', *paths], cwd=ROOT, check=True)
        staged = set(filter(None, subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')))
        if staged != set(paths):
            raise ValueError('Index does not exactly match allowlist')
        print('Staged exactly', len(paths), 'approved files')
    else:
        print('Audit passed:', len(paths), 'approved files; no .gitignore or extra files')

if __name__ == '__main__':
    main()
