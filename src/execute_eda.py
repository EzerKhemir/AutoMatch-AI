"""Execute and validate EDA using a project-local Jupyter kernel."""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
for key, relative in {'JUPYTER_CONFIG_DIR': '.jupyter/config',
                      'JUPYTER_DATA_DIR': '.jupyter/data',
                      'JUPYTER_RUNTIME_DIR': '.jupyter/runtime',
                      'IPYTHONDIR': '.jupyter/ipython',
                      'MPLCONFIGDIR': '.mplconfig'}.items():
    os.environ[key] = str(ROOT / relative)
    (ROOT / relative).mkdir(parents=True, exist_ok=True)
os.environ['MPLBACKEND'] = 'module://matplotlib_inline.backend_inline'
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
import nbformat
from nbclient import NotebookClient

kernel_root = ROOT / '.jupyter/kernels'
kernel = kernel_root / 'automatch'
kernel.mkdir(parents=True, exist_ok=True)
(kernel / 'kernel.json').write_text(json.dumps({'argv': [sys.executable, '-m', 'ipykernel_launcher',
    '-f', '{connection_file}'], 'display_name': 'AutoMatch AI local', 'language': 'python'}), encoding='utf-8')
path = ROOT / 'notebooks/AutoMatch_AI.ipynb'
nb = nbformat.read(path, as_version=4)
nbformat.validate(nb)
before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'data/raw').iterdir() if p.is_file()}
manager = KernelManager(kernel_name='automatch',
    connection_file=str(ROOT / '.jupyter/runtime/kernel-automatch.json'),
    kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
client = NotebookClient(nb, km=manager, timeout=900, resources={'metadata': {'path': str(ROOT)}},
                        allow_errors=False)
try:
    client.execute()
finally:
    nbformat.write(nb, path)
nbformat.validate(nb)
code = [c for c in nb.cells if c.cell_type == 'code']
assert all(c.execution_count is not None for c in code)
assert not any(o.output_type == 'error' for c in code for o in c.outputs)
after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'data/raw').iterdir() if p.is_file()}
assert before == after, 'Raw files changed during execution'
verification = {'notebook_schema_valid': True, 'code_cells_executed': len(code),
                'error_outputs': 0, 'raw_hashes_unchanged': before == after,
                'figures': sum('image/png' in o.get('data', {}) for c in code for o in c.outputs)}
if any(c.get('id', '').startswith('mission003') for c in nb.cells):
    from datetime import datetime, timezone
    evidence = ROOT / 'reports/results/notebook_runs'
    evidence.mkdir(parents=True, exist_ok=True)
    verification['notebook_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    verification['reason'] = 'Full existing notebook execution, including authorized appended missions; earlier verification retained unchanged'
    verification['missions'] = [m for m in ['mission003', 'mission004', 'mission005'] if any(c.get('id', '').startswith(m) for c in nb.cells)]
    output = evidence / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
else:
    output = ROOT / 'data/notebook_verification.json'
output.write_text(json.dumps(verification, indent=2), encoding='utf-8')
print(json.dumps(verification, indent=2))
