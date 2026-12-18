"""Build a private Kaggle job from committed source, without a Git push."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

p = argparse.ArgumentParser()
p.add_argument('--metadata', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
blob = subprocess.check_output(['git', 'archive', '--format=tar.gz', 'HEAD'])
sha = hashlib.sha256(blob).hexdigest()
# Verify the runner is in the committed source, so the uploaded snapshot is reviewable.
with tarfile.open(fileobj=io.BytesIO(blob), mode='r:gz') as archive:
    assert 'tools/kaggle_train.py' in archive.getnames()
code = f'''import base64, hashlib, io, json, pathlib, subprocess, sys, tarfile
blob = base64.b64decode({base64.b64encode(blob).decode()!r})
assert hashlib.sha256(blob).hexdigest() == {sha!r}
root = pathlib.Path('/kaggle/temp/spark')
root.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(blob), mode='r:gz') as archive:
    archive.extractall(root, filter='data')
out = pathlib.Path('/kaggle/working/spark-results')
out.mkdir(exist_ok=True)
(out / 'source.json').write_text(json.dumps({{'git_revision': {subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()!r}, 'archive_sha256': {sha!r}}}))
subprocess.run([sys.executable, '-u', str(root / 'tools/kaggle_train.py')], check=True)
'''
notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}, 'cells': [{'cell_type': 'markdown', 'id': 'spark-description', 'metadata': {}, 'source': ['# Spark native T4 compression training\n', 'Learned vector codebooks, measured affine projection reconstruction and sensitivity-aware mixed precision. All model math runs in native Rust/PTX. Full nonlinear layer reconstruction remains future work. Serialized ceiling: 3,300,000,000 bytes. Device 0 only.']}, {'cell_type': 'code', 'id': 'spark-training', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': code.splitlines(keepends=True)}]}
a.output.mkdir(parents=True, exist_ok=True)
(a.output / 'spark-training.ipynb').write_text(json.dumps(notebook))
meta = json.loads(a.metadata.read_text())
assert meta['id'] == 'naevui/notebook7f46d35264'
meta.update(code_file='spark-training.ipynb', is_private=True, enable_gpu=True, enable_internet=True, machine_shape='NvidiaTeslaT4')
(a.output / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
print(json.dumps({'source_archive_sha256': sha, 'source_archive_bytes': len(blob), 'job_directory': str(a.output)}))
