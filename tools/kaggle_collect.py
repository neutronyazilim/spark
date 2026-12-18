"""Wait for one authorized Kaggle run and collect its measured outputs."""
import argparse
import json
from pathlib import Path
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument('--version', type=int, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--poll-seconds', type=int, default=30)
a = p.parse_args()
if a.version < 1 or not 5 <= a.poll_seconds <= 60:
    p.error('positive version and poll interval in 5..60 seconds required')
ref = f'naevui/notebook7f46d35264/{a.version}'
a.output.mkdir(parents=True, exist_ok=True)

def cli(*args):
    return subprocess.run(['kaggle', 'kernels', *args], capture_output=True, text=True, timeout=180)

previous = None
while True:
    status = cli('status', ref)
    if status.returncode:
        raise SystemExit(status.stderr or status.stdout)
    line = status.stdout.strip()
    if line != previous:
        print(line, flush=True)
        previous = line
    (a.output / 'cli-status.txt').write_text(line + '\n')
    if any(tag in line for tag in ('COMPLETE', 'ERROR', 'CANCEL', 'FAILED')):
        break
    time.sleep(a.poll_seconds)
logs = cli('logs', ref)
(a.output / 'execution.log').write_text(logs.stdout)
(a.output / 'execution-cli.stderr.log').write_text(logs.stderr)
outputs = cli('output', ref, '-p', str(a.output), '--file-pattern', r'.*(json|log)$')
print(outputs.stdout, flush=True)
if outputs.returncode:
    raise SystemExit(outputs.stderr)
status_files = list(a.output.rglob('status.json'))
if len(status_files) != 1:
    raise SystemExit(f'expected one run status artifact, found {len(status_files)}')
state = json.loads(status_files[0].read_text())
summary = {'kernel': ref, 'run': state, 'comparisons': {}, 'generations': {}}
for path in a.output.rglob('*-comparison.stdout.log'):
    summary['comparisons'][path.name.removesuffix('-comparison.stdout.log')] = json.loads(path.read_text())
for path in a.output.rglob('*.json'):
    if path.stem.endswith(('-math', '-code')):
        summary['generations'][path.stem] = json.loads(path.read_text())
(a.output / 'collected-summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps({'error': state.get('error'), 'candidates': state.get('candidates', []), 'completed_unix': state.get('completed_unix')}, indent=2), flush=True)
if state.get('error') or 'COMPLETE' not in line:
    raise SystemExit(1)
