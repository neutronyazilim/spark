"""Kaggle orchestration only; all model computation runs in native Spark."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
import urllib.request

ROOT = Path('/kaggle/temp/spark')
OUT = Path('/kaggle/working/spark-results')
OUT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
ENV = dict(os.environ, SPARK_GPU_WEIGHT_BUDGET_BYTES='8000000000', SPARK_CAPTURE_MAX_SAMPLES='128', SPARK_CAPTURE_TAIL_TOKENS='16', SPARK_EVAL_PROFILE='1')
ENV['PATH'] = str(Path.home() / '.cargo/bin') + ':' + ENV['PATH']
STATE = {'started_unix': time.time(), 'phases': [], 'scope': 'native learned vector codebooks and affine projection reconstruction; not full nonlinear layer reconstruction', 'serialized_limit_bytes': 3300000000, 'gpu_use': 'device 0 only; GPU memory is not pooled'}

def save():
    p = OUT / 'status.tmp'
    p.write_text(json.dumps(STATE, indent=2))
    p.replace(OUT / 'status.json')

def run(name, args, extra=None):
    print(f'[{time.strftime("%H:%M:%S")}] {name}', flush=True)
    phase = {'name': name, 'start': time.time(), 'args': list(map(str, args))}
    STATE['phases'].append(phase)
    save()
    env = dict(ENV)
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    with (OUT / f'{name}.stdout.log').open('w') as stdout, (OUT / f'{name}.stderr.log').open('w') as stderr:
        p = subprocess.Popen(list(map(str, args)), env=env, stdout=stdout, stderr=stderr)
        while True:
            try:
                p.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                phase['elapsed_seconds'] = time.time() - phase['start']
                save()
                tail = (OUT / f'{name}.stderr.log').read_bytes()[-1200:].decode(errors='replace').splitlines()
                print(f'[{time.strftime("%H:%M:%S")}] {name}: {phase["elapsed_seconds"]:.0f}s; ' + (tail[-1] if tail else 'running'), flush=True)
    phase.update(returncode=p.returncode, seconds=time.time() - phase['start'])
    save()
    if p.returncode:
        print((OUT / f'{name}.stderr.log').read_text()[-6000:], flush=True)
        raise RuntimeError(f'{name}: exit {p.returncode}')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    run('gpu', ['nvidia-smi', '--query-gpu=name,memory.total,driver_version,compute_cap', '--format=csv'])
    if not (Path.home() / '.cargo/bin/rustc').exists() and shutil.which('rustc') is None:
        installer = ROOT / 'rustup-init.sh'
        urllib.request.urlretrieve('https://sh.rustup.rs', installer)
        run('rust-install', ['sh', installer, '-y', '--profile', 'minimal'])
    version = subprocess.check_output(['rustc', '--version'], env=ENV, text=True).split()[1]
    if tuple(map(int, version.split('.')[:2])) < (1, 88):
        raise RuntimeError('Rust 1.88 or newer is required; update the cloud toolchain')
    run('rust-version', ['rustc', '--version'])
    run('build', ['cargo', 'build', '--release', '--locked', '--bins'])
    run('t4-vector', ['cargo', 'test', '--release', '--locked', '--test', 'cuda_vector', '--', '--ignored', '--nocapture'])
    run('t4-ternary', ['cargo', 'test', '--release', '--locked', '--test', 'cuda_ternary', '--', '--nocapture'])
    assert 'skipping ternary GPU validation' not in (OUT / 't4-ternary.stderr.log').read_text(), 'ternary fixture skipped GPU execution'
    model = ROOT / 'original.gguf'
    url = 'https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/28a7093cc25bc151cc2b284c5570f12ce343fdcf/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf'
    run('download-original', ['curl', '--fail', '--location', '--retry', '5', '--output', model, url])
    assert model.stat().st_size == 5993834848, 'original size mismatch'
    assert digest(model) == '929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe', 'original SHA mismatch'
    ev, vq = ROOT / 'target/release/spark-eval', ROOT / 'target/release/spark-vq'
    held = ROOT / 'research/results/bonsai25-quality33/heldout-texts.json'
    train = ROOT / 'kaggle-calibration.json'
    pairs = [('Compute 6 * 8.', '48.'), ('Write a Python square function.', 'def square(x):\n    return x * x'), ('Translate house to Turkish.', 'ev.'), ('Name a planet.', 'Mars.'), ('What is 12 plus 13?', '25.'), ('Return JSON with count equal to 3.', '{"count": 3}'), ('Name the opposite of cold.', 'Hot.'), ('Complete: water freezes at zero degrees', ' Celsius.')]
    train.write_text(json.dumps([f'<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n{a}<|im_end|>\n' for q, a in pairs]))
    shutil.copy(train, OUT / train.name)
    shutil.copy(held, OUT / held.name)
    run('original-corpus', [ev, 'corpus', model, held, OUT / 'original.jsonl', 'hybrid'])
    for task, question in [('math', 'What is 2 plus 2?'), ('code', 'Write a Python function that adds two numbers.')]:
        prompt = ROOT / f'original-{task}.txt'
        prompt.write_text(f'<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n')
        run('original-' + task, [ev, 'generate', model, prompt, OUT / f'original-{task}.json', 'hybrid', '32'])
    cal = ROOT / 'calibration'
    cal.mkdir(exist_ok=False)
    run('teacher-capture', [ev, 'calibrate', model, train, OUT / 'calibration.json', 'hybrid'], {'SPARK_CAPTURE_DIR': cal})
    selected = json.loads((OUT / 'calibration.json').read_text())['selected_capture_token_count']
    capture_counts = {}
    for path in cal.glob('*.cal'):
        with path.open('rb') as stream:
            magic, cols, rows, reserved = struct.unpack('<8sQQQ', stream.read(32))
        stride = (cols + rows) * 4
        assert magic == b'SPKCAL1\0' and reserved == 0 and stride > 0
        count, remainder = divmod(path.stat().st_size - 32, stride)
        assert remainder == 0 and count == selected, f'{path.name}: unexpected capture count'
        capture_counts[path.name] = count
    assert len(capture_counts) == 400, 'expected all native compressed projections'
    (OUT / 'capture-counts.json').write_text(json.dumps(capture_counts, indent=2))
    candidates = []
    def evaluate(name, archive):
        size = archive.stat().st_size
        assert size <= 3300000000, f'{name}: serialized budget exceeded'
        item = {'name': name, 'bytes': size, 'sha256': digest(archive)}
        STATE.setdefault('candidates', []).append(item)
        save()
        trace = OUT / f'{name}.jsonl'
        run(name + '-corpus', [ev, 'corpus', model, held, trace, 'hybrid'], {'SPARK_VQ_MODEL': archive})
        run(name + '-comparison', [ROOT / 'target/release/spark-research', 'compare-logits', OUT / 'original.jsonl', trace])
        metrics = json.loads((OUT / f'{name}-comparison.stdout.log').read_text())
        item['metrics'] = metrics
        print(json.dumps({'candidate': name, 'bytes': size, **metrics}), flush=True)
        candidates.append((metrics['candidate_perplexity'], name, archive))
        for task, question in [('math', 'What is 2 plus 2?'), ('code', 'Write a Python function that adds two numbers.')]:
            prompt = ROOT / f'{task}.txt'
            prompt.write_text(f'<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n')
            run(name + '-' + task, [ev, 'generate', model, prompt, OUT / f'{name}-{task}.json', 'hybrid', '32'], {'SPARK_VQ_MODEL': archive})
        save()
    base, affine, mixed, boundary = [ROOT / (x + '.svq') for x in ('base', 'affine', 'mixed', 'boundary')]
    run('learn-codebooks', [vq, 'pack', model, base])
    evaluate('base', base)
    run('affine-reconstruct', [vq, 'reconstruct', model, base, cal, affine, '3300000000'])
    evaluate('affine', affine)
    run('sensitivity-mixed', [vq, 'refine', model, affine, cal, OUT / 'affine-reconstruct.stdout.log', mixed, '3300000000', '400'])
    evaluate('mixed', mixed)
    names = ROOT / 'research/results/bonsai25-quality33/exact-boundary-blocks-names.json'
    run('restore-boundaries', [vq, 'restore', model, affine, names, boundary, '3300000000'])
    evaluate('boundary', boundary)
    boundary_fit = ROOT / 'boundary-refitted.svq'
    boundary_mixed = ROOT / 'boundary-mixed.svq'
    run('boundary-reconstruct', [vq, 'reconstruct', model, boundary, cal, boundary_fit, '3300000000'])
    evaluate('boundary-refitted', boundary_fit)
    run('boundary-sensitivity-mixed', [vq, 'refine', model, boundary_fit, cal, OUT / 'boundary-reconstruct.stdout.log', boundary_mixed, '3300000000', '400'])
    evaluate('boundary-mixed', boundary_mixed)
    best = min(candidates)
    retained = [c for c in candidates if c[2].exists()]
    chosen = min(retained)
    temporary = OUT / 'best-retained.svq.partial'
    shutil.copyfile(chosen[2], temporary)
    assert digest(temporary) == digest(chosen[2]), 'persisted archive SHA mismatch'
    temporary.replace(OUT / 'best-retained.svq')
    STATE.update(completed_unix=time.time(), lowest_measured_perplexity_candidate=best[1], retained_candidate=chosen[1], quality_status='measurements only; no quality recovery or speed target asserted')
    save()

try:
    main()
except BaseException as exc:
    STATE['error'] = repr(exc)
    save()
    raise
