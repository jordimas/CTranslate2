"""Compare production wheels using the unchanged pinned harness worker."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
PREVIOUS = ROOT.parent / 'cpu-attention-v2'
VERSIONS = ('master', 'v1', 'v2')
PYTHONS = {v: (ROOT if v == 'master' else PREVIOUS) / f'venv-{v}/bin/python' for v in VERSIONS}
HARNESS = Path('/tmp/ct2-v2-harness/tools/benchmark_encoder_fuse.py')
SHA = '78d5787a368e00f234aebb9e36827bf3d18974d6'
spec = importlib.util.spec_from_file_location('harness', HARNESS)
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')

reference = json.loads((PREVIOUS / 'reference/environment.json').read_text())
audio = PREVIOUS / 'reference/librispeech-60s.f32'
assert digest(audio) == reference['audio_sha256']
assert audio.stat().st_size == 60 * 16000 * 4
assert subprocess.check_output(['git', '-C', str(HARNESS.parent), 'rev-parse', 'HEAD'], text=True).strip() == SHA
env = dict(os.environ, CT2_CPU_FUSED_ATTENTION='1', CT2_VERBOSE='1',
           PYTHONUNBUFFERED='1', PYTHONUTF8='1', HF_HUB_OFFLINE='1')
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    env[key] = '2'
for key in ('PYTHONPATH', 'LD_LIBRARY_PATH', 'CT2_USE_MKL', 'CT2_FORCE_CPU_ISA'):
    env.pop(key, None)
metadata = dict(harness_sha=SHA, harness_sha256=digest(HARNESS),
                reference_run=46432398812, reference_artifact=15394862823,
                audio_sha256=digest(audio), model_revisions=reference['model_revisions'],
                platform=platform.platform(), cpu=subprocess.check_output(['lscpu'], text=True),
                command=sys.argv, cpu_threads=2, fusion={'master': False, 'v1': True, 'v2': True},
                thread_environment={k: v for k, v in env.items() if k.startswith(('CT2_', 'OMP_', 'MKL_', 'OPENBLAS_', 'VECLIB_'))},
                versions={})
expected = sorted(reference['packages'][i] for i in range(len(reference['packages'])) if ' @ ' not in reference['packages'][i])
for version, run, commit in [('master', 46122443775, 'af9cb4e85b0a25f9e8fcf743fca1d3675be4cb3f'),
                             ('v1', 46420723975, '62a5991746ea78899691be3d2f0ef6614c32da8c'),
                              ('v2', 46470253571, '85b9870ba7b75691ca6002ea9504673cfb0d13e7')]:
    python = PYTHONS[version]
    wheel, = ((ROOT if version == 'master' else PREVIOUS) / f'wheels-{version}').glob('*cp312-cp312*')
    packages = subprocess.check_output([str(python), '-m', 'pip', 'freeze'], text=True).splitlines()
    assert sorted(x for x in packages if not x.startswith('ctranslate2')) == expected
    metadata['versions'][version] = dict(run=run, commit=commit, wheel=wheel.name,
        wheel_sha256=digest(wheel), packages=packages,
        python=subprocess.check_output([str(python), '--version'], text=True).strip(),
        library=subprocess.check_output([str(python), '-c', 'import ctranslate2; print(ctranslate2.__file__)'], env=env, text=True).strip())
assert metadata['versions']['v1']['wheel_sha256'] == reference['wheel_sha256']
save(ROOT / 'environment.json', metadata)
records = []
for model in ('medium', 'large-v3'):
    revision = reference['model_revisions'][f'Systran/faster-whisper-{model}']
    model_path = REPO / f'.cache/whisper-models/models--Systran--faster-whisper-{model}/snapshots/{revision}'
    assert (model_path / 'model.bin').is_file()
    for compute in ('int8_float32', 'float32'):
        for pair in range(1, 5):
            outputs = {}
            order = [('master', 'v1', 'v2'), ('v2', 'v1', 'master'), ('master', 'v2', 'v1'), ('v1', 'v2', 'master')][pair - 1]
            for version in order:
                stem = f'{model}-{compute}-pair{pair}-{version}'
                command = [str(PYTHONS[version]), str(HARNESS), '--worker',
                    '--model', model, '--model-path', str(model_path), '--compute-type', compute,
                    '--audio', str(audio), '--duration', '60', '--runs', '1', '--threads', '2',
                    '--language', 'en', '--beam-size', '5']
                print(time.strftime('%Y-%m-%d %H:%M:%S'), 'START', stem, flush=True)
                with (ROOT / f'{stem}.log').open('w') as err:
                    worker_env = dict(env, CT2_CPU_FUSED_ATTENTION='0' if version == 'master' else '1')
                    result = subprocess.run(command, env=worker_env, cwd=ROOT, stdout=subprocess.PIPE,
                                            stderr=err, text=True, check=True)
                (ROOT / f'{stem}.stdout').write_text(result.stdout)
                outputs[version] = json.loads(result.stdout.strip().splitlines()[-1])
                save(ROOT / f'{stem}.json', dict(command=command, **outputs[version]))
                print('DONE', stem, outputs[version]['times'], flush=True)
            records.append(dict(model=model, compute_type=compute, pair=pair, order=order,
                outputs=outputs, identical=len({o['text'] for o in outputs.values()}) == 1,
                comparisons={v: dict(identical=outputs['master']['text'] == outputs[v]['text'],
                    wer=harness.word_error_rate(outputs['master']['text'], outputs[v]['text'])) for v in ('v1', 'v2')}))
            save(ROOT / 'results.json', records)
            print('PAIR', model, compute, pair, 'exact=', records[-1]['identical'], 'comparisons=', records[-1]['comparisons'], flush=True)
        lines = ['| Model | Compute | Master median | V1 median | V2 median | V1 improvement | V2 improvement | Exact |',
                 '|---|---|---:|---:|---:|---:|---:|---:|']
        summary = []
        for m, c in dict.fromkeys((r['model'], r['compute_type']) for r in records):
            group = [r for r in records if (r['model'], r['compute_type']) == (m, c)]
            stats = {}
            for v in VERSIONS:
                times = [r['outputs'][v]['times'][0] for r in group]
                stats[v] = dict(median=statistics.median(times), mean=statistics.mean(times),
                    std=statistics.stdev(times) if len(times) > 1 else 0.0, rtf=statistics.mean(times)/60, times=times)
            improvement = {v: 100*(1-stats[v]['median']/stats['master']['median']) for v in ('v1', 'v2')}
            exact = sum(r['identical'] for r in group)
            summary.append(dict(model=m, compute_type=c, statistics=stats, improvement=improvement, exact=exact))
            lines.append(f"| {m} | {c} | {stats['master']['median']:.2f} | {stats['v1']['median']:.2f} | {stats['v2']['median']:.2f} | {improvement['v1']:+.2f}% | {improvement['v2']:+.2f}% | {exact}/{len(group)} |")
        save(ROOT / 'summary.json', summary)
        (ROOT / 'report.md').write_text('\n'.join(lines)+'\n')
print('COMPLETE', flush=True)
