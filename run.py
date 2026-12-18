"""Command-line entry point. No network access or downloads are required."""
from pathlib import Path
import argparse
import hashlib
import os
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'src'))


def integrity():
    lines = (ROOT / 'SHA256SUMS').read_text(encoding='ascii').splitlines()
    for row in lines:
        digest, name = row.split('  ', 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit('Missing or changed file: ' + name)
    print('Verified', len(lines), 'files.', flush=True)


def main():
    tasks = ['verify', 'quick', 'figures', 'convergence', 'spectrum24', 'spectrum48', 'baseline',
             'calibration', 'host', 'spread', 'relay', 'sensitivity', 'management', 'all']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=tasks, default='quick', nargs='?')
    parser.add_argument('--threads', type=int, default=4, help='CPU threads for spatial simulations')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('Use a positive thread count.')
    integrity()
    if args.task == 'verify':
        return
    os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
    import pandas as pd
    import pipeline as a
    a.OUT.mkdir(exist_ok=True)
    if a.solver.HAS_TORCH:
        a.solver.torch.set_num_threads(args.threads)
    elif args.task not in ['figures','quick','spectrum24','spectrum48','convergence','sensitivity']:
        raise SystemExit('Install the CPU version of PyTorch for the spatial simulations.')
    net = a.network()
    tr, te, delta, se, p = a.inputs(net)
    occupied, seed = a.seeds(net, pd.concat([tr, te]), delta)
    commands = {
        'quick': lambda: a.report(net, tr, te, delta, se, occupied, False),
        'figures': lambda: a.report(net, tr, te, delta, se, occupied),
        'convergence': lambda: a.convergence(True),
        'spectrum24': lambda: a.spectra(net, 24), 'spectrum48': lambda: a.spectra(net, 48),
        'baseline': lambda: a.baseline(p), 'calibration': lambda: a.candidates(tr, delta, p),
        'host': lambda: a.disease_free(occupied), 'spread': lambda: a.spread(seed),
        'relay': a.relay, 'sensitivity': a.sensitivity, 'management': lambda: a.management(net, p),
    }
    # Management regenerates the baseline and its end-of-2024 checkpoint.
    queue = [k for k in commands if k not in ('quick','baseline')] if args.task == 'all' else [args.task]
    for task in queue:
        print('Running', task, flush=True)
        commands[task]()
        print('PASS:', task, flush=True)


if __name__ == '__main__':
    main()
