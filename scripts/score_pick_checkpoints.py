"""Evaluate the shared initialization and saved Pick students on one fixed prompt set."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--initialization', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--prompt-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, nargs='+', default=list(range(4000, 5001, 100)))
    parser.add_argument('--num-samples', type=int, default=512)
    args = parser.parse_args()
    scripts = Path(__file__).resolve().parent
    rows = []
    for step in sorted(set(args.steps)):
        checkpoint = args.initialization if step == 4000 else args.checkpoints / f'checkpoint-step-{step:06d}'
        identity = json.loads((checkpoint / 'state.json').read_text())
        if identity['global_step'] != step:
            raise ValueError(f'Expected step {step} in {checkpoint}')
        dest = args.output_dir / f'checkpoint-step-{step:06d}'
        subprocess.run([sys.executable, str(scripts/'sample.py'), '--checkpoint', str(checkpoint),
                        '--checkpoint-method', identity['method'], '--config', args.config,
                        '--prompt-dir', str(args.prompt_dir), '--output-dir', str(dest), '--seed', '42',
                        '--num-samples', str(args.num_samples), '--nfe', '4'], check=True)
        subprocess.run([sys.executable, str(scripts/'evaluate.py'), '--input-dir', str(dest/'4nfe'),
                        '--metrics', 'pickscore', 'clipscore', 'hpsv2'], check=True)
        values = json.loads((dest/'4nfe/average_scores.json').read_text())['4nfe']
        if values['num_samples'] != args.num_samples:
            raise ValueError('The validation set is smaller than the requested budget')
        rows.append(dict(step=step, **values, training_scale_sum=values['pickscore']/26 + values['clipscore'] + values['hpsv2']))
    candidates = [row for row in rows if row['step'] != 4000]
    winner = max(candidates, key=lambda row: (round(row['training_scale_sum'], 6), -row['step'])) if candidates else None
    dest = args.output_dir / 'pick-selection.json'
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps({'results': rows, 'selected_step': winner and winner['step']}, indent=2))
    tmp.replace(dest)


if __name__ == '__main__':
    main()
