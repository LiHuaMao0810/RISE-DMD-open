"""Export a minimal inference directory from a trusted training checkpoint."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def export(source, destination):
    state = json.loads((source / 'state.json').read_text())
    if state['method'] not in {'dmd', 'rise_dmd'}:
        raise ValueError('Expected DMD or RISE-DMD weights')
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / 'student'
        stage.mkdir()
        for name in ('state.json', 'student.safetensors'):
            shutil.copyfile(source / name, stage / name)
        stage.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    export(args.source, args.destination)
