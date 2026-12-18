"""Exécute les notebooks dans leur ordre pédagogique et conserve les sorties."""
from pathlib import Path
import os
import sys
import time
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(ROOT / 'data' / 'huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
os.environ.setdefault('PYTHONUTF8', '1')


def run(path):
    start = time.monotonic()
    nb = nbformat.read(path, as_version=4)
    print(f'\n{path.relative_to(ROOT)}', flush=True)
    def completed(cell, cell_index, execute_reply):
        print(f'  Cellule {cell_index + 1}/{len(nb.cells)} terminée', flush=True)
        temporary = path.with_suffix('.ipynb.tmp')
        nbformat.write(nb, temporary)
        temporary.replace(path)
    client = NotebookClient(nb, timeout=14400, kernel_name='ia-generative-cuda',
                            resources={'metadata': {'path': str(path.parent)}}, on_cell_executed=completed)
    try:
        client.execute()
    finally:
        nbformat.write(nb, path)
    print(f'  OK ({time.monotonic()-start:.1f} s)', flush=True)


if __name__ == '__main__':
    paths = sorted(ROOT.glob('TP*/**/*.ipynb'))
    if len(sys.argv) > 1:
        paths = [p for p in paths if any(s.lower() in str(p.relative_to(ROOT)).lower() for s in sys.argv[1:])]
    if not paths:
        raise SystemExit('Aucun notebook sélectionné.')
    failed = []
    for path in paths:
        try:
            run(path)
        except Exception as exc:
            print(f'  ÉCHEC : {exc}', flush=True)
            failed.append(path.name)
    if failed:
        raise SystemExit('Échecs : ' + ', '.join(failed))
