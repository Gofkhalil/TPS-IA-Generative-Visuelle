"""Téléchargement des chaises ModelNet10, partitions officielles train/test."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import random
import time
from urllib.request import urlopen

BASE = 'https://huggingface.co/datasets/naderalfares/ModelNet10/resolve/main/'
API = 'https://huggingface.co/api/datasets/naderalfares/ModelNet10/tree/main/'


def download_chairs(root, split, limit=None):
    root = Path(root) / 'chair' / split
    root.mkdir(parents=True, exist_ok=True)
    with urlopen(API + 'ModelNet10/chair/' + split + '?limit=1000', timeout=60) as response:
        entries = json.load(response)
    entries = [entry for entry in entries if entry['path'].endswith('.off')]
    random.Random(42).shuffle(entries)
    if limit is not None:
        entries = entries[:limit]
    def download(entry):
        target = root / Path(entry['path']).name
        if target.exists() and target.stat().st_size == entry['size']:
            return target
        for attempt in range(3):
            try:
                with urlopen(BASE + entry['path'], timeout=90) as response:
                    contents = response.read()
                if len(contents) != entry['size']:
                    raise IOError(f'Taille incorrecte : {target.name}')
                target.write_bytes(contents)
                return target
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
        raise RuntimeError(target)
    with ThreadPoolExecutor(max_workers=12) as executor:
        return list(executor.map(download, entries))


if __name__ == '__main__':
    root = Path(__file__).resolve().parent / 'data' / 'ModelNet10'
    for split, count in [('train', 160), ('test', 40)]:
        paths = download_chairs(root, split, count)
        print(split, len(paths), 'fichiers OFF', flush=True)
