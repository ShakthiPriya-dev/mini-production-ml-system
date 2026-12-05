"""Print the final held-out test metrics saved by the training run."""
import json
from pathlib import Path

if __name__ == '__main__':
    path = Path('artifacts/evaluation.json')
    if not path.exists():
        raise SystemExit('Run `python -m src.train` first; evaluation.json is missing.')
    print(json.dumps(json.loads(path.read_text()), indent=2))
