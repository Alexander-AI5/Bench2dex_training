"""Extract original publisher-provided episode success flags and stage-completion totals."""
import csv
import json
from pathlib import Path
import h5py

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    'meta/success', 'meta/demo_eligible', 'meta/success_available',
    'metrics/episode/stable_success', 'metrics/episode/stage_completion_rate',
    'metrics/episode/latched_stage_completion_rate', 'metrics/episode/current_stage_completion_rate',
    'metrics/episode/ever_instant_success', 'metrics/episode/terminated_reason',
]


def main():
    entries = json.loads((ROOT / 'manifests/source.json').read_text())['files']
    with (ROOT / 'diagnostics/source_episode_outcomes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['split', 'path', *FIELDS], lineterminator='\n')
        writer.writeheader()
        for item in entries:
            row = {key: item[key] for key in ('split', 'path')}
            with h5py.File(ROOT / item['path']) as episode:
                for key in FIELDS:
                    value = episode[key][()]
                    row[key] = json.loads(value) if isinstance(value, bytes) else value.item()
            writer.writerow(row)


if __name__ == '__main__':
    main()
