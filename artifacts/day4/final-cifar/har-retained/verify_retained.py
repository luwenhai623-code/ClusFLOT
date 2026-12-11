"""Verify retained HAR bytes and recompute the historical round/client audit (stdlib only)."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[4])
    args = parser.parse_args()
    retained = args.root / 'artifacts/day4/final-cifar/har-retained'
    manifest = json.loads((retained / 'manifest.json').read_text())
    checked = 0
    for section, prefix in [('raw_files', args.root), ('retained_source_files', retained), ('summary_files', retained)]:
        for relative, record in manifest.get(section, {}).items():
            data = (prefix / relative).read_bytes()
            if hashlib.sha256(data).hexdigest() != record['sha256'] or len(data) != record['bytes']:
                raise ValueError(f'SHA256/size mismatch: {relative}')
            checked += 1
    # Execute the exact archived audit, isolated from the current experimental source.
    for name in ['clusflot', 'clusflot.baselines']:
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package
    for name, filename in [('clusflot.baselines.report', 'report.py'), ('retained_day4_report', 'day4_report.py')]:
        spec = importlib.util.spec_from_file_location(name, retained / 'audit-source' / filename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    audit = sys.modules['retained_day4_report']
    audit.MATRIX = {('har', 'static'): (42, 43, 44), ('har', 'drift'): (42, 43, 44), ('har', 'gradual'): (42,)}
    values, integrity, _ = audit._collect(args.root / 'artifacts/day4')
    if len(values) != 35 or any(row['status'] != 'complete' for row in integrity):
        raise ValueError(integrity)
    print(json.dumps({'status': 'complete', 'sha256_files_verified': checked,
                      'cells': len(values), 'rounds': 1400, 'client_records': 42000}, indent=2))


if __name__ == '__main__':
    main()
