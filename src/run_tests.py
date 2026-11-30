"""Run pytest and preserve machine-readable test outcomes without extra plugins."""
from datetime import datetime, timezone
from pathlib import Path
import json
import pytest

ROOT = Path(__file__).resolve().parents[1]
class Results:
    def __init__(self):
        self.records = []
    def pytest_runtest_logreport(self, report):
        if report.when == 'call' or report.failed or report.skipped:
            self.records.append({'test': report.nodeid, 'phase': report.when,
                                 'outcome': report.outcome, 'seconds': report.duration,
                                 'detail': str(report.longrepr) if report.failed or report.skipped else None})

if __name__ == '__main__':
    results = Results()
    folder = ROOT / 'reports/results/test_runs'
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    temporary = (ROOT / '.cache' / f'pytest_{stamp}').resolve()
    assert temporary.is_relative_to(ROOT)
    temporary.parent.mkdir(parents=True, exist_ok=True)
    try:
        exit_code = pytest.main([str(ROOT / 'tests'), '-q', '--basetemp', str(temporary),
                                 '-o', f'cache_dir={ROOT / ".cache/pytest_cache"}'], plugins=[results])
    except Exception as error:
        results.records.append({'test': 'pytest runner', 'phase': 'infrastructure',
                                'outcome': 'failed', 'seconds': 0, 'detail': repr(error)})
        exit_code = 3
    payload = {'exit_code': int(exit_code), 'records': results.records,
               'passed': sum(x['outcome'] == 'passed' for x in results.records),
               'failed': sum(x['outcome'] == 'failed' for x in results.records),
               'skipped': sum(x['outcome'] == 'skipped' for x in results.records)}
    path = folder / (stamp + '.json')
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Test evidence:', path.relative_to(ROOT))
    raise SystemExit(exit_code)
