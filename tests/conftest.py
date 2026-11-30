from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


@pytest.fixture(scope='session')
def raw():
    from dataset_audit import load_data
    return load_data(ROOT)[0]


@pytest.fixture(scope='session')
def cleaned(raw):
    from preprocessing import clean_data
    return clean_data(raw)[0]


@pytest.fixture(scope='session')
def latest_result():
    import json
    paths = sorted((ROOT / 'reports/results').glob('mission003_*/results.json'))
    if not paths:
        pytest.skip('Full real-data experiment has not executed yet')
    return json.loads(paths[-1].read_text(encoding='utf-8'))
