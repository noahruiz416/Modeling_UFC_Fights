# Coding map

Read the [repository rules](../AGENTS.md), then choose the row for your change. Consult the [handoff](HANDOFF.md) for current work and the [writing guide](WRITING_STYLE.md) for prose.

| Task | Start here |
| --- | --- |
| Data collection and cleaning | [`ufcdata/source.py`](../ufcdata/source.py), [`ufcdata/clean.py`](../ufcdata/clean.py) |
| Features and predictions | [`ufcdata/features.py`](../ufcdata/features.py), [`ufcdata/model.py`](../ufcdata/model.py) |
| Model comparisons | [`ufcdata/experiments.py`](../ufcdata/experiments.py), [`Docs/Model_Comparison.md`](../Docs/Model_Comparison.md) |
| Prediction history | [`ufcdata/ledger.py`](../ufcdata/ledger.py), [`ledger`](../ledger) |
| Saved predictions and scoring | [`ufcdata/service.py`](../ufcdata/service.py), [`ufcdata/record.py`](../ufcdata/record.py) |
| API and interface | [`ufcdata/api.py`](../ufcdata/api.py), [`ufcdata/web`](../ufcdata/web) |

## Commands

```bash
pip install -e ".[dev]"
pytest
python -m ufcdata update        #downloads data, retrains and adds to the ledger
python -m ufcdata serve         #website and API on http://localhost:8000
python -m ufcdata experiments   #scores every experiment
```

`pytest` does not need the downloaded data. Some tests are skipped without it.
