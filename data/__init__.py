"""Data loading and splitting for the Financial PhraseBank sentiment project.

Makes `data` an importable package, so that `data/split.py` can import from
`data/load.py` and the scripts can be run as modules from the repo root:

    python -m data.load
    python -m data.split
"""
