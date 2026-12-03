"""Resolve the ARES data root independently of its installed source."""
import os
from pathlib import Path


def data_root():
    if os.environ.get('ARES'):
        return Path(os.environ['ARES']).expanduser().resolve()
    repository = Path(__file__).resolve().parents[2]
    # Preserve existing source-checkout behavior, not site-packages/input.
    if (repository / 'setup.py').is_file() and (repository / 'input').is_dir():
        return repository
    return Path.home() / '.ares' / 'data'


ARES = str(data_root())
