import os
from pathlib import Path

# Default location for a traditional repository installation.
_default_root = Path(__file__).resolve().parents[2]

# Allow users to specify an alternative ARES data root.
ARES = str(
    Path(
        os.environ.get("ARES", str(_default_root))
    ).expanduser().resolve()
)