"""Run the tool from a checkout, without installing it: python -I scripts/mcqlint.py run belebele"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mcqlint.cli import main  # noqa: E402

sys.exit(main())
