"""VKG environment configuration: resolve the Ontop CLI path.

Resolution order: the ``ONTOP_CLI_PATH`` env var (set by ``scripts/setup_ontop.sh``
via ``.env.ontop``), then ``ontop`` on ``PATH``, then the project-local vendored
install under ``tools/ontop-cli/``. No machine-specific absolute paths.
"""

import os
import shutil
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

ONTOP_CLI: str | None = (
    os.environ.get("ONTOP_CLI_PATH")
    or shutil.which("ontop")
    or str(_PROJECT_ROOT / "tools" / "ontop-cli" / "ontop")
)
