from __future__ import annotations

from pathlib import Path


_src_pkg = Path(__file__).resolve().parent.parent / "src" / "macfluid"
# Keep source-tree CLI usage working before editable installation.
__path__.append(str(_src_pkg))

_src_init = _src_pkg / "__init__.py"
exec(compile(_src_init.read_text(), str(_src_init), "exec"), globals())
