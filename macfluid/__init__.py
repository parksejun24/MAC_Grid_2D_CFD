from __future__ import annotations

from pathlib import Path


# 이 루트 패키지는 개발 편의용 shim이다.
# editable install을 하지 않은 상태에서도 `import macfluid`가 `src/macfluid` 구현을 찾게 한다.
_src_pkg = Path(__file__).resolve().parent.parent / "src" / "macfluid"
__path__.append(str(_src_pkg))

# 실제 패키지 초기화 코드는 src/macfluid/__init__.py에 있으므로 그 파일을 현재 namespace에서 실행한다.
_src_init = _src_pkg / "__init__.py"
exec(compile(_src_init.read_text(), str(_src_init), "exec"), globals())
