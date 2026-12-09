"""Smoke test: import zeropawn_cpp and verify it exposes version()."""

from pathlib import Path
import tomllib


def test_import():
    import zeropawn_cpp

    v = zeropawn_cpp.version()
    assert isinstance(v, str)
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    expected_version = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert v == expected_version, f"Expected version {expected_version!r}, got {v!r}"
    print(f"zeropawn_cpp.version() = {v}")
