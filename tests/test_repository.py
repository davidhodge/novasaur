"""Rules that the source files have to follow."""

import ast
import re
import subprocess
from pathlib import Path

import pytest

from novasaur import gaia

ROOT = Path(__file__).resolve().parents[1]
CODEC = Path(gaia.__file__).parent
MODULES = sorted(CODEC.rglob("*.py"))

# These calls may round differently from one processor or library to the next.
LIBRARY_MATHS = re.compile(
    r"np\.(linalg\.(solve|lstsq|svd|pinv|qr|eig|cholesky)|sin|cos|tan|arcsin|arccos|arctan2?|angle|exp|exp2|expm1|log|log2|log10|log1p|hypot|sinc)\b"
)
# The fallback for missing colours was defined with NumPy's functions. Its digest check
# catches a difference, and pack compares the restored file before it saves anything.
NUMPY_MATHS_ALLOWED = {"fallback/errors.py", "fallback/missing_colour.py", "fallback/positions.py", "fallback/times.py"}
BLAS_OR_FUSED = {
    "dot", "matmul", "einsum", "vdot", "inner", "tensordot", "linalg", "interp", "power", "float_power", "cbrt",
    "sinh", "cosh", "tanh", "mean", "average", "std", "var",
}  # fmt: skip


def names(paths):
    return [p.relative_to(CODEC).as_posix() for p in paths]


@pytest.mark.parametrize("path", MODULES, ids=names(MODULES))
def test_predictions_use_portable_maths(path):
    if path.relative_to(CODEC).as_posix() in NUMPY_MATHS_ALLOWED:
        return
    for number, line in enumerate(path.read_text().splitlines(), 1):
        assert not LIBRARY_MATHS.search(line.split("#", 1)[0]), f"line {number}: {line}"


@pytest.mark.parametrize("path", sorted((CODEC / "max").glob("*.py")), ids=lambda p: p.name)
def test_max_avoids_blas_and_fused_loops(path):
    """No BLAS, no complex products, which NumPy may fuse, and no library powers."""
    for node in ast.walk(ast.parse(path.read_text())):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.BinOp):
            assert not isinstance(node.op, ast.MatMult), line
            if isinstance(node.op, ast.Pow) and not isinstance(node.left, ast.Constant):
                # NumPy multiplies for the exponents 1 and 2 only.
                exponents = {n.value for n in ast.walk(node.right) if isinstance(n, ast.Constant)}
                assert exponents & {1, 2}, line
        if isinstance(node, ast.Attribute):
            assert node.attr not in BLAS_OR_FUSED, line
        if isinstance(node, ast.Constant):
            assert not isinstance(node.value, complex), line


@pytest.mark.parametrize("path", MODULES, ids=names(MODULES))
def test_modules_say_what_they_do(path):
    assert ast.get_docstring(ast.parse(path.read_text()))


def test_no_private_paths_or_keys():
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True)
    if listed.returncode:
        pytest.skip("not a git checkout")
    forbidden = re.compile(
        rb"/" + rb"(Users|home|Volumes)/[a-z]|\.ts\.net|BEGIN [A-Z ]*PRIVATE" + rb" KEY|gh[pousr]_[A-Za-z0-9]{32}"
    )
    for name in filter(None, listed.stdout.decode().split("\0")):
        path = ROOT / name
        if path.is_file():
            found = forbidden.search(path.read_bytes())
            assert found is None, f"{found.group(0)!r} in {name}"
