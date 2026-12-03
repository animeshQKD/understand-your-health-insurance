"""Every Python file of the project compiles with warnings treated as errors (a backslash in a docstring,
such as documents\\<key>, is otherwise a DeprecationWarning at the first import only, and a SyntaxError in
a future Python)."""
import glob
import os
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_every_file_compiles_without_warnings():
    files = sorted(glob.glob(os.path.join(ROOT, "*.py")) + glob.glob(os.path.join(ROOT, "tests", "*.py")))
    assert len(files) > 15
    for path in files:
        with open(path, encoding="utf-8") as f:
            source = f.read()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compile(source, path, "exec")
