#!/usr/bin/env python3
"""Dependency-free test runner (pytest also works: the tests are plain functions).

    python tests/run_tests.py            # everything
    python tests/run_tests.py storage    # only modules whose name contains 'storage'
"""
import importlib, os, sys, time, traceback, glob

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
flt = sys.argv[1] if len(sys.argv) > 1 else ""
passed = failed = 0
for path in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "test_*.py"))):
    name = os.path.basename(path)[:-3]
    if flt and flt not in name:
        continue
    mod = importlib.import_module(name)
    for fn in sorted(n for n in dir(mod) if n.startswith("test_")):
        t = time.time()
        try:
            getattr(mod, fn)()
            passed += 1
            print(f"PASS {name}.{fn} ({time.time()-t:.1f}s)")
        except Exception:
            failed += 1
            print(f"FAIL {name}.{fn}"); traceback.print_exc()
print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
