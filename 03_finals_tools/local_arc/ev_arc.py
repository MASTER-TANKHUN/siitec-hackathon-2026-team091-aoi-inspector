"""Run round2_work/evaluate.py on Intel Arc. From round2_work/: python -X utf8 ../local_arc/ev_arc.py xpu ../ENTRY practice 1 0
(ipywidgets/IPython are stubbed so it also runs without Jupyter.)"""
import sys, types, runpy
from unittest import mock
for m in ("ipywidgets", "IPython", "IPython.display"):
    sys.modules[m] = mock.MagicMock()
dev = sys.argv.pop(1)
sys.path.insert(0, ".")
import common
_o = common.sio.Owl
common.sio.load_owl = lambda device=None: _o(device=dev)
sys.argv = ["evaluate.py"] + sys.argv[1:]
runpy.run_path("evaluate.py", run_name="__main__")
