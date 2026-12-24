"""NLB-80 POST-HOC: run one of the frozen scripts with the q36d model key registered.  Usage: python run_with_qwen36.py <script.py> <args...>"""
import sys, runpy
from pathlib import Path
HERE = Path(__file__).resolve().parent
import large_models_qwen36  # noqa: F401
script = str(HERE / sys.argv[1])
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
