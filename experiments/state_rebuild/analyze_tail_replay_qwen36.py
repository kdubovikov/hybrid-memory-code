"""NLB-80 POST-HOC analysis for the Qwen3.6-27B extension: the frozen analyze_tail_replay_pooled.py source with PRIMARY = [q36d] (single model, so no Holm adjustment beyond n = 1); everything else unchanged.  Usage: python analyze_tail_replay_qwen36.py <out_json>"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
import large_models_qwen36  # noqa: F401
src = (HERE / "analyze_tail_replay_pooled.py").read_text()
assert src.count('PRIMARY = ["q27b", "q35m"]') == 1
src = src.replace('PRIMARY = ["q27b", "q35m"]', 'PRIMARY = ["q36d"]')
sys.argv = [str(HERE / "analyze_tail_replay_pooled.py")] + sys.argv[1:]
exec(compile(src, str(HERE / "analyze_tail_replay_pooled.py"), "exec"), {"__name__": "__main__", "__file__": str(HERE / "analyze_tail_replay_pooled.py")})
