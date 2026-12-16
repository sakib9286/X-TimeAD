"""Environment and data check for X-TimeAD: exits with 1 if anything needed is missing."""
import sys
from pathlib import Path
ok = True
def check(name, fn):
    global ok
    try:
        print(f"[ok]   {name}: {fn()}")
    except Exception as e:
        ok = False; print(f"[FAIL] {name}: {e}")

data = Path(sys.argv[1]); need_gpu = len(sys.argv) > 2 and sys.argv[2] == "gpu"
import numpy, pandas, scipy, sklearn, torch, shap
check("versions", lambda: f"torch {torch.__version__} cuda {torch.version.cuda} shap {shap.__version__} sklearn {sklearn.__version__} numpy {numpy.__version__}")
check("SMD files", lambda: (lambda n: n if n == 112 else (_ for _ in ()).throw(RuntimeError(f"{n} files, expected 112")))(
    sum(1 for d in ["train", "test", "test_label", "interpretation_label"] for _ in (data / d).glob("machine-*.txt"))))
if need_gpu:
    check("cuda", lambda: (torch.cuda.get_device_name(0), float((torch.randn(512, 512, device="cuda") @ torch.randn(512, 512, device="cuda")).sum().item()) * 0))
def shap_call():
    import torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = nn.Sequential(nn.Flatten(), nn.Linear(20, 1)).to(dev)
    ex = shap.GradientExplainer(m, torch.randn(8, 4, 5, device=dev))
    v = ex.shap_values(torch.randn(2, 4, 5, device=dev), nsamples=10)
    return f"GradientExplainer ok, shape {getattr(v, 'shape', None) or [x.shape for x in v]}"
check("shap GradientExplainer", shap_call)
print("PREFLIGHT", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
