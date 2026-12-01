import json, os, sys, pathlib
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
torch.set_default_dtype(torch.float64)


def save(name, obj):
    def enc(o):
        if isinstance(o, torch.Tensor):
            return o.tolist()
        if isinstance(o, (bool,)):
            return o
        raise TypeError(type(o))
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(obj, indent=2, default=enc))
    print(f"\n-> {p.relative_to(ROOT)}")
    return p


def banner(s):
    print("\n" + "=" * 76 + f"\n{s}\n" + "=" * 76)
