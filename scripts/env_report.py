"""Print an environment report as JSON (versions, OS, CPU, GPU). No network, no secrets, no env vars."""
import importlib
import json
import platform
import sys

rep = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
       "processor": platform.processor(), "packages": {}}
for name in ["numpy", "pandas", "pyarrow", "scipy", "sklearn", "lightgbm", "torch"]:
    try:
        rep["packages"][name] = importlib.import_module(name).__version__
    except Exception as exc:  # noqa: BLE001
        rep["packages"][name] = f"unavailable: {type(exc).__name__}"
try:
    import torch
    rep["cuda"] = {"available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        rep["cuda"].update(device=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                           torch_cuda=torch.version.cuda, vram_bytes=torch.cuda.get_device_properties(0).total_memory)
    rep["mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
except Exception:  # noqa: BLE001
    pass
print(json.dumps(rep, indent=2))
