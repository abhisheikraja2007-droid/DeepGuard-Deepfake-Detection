import importlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

results = {
    "python_version": platform.python_version(),
    "python_executable": sys.executable,
    "pytorch_version": torch.__version__,
    "torchvision_version": None,
    "cuda_runtime": torch.version.cuda,
    "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))) if torch.cuda.is_available() else None,
    "arch_list": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
    "packages": {},
    "mediapipe": {},
    "onnxruntime_gpu": {},
    "legacy_imports": {},
}

pkgs = [
    "torch", "torchvision", "timm", "peft", "mediapipe", "scipy",
    "albumentations", "onnxruntime", "cv2", "numpy", "pandas",
    "sklearn", "PIL", "transformers"
]

for p in pkgs:
    try:
        m = importlib.import_module(p)
        results["packages"][p] = getattr(m, "__version__", "installed")
    except Exception as e:
        results["packages"][p] = f"ERROR: {e}"

results["torchvision_version"] = results["packages"].get("torchvision")

# MediaPipe check
try:
    import mediapipe as mp
    has_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
    has_tasks = hasattr(mp, "tasks") and hasattr(mp.tasks, "vision") and hasattr(mp.tasks.vision, "FaceLandmarker")
    results["mediapipe"] = {
        "version": mp.__version__,
        "legacy_face_mesh_available": has_solutions,
        "tasks_face_landmarker_available": has_tasks,
        "status": "PASS" if (has_solutions or has_tasks) else "FAIL",
    }
except Exception as e:
    results["mediapipe"] = {"status": "FAIL", "error": str(e)}

# ONNX Runtime GPU check
try:
    import onnxruntime as ort
    providers = ort.get_available_providers()
    has_cuda_ep = "CUDAExecutionProvider" in providers
    ep_exec_ok = False
    ep_error = None
    if has_cuda_ep:
        try:
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
                onnx_path = f.name
            m = torch.nn.Linear(4, 2)
            dummy = torch.randn(1, 4)
            torch.onnx.export(m, dummy, onnx_path, input_names=["x"], output_names=["y"], opset_version=17, dynamo=False)
            sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider"])
            out = sess.run(None, {"x": dummy.numpy()})
            ep_exec_ok = "CUDAExecutionProvider" in sess.get_providers() and len(out) == 1
            os.remove(onnx_path)
        except Exception as e:
            ep_error = str(e)
    results["onnxruntime_gpu"] = {
        "version": ort.__version__,
        "available_providers": providers,
        "cuda_provider_listed": has_cuda_ep,
        "cuda_execution_verified": ep_exec_ok,
        "error": ep_error,
        "status": "PASS" if ep_exec_ok else "FAIL",
    }
except Exception as e:
    results["onnxruntime_gpu"] = {"status": "FAIL", "error": str(e)}

# Legacy imports check
try:
    from models.legacy.fast_cnn import FastCNN
    from models.legacy.xception import XceptionDetector
    results["legacy_imports"] = {"status": "PASS", "fast_cnn": True, "xception": True}
except Exception as e:
    results["legacy_imports"] = {"status": "FAIL", "error": str(e)}

Path("environment_audit/environment_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))
