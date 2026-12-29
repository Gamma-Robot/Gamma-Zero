"""Launch an unchanged official Arena entry point with a small ONNX Runtime thread pool.

Only the two stock SONIC CPU sessions receive thread options. The model files,
providers, observations, actions, episode timing and success criteria are unchanged.
"""

import os
import runpy
import sys
from pathlib import Path

import onnxruntime as ort

Session = ort.InferenceSession


class SinglePool(Session):
    def __init__(self, path_or_bytes, sess_options=None, providers=None, *args, **kwargs):
        if isinstance(path_or_bytes, (str, os.PathLike)) and Path(path_or_bytes).name in (
            "model_encoder.onnx",
            "model_decoder.onnx",
        ):
            if sess_options is not None or providers != ["CPUExecutionProvider"]:
                raise RuntimeError("Unexpected SONIC runtime options")
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = 1
            sess_options.inter_op_num_threads = 1
            sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            print(
                "SONIC_CPU_POOL", Path(path_or_bytes).name, ort.__version__, "threads=1", flush=True
            )
        super().__init__(path_or_bytes, sess_options, providers, *args, **kwargs)


if __name__ == "__main__":
    script = Path(sys.argv[1]).resolve(strict=True)
    if script.name != "sim_eval_vla.py":
        raise RuntimeError("expected SONIC evaluation")
    ort.InferenceSession = SinglePool
    sys.argv = sys.argv[1:]
    sys.path[0] = str(script.parent)
    runpy.run_path(str(script), run_name="__main__")
