# LocoManiLab setup

1. Install [LocoManiLab and its assets](https://github.com/Gamma-Robot/LocoManiLab/tree/306d62dc9a271f717d56a41be52fd777b244cb6d) with Python 3.11, MuJoCo 3.3.1 and ONNX Runtime 1.32.0. See [package versions](simulator-versions.txt).
2. Place the SONIC v1.1 files `policy.yaml`, `model_encoder.onnx` and `model_decoder.onnx` under `$LOCOMANILAB_ROOT/external/g1_backend/checkpoints/sonic/v1_1/g1/`.

From the gamma-zero root, test one episode.

```bash
export LOCOMANILAB_ROOT=/path/to/LocoManiLab
export LOCOMANILAB_SIM_PYTHON=/path/to/locomanilab-env/bin/python

./run.sh locomanilab atomic --task HolodeckCloseDrawer_scene117 --episodes 1
```
