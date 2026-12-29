# HumanoidArena setup

1. On the RTX host, follow the [Arena setup and asset guide](https://github.com/azf-369/HumanoidArena/blob/eca00c5ff9bb5bdc76a4d12b18af71a96d4f5891/docs/04_environment_setup.md). Use Python 3.11, [Isaac Sim 5.1.0](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html) and Isaac Lab 2.2.0. Complete NVIDIA’s license step before launching.
2. Match the [repository revisions](upstream.lock.json) and [package versions](simulator-versions.txt). Extract `robots/` and `objects/` into `isaaclab_twist2_g1/assets/`.

From the gamma-zero root, test one episode on a single RTX GPU.

```bash
export HUMANOIDARENA_ROOT=/path/to/HumanoidArena
export ISAAC_PYTHON=/path/to/isaac-env/bin/python

./run.sh humanoidarena single_task --task HSI_boxing --seed 0 --repeats 1 --policy-gpu 0
```

For remote inference, append `--ssh policy-host --remote-root /path/to/gamma-zero`.
