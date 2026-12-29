# Third-party notices

The [Gamma-Zero license](LICENSE) applies to original contributions in this repository. Third-party components retain their own licenses.

- The model components in `src/gamma_zero/vendor/wan/` incorporate code from FastWAM. The [original FastWAM MIT notice](licenses/LICENSE.FastWAM) applies to the upstream code. Local changes adapt the components for inference, remove unused weight conversion and training routines, and support the motion expert.
- [Wan2.2 TI2V 5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) provides the underlying video model and VAE. The distributed VAE is repackaged as Safetensors, and prompt representations are supplied as cached tensors. The model card identifies the [Apache License 2.0](licenses/LICENSE.Apache-2.0).
- The [GEAR-SONIC release](https://huggingface.co/nvidia/GEAR-SONIC) supplies the HumanoidArena controller artifacts in `assets/sonic/`. Licensed by NVIDIA Corporation under the NVIDIA Open Model License. See [licenses/LICENSE.SONIC](licenses/LICENSE.SONIC). LocoManiLab uses its own SONIC v1.1 installation. These controller files are installed separately. The G1 kinematic constants are derived from the SONIC collector robot description. Its source digest is included in the kinematics JSON.
- [HumanoidArena](https://github.com/azf-369/HumanoidArena) provides the tasks, Base protocol, official simulation entry point and data interface used to produce these results. See [licenses/LICENSE.HumanoidArena](licenses/LICENSE.HumanoidArena). The simulation scene assets are installed separately from the official distribution.
- [GMR](https://github.com/YanjieZe/GMR) is a simulation dependency. Its [MIT notice](licenses/LICENSE.GMR) is retained.
- [Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html), [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and the [Unitree SDK](https://github.com/unitreerobotics/unitree_sdk2_python) are installed separately under their respective terms.
- [LocoManiLab](https://github.com/Gamma-Robot/LocoManiLab) provides the benchmark tasks, scenes and the official `sim_client.py` evaluation client used to produce these results. The upstream client is used without modification. See the upstream repository for its license terms.
- [MuJoCo](https://github.com/google-deepmind/mujoco) and [ONNX Runtime](https://github.com/microsoft/onnxruntime) are simulator dependencies, installed separately under their respective terms.

See the original publishers' terms for separately distributed model files and simulator assets.
