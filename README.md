<h1 align="center">
  <img src="docs/images/gamma-zero.svg" width="64" alt="γ₀ (Gamma-Zero)"><br>
  A Coarse-to-Fine World-Action Model<br>
  for Humanoid Loco&#8209;Manipulation
</h1>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/gamma-robotics-dark.png">
    <img src="docs/images/gamma-robotics.png" width="124" align="middle" alt="Gamma Robotics">
  </picture>
  &nbsp;<sub>✕</sub>&nbsp;
  <img src="docs/images/teleai.svg" width="130" align="middle" alt="TeleAI · China Telecom">
</p>

<p align="center">
  <a href="https://gamma0-robotics.github.io/"><img src="docs/images/project.svg" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.44265"><img src="docs/images/paper.svg" alt="Paper · arXiv"></a>
  <a href="https://huggingface.co/GammaRobotics/Gamma-Zero"><img src="docs/images/hugging-face.svg" alt="Hugging Face · Model"></a>
  <a href="LICENSE"><img src="docs/images/license.svg" alt="License · CC BY-NC 4.0"></a>
</p>

[![γ₀ predicts interactions, generates whole-body motion and tracks it at 50 Hz. Training progresses from human video to paired motion data and robot demonstrations.](docs/images/overview.png)](docs/images/overview.png)

<p align="center">
  <strong>γ₀</strong> learns to predict <strong>hand–object interactions</strong> from egocentric human demonstrations<br>
  and uses those predictions to guide <strong>whole-body motion</strong> in humanoid robots.
</p>

<a id="news"></a>

## 📰 News

- `2026.12.28` 🚀 Gamma-Zero released with γ₀ inference code, model checkpoints, and [benchmark results](#paper-results).

<a id="method"></a>

## 🧩 Method

To set a drink on a table, a robot might lean forward or take a step. Both motions can produce the same hand–object interaction. **γ₀** predicts that interaction and uses it to guide whole-body motion.

[![γ₀ architecture, asymmetric attention mask and three stages of training](docs/images/method.png)](docs/images/method.png)

**Overview of γ₀.** **(a)** System 2 jointly predicts future video latents $V_f$ and interaction trajectories $A$, guiding System 1 to generate whole-body motion $M$ for System 0 to track. **(b)** Mutual attention couples $V_f$ and $A$, while visual information reaches System 1 exclusively through the interaction states $\mathcal{H}_A$. Colors indicate the modality of the key and value tokens, with gray denoting masked entries. **(c)** Training progresses from egocentric manipulation pretraining to joint mid-training on whole-body demonstrations and task-specific fine-tuning.

- **System 2** predicts future egocentric video, wrist trajectories, root motion and hand configurations.
- **System 1** generates coordinated whole-body motion. An asymmetric attention mask lets the motion expert follow System 2’s predictions as both systems denoise their outputs.
- **System 0** tracks the resulting motion on the robot at **50 Hz**.

Training starts with approximately **10,000&nbsp;hours** of egocentric human video. We then train Systems 2 and 1 together on **1,030&nbsp;hours** of video paired with whole-body motion. Finally, we fine-tune both systems on task-specific robot demonstrations.

<a id="paper-results"></a>

## 📊 Paper results

We evaluate γ₀ with SONIC on both benchmarks. HumanoidArena Base covers seven tasks with 60 trials per task across three seeds. LocoManiLab weights all 234 tasks equally with domain randomization off.

| Evaluation | Success rate |
| :--- | ---: |
| [HumanoidArena Base](#humanoidarena) · [Single-task](single_task/scores.csv) · 357/420 episodes | **85.00%** |
| [HumanoidArena Base](#humanoidarena) · [Multi-task](multi_task/scores.csv) · 314/420 episodes | **74.76%** |
| [LocoManiLab](#locomanilab) · [Atomic](atomic/scores.csv) + [Compositional](compositional/scores.csv) · 234 tasks | **49.3%** |

<details>
<summary>🤖 <strong>HumanoidArena Base</strong> · Per-task results and baselines</summary>

Success rates (%) show the mean ± SD across seeds where available. **Bold** marks the best score in each column and <ins>underline</ins> marks the runner-up. [Benchmark leaderboard](https://humanoidarena.github.io/#leaderboard)

<table>
<thead>
<tr><th rowspan="2" width="150">Method</th><th colspan="4">Human–object interaction (HOI)</th><th colspan="5">Human–scene interaction (HSI)</th><th rowspan="2">Overall ↑</th></tr>
<tr><th>Football</th><th>Double<wbr>Desk</th><th>P&amp;PBox</th><th>Avg.</th><th>Open<wbr>Door</th><th>Sit<wbr>Sofa</th><th>Boxing</th><th>Vis<wbr>Navi</th><th>Avg.</th></tr>
</thead>
<tbody align="center">
<tr><td align="left">ACT</td><td>16.7<br><sup>±6.2</sup></td><td>18.3<br><sup>±4.7</sup></td><td>56.7<br><sup>±6.2</sup></td><td>30.56</td><td>78.3<br><sup>±9.4</sup></td><td>73.3<br><sup>±8.5</sup></td><td>56.7<br><sup>±6.2</sup></td><td>33.3<br><sup>±2.4</sup></td><td>60.42</td><td>47.62</td></tr>
<tr><td align="left">FM</td><td>13.3<br><sup>±2.4</sup></td><td>38.3<br><sup>±4.7</sup></td><td>73.3<br><sup>±6.2</sup></td><td>41.67</td><td>70.0<br><sup>±4.1</sup></td><td>15.0<br><sup>±7.1</sup></td><td>70.0<br><sup>±8.2</sup></td><td>38.3<br><sup>±14.3</sup></td><td>48.33</td><td>45.48</td></tr>
<tr><td align="left">DP</td><td>45.0<br><sup>±10.8</sup></td><td>36.7<br><sup>±4.7</sup></td><td>75.0<br><sup>±4.1</sup></td><td>52.22</td><td>85.0<br><sup>±10.8</sup></td><td>78.3<br><sup>±14.3</sup></td><td>76.7<br><sup>±2.4</sup></td><td>23.3<br><sup>±6.2</sup></td><td>65.83</td><td>60.00</td></tr>
<tr><td align="left">π<sub>0.5</sub></td><td>10.0<br><sup>±4.1</sup></td><td>43.3<br><sup>±6.2</sup></td><td>71.7<br><sup>±11.8</sup></td><td>41.67</td><td>66.7<br><sup>±6.2</sup></td><td>73.3<br><sup>±2.4</sup></td><td>70.0<br><sup>±0.0</sup></td><td>23.3<br><sup>±6.2</sup></td><td>58.33</td><td>51.19</td></tr>
<tr><td align="left">HuGe-OFT</td><td>48.3</td><td>0.0</td><td>53.3</td><td>33.89</td><td>75.0</td><td>55.0</td><td>73.3</td><td>73.3</td><td>69.17</td><td>54.05</td></tr>
<tr><td align="left">HuGe-Pi</td><td>63.3</td><td>11.7</td><td>76.7</td><td>50.56</td><td>88.3</td><td>83.3</td><td>68.3</td><td>63.3</td><td>75.83</td><td>65.00</td></tr>
<tr><td align="left">HuGe-GR00T</td><td>71.7</td><td>15.0</td><td>81.7</td><td>56.11</td><td>95.0</td><td>78.3</td><td>68.3</td><td>56.7</td><td>74.58</td><td>66.67</td></tr>
<tr><td align="left">Kimodo-Policy</td><td>40.0<br><sup>±4.1</sup></td><td>38.3<br><sup>±2.4</sup></td><td><ins>90.0</ins><br><sup>±4.1</sup></td><td>56.10</td><td>95.0<br><sup>±4.1</sup></td><td><strong>96.7</strong><br><sup>±4.7</sup></td><td>68.3<br><sup>±10.3</sup></td><td>76.7<br><sup>±8.5</sup></td><td>84.17</td><td>72.14</td></tr>
<tr><td align="left">WB-WAM</td><td>70.0<br><sup>±8.2</sup></td><td><ins>65.0</ins><br><sup>±4.1</sup></td><td>86.7<br><sup>±2.4</sup></td><td>73.90</td><td><ins>98.3</ins><br><sup>±2.4</sup></td><td><ins>95.0</ins><br><sup>±4.1</sup></td><td>81.7<br><sup>±2.4</sup></td><td>76.7<br><sup>±4.7</sup></td><td><ins>87.92</ins></td><td>81.91</td></tr>
<tr><td align="left">RAX (Agent)</td><td><strong>98.3</strong></td><td>56.7</td><td>83.3</td><td><ins>79.43</ins></td><td><strong>100.0</strong></td><td><strong>96.7</strong></td><td><strong>100.0</strong></td><td><strong>93.3</strong></td><td><strong>97.50</strong></td><td><strong>89.76</strong></td></tr>
<tr><td align="left"><strong>γ₀<br> (single-task)</strong></td><td><ins>81.7</ins><br><sup>±8.5</sup></td><td><strong>68.3</strong><br><sup>±6.2</sup></td><td><strong>95.0</strong><br><sup>±0.0</sup></td><td><strong>81.67</strong></td><td>96.7<br><sup>±2.4</sup></td><td>88.3<br><sup>±6.2</sup></td><td><ins>83.3</ins><br><sup>±2.4</sup></td><td><ins>81.7</ins><br><sup>±8.5</sup></td><td>87.50</td><td><ins>85.00</ins></td></tr>
<tr><td align="left"><strong>γ₀<br> (multi-task)</strong></td><td>63.3<br><sup>±6.2</sup></td><td>53.3<br><sup>±4.7</sup></td><td>83.3<br><sup>±2.4</sup></td><td>66.67</td><td>96.7<br><sup>±2.4</sup></td><td>80.0<br><sup>±7.1</sup></td><td>70.0<br><sup>±10.8</sup></td><td>76.7<br><sup>±6.2</sup></td><td>80.83</td><td>74.76</td></tr>
</tbody>
</table>

</details>

<details>
<summary>🧪 <strong>LocoManiLab</strong> · Seen tasks, unseen tasks and unseen scenes</summary>

Success rates (%) for atomic (A) and compositional (C) tasks. Each task carries equal weight. The three splits contain 100 seen tasks, 123 unseen tasks and 11 tasks in unseen scenes. **Bold** marks the best score in each column and <ins>underline</ins> marks the runner-up. [Benchmark leaderboard](https://locomanilab.github.io/leaderboard.html)

<table>
<thead>
<tr><th rowspan="2" width="150">Method</th><th colspan="3">Seen tasks</th><th colspan="3">Unseen tasks</th><th colspan="3">Unseen scenes</th><th rowspan="2">Overall ↑</th></tr>
<tr><th>A</th><th>C</th><th>Avg.</th><th>A</th><th>C</th><th>Avg.</th><th>A</th><th>C</th><th>Avg.</th></tr>
</thead>
<tbody align="center">
<tr><td align="left"><strong>γ₀ (Ours)</strong></td><td><strong>90.7</strong></td><td><strong>79.5</strong></td><td><strong>85.1</strong></td><td><ins>20.9</ins></td><td><ins>25.1</ins></td><td><ins>23.5</ins></td><td>0.0</td><td><ins>28.0</ins></td><td><ins>12.7</ins></td><td><strong>49.3</strong></td></tr>
<tr><td align="left">Xiaomi-Robotics-1</td><td>85.2</td><td><ins>75.1</ins></td><td><ins>80.2</ins></td><td><strong>23.7</strong></td><td><strong>26.1</strong></td><td><strong>25.2</strong></td><td>0.0</td><td>18.0</td><td>8.2</td><td><ins>47.9</ins></td></tr>
<tr><td align="left">DM0.5</td><td><ins>90.1</ins></td><td>65.7</td><td>77.9</td><td>16.3</td><td>16.8</td><td>16.6</td><td>0.0</td><td><strong>34.0</strong></td><td><strong>15.5</strong></td><td>42.7</td></tr>
<tr><td align="left">λ₀</td><td>88.3</td><td>63.2</td><td>75.8</td><td>12.0</td><td>10.6</td><td>11.1</td><td><ins>1.7</ins></td><td>18.0</td><td>9.1</td><td>38.7</td></tr>
<tr><td align="left">π<sub>0.5</sub></td><td>84.4</td><td>51.0</td><td>67.7</td><td>12.6</td><td>13.6</td><td>13.3</td><td><ins>1.7</ins></td><td>24.0</td><td>11.8</td><td>36.5</td></tr>
<tr><td align="left">GR00T N1.7</td><td>82.3</td><td>54.1</td><td>68.2</td><td>11.3</td><td>11.7</td><td>11.5</td><td><ins>1.7</ins></td><td>12.0</td><td>6.4</td><td>35.5</td></tr>
<tr><td align="left">InternVLA-A1.5</td><td>70.7</td><td>36.7</td><td>53.7</td><td>11.5</td><td>9.9</td><td>10.5</td><td>0.0</td><td>18.0</td><td>8.2</td><td>28.8</td></tr>
<tr><td align="left">SmolVLA</td><td>73.9</td><td>17.4</td><td>45.7</td><td>6.7</td><td>2.5</td><td>4.1</td><td><ins>1.7</ins></td><td>6.0</td><td>3.6</td><td>21.8</td></tr>
<tr><td align="left">Fast-WAM</td><td>52.8</td><td>28.6</td><td>40.7</td><td>7.8</td><td>4.2</td><td>5.5</td><td><ins>1.7</ins></td><td>4.0</td><td>2.7</td><td>20.4</td></tr>
<tr><td align="left">PRTS</td><td>37.0</td><td>34.3</td><td>35.7</td><td>3.5</td><td>7.0</td><td>5.7</td><td><ins>1.7</ins></td><td>4.0</td><td>2.7</td><td>18.4</td></tr>
<tr><td align="left">Ψ₀</td><td>55.1</td><td>9.0</td><td>32.1</td><td>8.0</td><td>1.7</td><td>4.1</td><td>0.0</td><td>0.0</td><td>0.0</td><td>15.8</td></tr>
<tr><td align="left">X-VLA</td><td>54.5</td><td>6.0</td><td>30.3</td><td>5.2</td><td>2.9</td><td>3.7</td><td><ins>1.7</ins></td><td>4.0</td><td>2.7</td><td>15.0</td></tr>
<tr><td align="left">StarVLA-α</td><td>47.6</td><td>13.5</td><td>30.6</td><td>6.7</td><td>1.2</td><td>3.3</td><td><strong>5.0</strong></td><td>0.0</td><td>2.7</td><td>14.9</td></tr>
<tr><td align="left">Diffusion Policy</td><td>27.6</td><td>1.8</td><td>14.7</td><td>4.1</td><td>0.0</td><td>1.5</td><td>0.0</td><td>0.0</td><td>0.0</td><td>7.1</td></tr>
</tbody>
</table>

</details>

<a id="quick-start"></a>

## 🚀 Quick start

To verify the archived scores and video indexes, run this command from the repository root with Python 3.10 or newer. It runs on CPU without model weights or a simulator.

```bash
./run.sh verify
```

<a id="install-the-policy"></a>

### 🛠️ Install the policy

For inference, use Python 3.10 and a CUDA GPU with BF16 support. Install [HumanoidArena](#humanoidarena) and [LocoManiLab](#locomanilab) in separate simulator environments.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-cu128.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128
```

<a id="download-checkpoints"></a>

### 📥 Download checkpoints

[Hugging Face](https://huggingface.co/GammaRobotics/Gamma-Zero) hosts the ten policy checkpoints, a [shared VAE](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/assets/vae.safetensors) and three prompt tables. The full set of weights takes about **125&nbsp;GiB**. For a single task or the [9,382 evaluation videos](https://huggingface.co/GammaRobotics/Gamma-Zero/tree/main/recordings), see the [download guide](docs/ARTIFACTS.md).

Install the Hub client in the policy environment. If the repository is private, run `hf auth login` with an authorized account before downloading.

```bash
source .venv/bin/activate
python -m pip install -U huggingface_hub
hf download GammaRobotics/Gamma-Zero --include '*.safetensors' --local-dir .
./run.sh verify --weights
```

<details>
<summary>📦 <strong>Individual checkpoints and prompt tables</strong></summary>

| Policy | Prompts | Checkpoints |
| --- | --- | --- |
| HumanoidArena single-task | [Arena](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/assets/prompts.safetensors) | [Football](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/single_task/checkpoints/HOI_football/model.safetensors) · [Hammer](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/single_task/checkpoints/HOI_double_desk/model.safetensors) · [Box](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/single_task/checkpoints/HOI_pp_box/model.safetensors) · [Door](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/single_task/checkpoints/HSI_open_door/model.safetensors) · [Sofa](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/single_task/checkpoints/HSI_sit_sofa/model.safetensors) · [Boxing](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/single_task/checkpoints/HSI_boxing/model.safetensors) · [Navigation](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/single_task/checkpoints/HSI_vision_navi/model.safetensors) |
| HumanoidArena multi-task | [Arena](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/assets/prompts.safetensors) | [All seven tasks](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/multi_task/checkpoints/shared/model.safetensors) |
| LocoManiLab atomic | [Atomic](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/assets/prompts_atomic.safetensors) | [Atomic](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/atomic/checkpoints/policy/model.safetensors) |
| LocoManiLab compositional | [Compositional](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/assets/prompts_compositional.safetensors) | [Compositional](https://huggingface.co/GammaRobotics/Gamma-Zero/blob/main/compositional/checkpoints/policy/model.safetensors) |

</details>

<a id="humanoidarena"></a>

## 🤖 HumanoidArena

[Set up Isaac Sim 5.1, Isaac Lab and the Arena assets](benchmark/humanoidarena/SIMULATOR.md) on the RTX machine. Point the launcher to the simulator installation.

```bash
export HUMANOIDARENA_ROOT=/path/to/HumanoidArena
export ISAAC_PYTHON=/path/to/isaac-env/bin/python
```

Choose `single_task` for one checkpoint per task or `multi_task` for one shared checkpoint. Each command evaluates seven tasks over 420 episodes and saves results to `runs/`.

<a id="one-rtx-gpu"></a>

### 🖥️ One RTX GPU

Keep the policy, weights and simulator on the same machine. Inference and rendering share GPU 0. A 16 GB card may run out of memory.

```bash
./run.sh humanoidarena single_task --policy-gpu 0
./run.sh humanoidarena multi_task --policy-gpu 0
```

<details>
<summary>🌐 <strong>Two machines</strong> · Run inference on a separate host</summary>

Install the code on both machines and keep the weights on the inference host. Run one command on the RTX machine, replacing `policy-host` and `/path/to/gamma-zero` with your SSH alias and remote path.

```bash
./run.sh humanoidarena single_task --ssh policy-host \
  --remote-root /path/to/gamma-zero --policy-gpu 0
./run.sh humanoidarena multi_task --ssh policy-host \
  --remote-root /path/to/gamma-zero --policy-gpu 0
```

We used an H100 for inference and an RTX 4080 SUPER for simulation and rendering.

</details>

<a id="locomanilab"></a>

## 🧪 LocoManiLab

[Set up LocoManiLab with MuJoCo and SONIC v1.1](benchmark/locomanilab/SIMULATOR.md). Choose the `atomic` or `compositional` policy. Both commands use GPU 0 for inference and rendering by default and write results to `runs/`.

```bash
export LOCOMANILAB_ROOT=/path/to/LocoManiLab
export LOCOMANILAB_SIM_PYTHON=/path/to/locomanilab-env/bin/python

./run.sh locomanilab atomic
./run.sh locomanilab compositional
```

<a id="license"></a>

## 📜 License

Original Gamma-Zero code and documentation are licensed under [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](LICENSE). You may share and adapt this material for noncommercial purposes with attribution, a [license link](https://creativecommons.org/licenses/by-nc/4.0/) and a note of any changes.

Third-party code, models and simulator assets retain their respective licenses. See [Third-party notices](THIRD_PARTY_NOTICES.md).

<a id="contact"></a>

## 📬 Contact

If you run into any issues, feel free to contact us:

- **Jiakun Zheng**: <zhengjiakun@gammarobotics.com.cn>
- **Zehao Yu**: <yuzehao@gammarobotics.com.cn>
- **Feng Jian**: <jianfeng@gammarobotics.com.cn>
- **Chenjia Bai** (Corresponding Author): <baichenjia@gammarobotics.com.cn>

<a id="community"></a>

## 💬 Community

Scan the QR code in WeChat to join the Gamma-Zero discussion group.

<img src="docs/images/wechat.jpg" width="320" alt="QR code for the Gamma-Zero WeChat discussion group">

<a id="citation"></a>

## 📖 Citation

If you use Gamma-Zero in your research, please cite [our paper](https://arxiv.org/abs/2612.44265).

```bibtex
@misc{zheng2026gammazerogamma0coarsetofineworldaction,
  title={Gamma-Zero ($\gamma_0$): A Coarse-to-Fine World-Action Model for Humanoid Loco-Manipulation},
  author={Jiakun Zheng and Zehao Yu and Feng Jian and Jiyuan Shi and Chenjia Bai and Xuelong Li},
  year={2026},
  eprint={2612.44265},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.44265},
}
```
