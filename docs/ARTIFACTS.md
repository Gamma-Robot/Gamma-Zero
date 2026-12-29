# Weights and recordings

A full distribution has ten policy checkpoints, one shared VAE and three prompt tables. A source checkout contains the inference code, architecture, normalization statistics, prompt indexes, Arena controller files, test inputs, episode results, scores and video indexes. Supply the Safetensors and MP4 files separately when using the source checkout. No network connection is required when the selected files are already installed.

## Download from Hugging Face

Run these commands in the GitHub checkout after installing `huggingface_hub`. Use `hf auth login` if the model is private. To download only the boxing policy and its dependencies, run

```bash
hf download GammaRobotics/Gamma-Zero assets/vae.safetensors assets/prompts.safetensors single_task/checkpoints/HSI_boxing/model.safetensors --local-dir .
./run.sh humanoidarena smoke single_task --task HSI_boxing
```

To download all weights and 9,382 MP4 recordings, run the following commands from the repository root. The four ZIP archives use the paths listed in each mode’s video index. Extraction skips existing files. The final command verifies the files against the release manifest.

```bash
hf download GammaRobotics/Gamma-Zero --include '*.safetensors' 'recordings/*.zip' --local-dir .
for archive in recordings/*.zip; do unzip -nq "$archive"; done
./run.sh verify --weights --videos
sha256sum -c SHA256SUMS --quiet
```

To download recordings for a single mode, select its archive from [recordings](https://huggingface.co/GammaRobotics/Gamma-Zero/tree/main/recordings) and extract it from the repository root.

## Select a policy

Use the root of a local or HTTPS snapshot that follows this repository's relative paths. Inspect the file list before installing. An existing file must match its recorded size and SHA-256. The installer never replaces a mismatched file.

```bash
# One task-specific Arena policy
python3 tools/install_weights.py --mode single_task --task HSI_boxing --list
python3 tools/install_weights.py /path/to/snapshot --mode single_task --task HSI_boxing
./run.sh humanoidarena smoke single_task --task HSI_boxing

# The joint Arena policy or one of the two LocoManiLab policies
python3 tools/install_weights.py /path/to/snapshot --mode multi_task
python3 tools/install_weights.py /path/to/snapshot --mode atomic
python3 tools/install_weights.py /path/to/snapshot --mode compositional

# All policies for one benchmark, or the entire model snapshot
python3 tools/install_weights.py /path/to/snapshot --benchmark humanoidarena
python3 tools/install_weights.py /path/to/snapshot --benchmark locomanilab
python3 tools/install_weights.py /path/to/snapshot
```

Each model file occupies about 12.17 GiB. The shared VAE occupies another 2.63 GiB. Only the inference host needs the Safetensors files. An archived benchmark result requires no model downloads to inspect.

| Mode | Checkpoint location | Prompt table under `assets/` |
| --- | --- | --- |
| [Single task](../single_task/inference.json) | `single_task/checkpoints/<task>/model.safetensors` | `prompts.safetensors` |
| [Multi-task](../multi_task/inference.json) | `multi_task/checkpoints/shared/model.safetensors` | `prompts.safetensors` |
| [Atomic](../atomic/inference.json) | `atomic/checkpoints/policy/model.safetensors` | `prompts_atomic.safetensors` |
| [Compositional](../compositional/inference.json) | `compositional/checkpoints/policy/model.safetensors` | `prompts_compositional.safetensors` |

All four modes load [the same architecture](../assets/architecture.json) and `assets/vae.safetensors`. Each checkpoint has a sibling `normalization.json`. The [Arena asset list](../benchmark/humanoidarena/configs/assets.json) and [LocoManiLab asset list](../benchmark/locomanilab/configs/assets.json) pin the shared and benchmark-specific files. The launcher checks the Arena controller in `assets/sonic/`. The separate LocoManiLab SONIC v1.1 files come from the [simulator installation](../benchmark/locomanilab/SIMULATOR.md).

## Recordings

Use the `video` column of each index relative to the corresponding policy directory. To restore recordings, copy each snapshot's `<mode>/videos/` tree into the matching directory. The source checkout keeps the indexes even when the MP4s are absent.

| Mode | Archived episodes | Original recordings |
| --- | ---: | ---: |
| [Single task](../single_task/videos/index.csv) | 420 | 21 |
| [Multi-task](../multi_task/videos/index.csv) | 420 | 21 |
| [Atomic](../atomic/videos/index.csv) | 4,520 | 4,520 |
| [Compositional](../compositional/videos/index.csv) | 4,820 | 4,820 |

Arena recorded the first episode of each task and seed. LocoManiLab recorded every episode, including domain randomization. By default, evaluations write to `runs/`, separate from the published results.

## Verification

```bash
./run.sh verify
./run.sh humanoidarena verify --weights
./run.sh locomanilab verify --weights --videos
./run.sh verify --weights --videos
```

The default checks recompute the archive scores, validate the manifests and check each video index. A mode without installed MP4s gets an index-only check. Use `--videos` to require and hash all recordings and `--weights` to require and hash all models in the selected benchmark. For a single installed policy, run its smoke test instead. The complete distribution can also be verified with `sha256sum -c SHA256SUMS`. Keep the license files and third-party notices with any model snapshot.
