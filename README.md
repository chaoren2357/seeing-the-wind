<div align="center">

<h1>Seeing the Wind from a Falling Leaf</h1>

[Zhiyuan Gao](https://scottgao.netlify.app/)<sup>1\*</sup> ·
[Jiageng Mao](https://pointscoder.github.io/)<sup>1\*</sup> ·
[Hong-Xing Yu](https://kovenyu.com/)<sup>2</sup> ·
[Haozhe Lou](https://scholar.google.com/citations?user=BIPK9KEAAAAJ)<sup>1</sup>
<br>
[Emily Yue-ting Jia](https://emily-jia.github.io/personal-web/)<sup>1</sup> ·
[Jernej Barbič](https://viterbi-web.usc.edu/~jbarbic/)<sup>1</sup> ·
[Jiajun Wu](https://jiajunwu.com/)<sup>2</sup> ·
[Yue Wang](https://yuewang.xyz/)<sup>1</sup>

<sup>1</sup>University of Southern California &emsp; <sup>2</sup>Stanford University &emsp; <sup>\*</sup>Equal contribution

**NeurIPS 2025**

<a href="https://chaoren2357.github.io/seeingthewind/"><img src="https://img.shields.io/badge/Project-Page-2e7d32?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project page"></a>
<a href="https://arxiv.org/abs/2512.00762"><img src="https://img.shields.io/badge/arXiv-2512.00762-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="https://openreview.net/pdf?id=4NaW9mbTqq"><img src="https://img.shields.io/badge/Paper-PDF-1f6feb?style=for-the-badge" alt="Paper"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-f0ad4e?style=for-the-badge" alt="MIT license"></a>

<img src="docs/assets/title.webp" width="100%" alt="Title animation">

</div>

We use a differentiable physics simulator to **recover the force field that drives an object's motion in a video**.

## Results

**Real videos.** The input is on the left. On the right, arrows show the recovered field driving the simulation.
Clamped regions follow their tracked motion.

![A leaf](docs/assets/leaf.webp)
![Four sheets of paper](docs/assets/stickers.webp)
![A sheet of paper on a clip](docs/assets/paper_clip.webp)

**Synthetic example.** Compare the known field (left) with the field recovered from the tree's simulated motion (right).

![A ficus with the true and the recovered force field](docs/assets/ficus.webp)

**Force transfer demo.** We amplify the field recovered from the leaf (left) by 50× to move a heavier paper note (right).

![A note in the force field of the leaf](docs/assets/note.webp)

## Quick start

Tested on Linux x86-64 with an NVIDIA GeForce RTX 4090 and uv.

```bash
uv sync && source .venv/bin/activate

# Download the examples (670 MB)
repo=chaoren2357/seeing-the-wind
(gh release download example-data -R "$repo" -D .cache --clobber 2>/dev/null ||
  curl -fL --create-dirs -o .cache/example-data.zip "https://github.com/$repo/releases/download/example-data/example-data.zip") &&
  unzip -nq .cache/example-data.zip

example=leaf  # leaf, stickers, paper_clip, or ficus
python -m seeingthewind.train configs/$example.yaml
python -m seeingthewind.render outputs/$example
```

## Workflow

All four examples include the same five training files.

```mermaid
flowchart LR
    config["&lt;case&gt;.yaml"] --> train([train])
    scene["gaussians.ply<br/>tracks.npy<br/>parts.npy<br/>clamped.npy<br/>material.json"] --> train
    train --> fit["config.yaml<br/>motion.npz"] --> render([render])
    scene --> render
    reference["video.mp4"] -->|reference| render
    render -->|comparison| video["video.mp4"]
```

`train` fits a force field to the 3D tracks. `render` shows the simulation beside the reference video.
See [error metrics and force transfer](docs/details.md).

The archive includes inputs for two optional workflows.

<details>
<summary><b>prepare</b> · Reconstruct motion from video</summary>

```mermaid
flowchart LR
    inputs["video.mp4<br/>mask.png<br/>clamped.png<br/>depth.npy<br/>points.npz"] --> prepare([prepare])
    config["&lt;case&gt;.yaml"] --> prepare
    prepare --> files["gaussians.ply<br/>tracks.npy<br/>parts.npy<br/>clamped.npy"] --> train([train])
    material["material.json"] -->|supplied| train
```

```bash
example=leaf  # leaf or stickers
python -m seeingthewind.prepare configs/$example.yaml scene.path=data/rebuild/$example
```

</details>

<details>
<summary><b>synthesize</b> · Simulate motion in a wind field</summary>

```mermaid
flowchart LR
    model["object.ply"] --> synth([synthesize])
    config["&lt;case&gt;.yaml"] --> synth
    synth --> files["gaussians.ply<br/>tracks.npy<br/>parts.npy<br/>clamped.npy<br/>material.json"] --> train([train])
    synth -->|reference| truth["motion.npz<br/>video.mp4"]
```

```bash
python -m seeingthewind.synthesize configs/ficus.yaml scene.path=data/rebuild/ficus
```

</details>

## Use your own video

Put the first five files in `data/my_video/`. Use frame 0 for both masks and depth.

| File | Format or settings |
| --- | --- |
| `video.mp4` | T frames at H × W from a fixed camera. Start with the object at rest. |
| `mask.png` | `uint8 [H, W]` · 0 for background, one positive label per part in spatial order. |
| `clamped.png` | `uint8 [H, W]` · Nonzero where the object is held, 0 elsewhere. |
| `depth.npy` | `float [H, W]` · Depth in meters. |
| `points.npz` | P tracked points (10–20 per part)<br/>`tracks` · `float32 [P, T, 2]` in pixels (x, y)<br/>`visible` · `bool [P, T]` visibility flags<br/>`part` · `uint8 [P]` mask labels at frame 0 |
| `configs/my_video.yaml` | Copy `configs/leaf.yaml` and replace `leaf` with `my_video` in both paths.<br/>Set `camera` in pixels. For a capture rate of 30 fps, add `simulation: {frame_dt: 0.033333}` (seconds per frame). |

Set `OPENAI_API_KEY` to generate `material.json`. The paid OpenAI API receives the first frame and an isolated view of each part.

```bash
python -m seeingthewind.prepare configs/my_video.yaml
python -m seeingthewind.material configs/my_video.yaml
python -m seeingthewind.train configs/my_video.yaml
python -m seeingthewind.render outputs/my_video
```

## Citation

```bibtex
@article{gao2025seeing,
  title={Seeing the Wind from a Falling Leaf},
  author={Gao, Zhiyuan and Mao, Jiageng and Yu, Hong-Xing and Lou, Haozhe and Jia, Emily Yue-ting and Barbi\v{c}, Jernej and Wu, Jiajun and Wang, Yue},
  journal={Advances in Neural Information Processing Systems},
  year={2025}
}
```

## Acknowledgements

Our simulator follows the methods in [warp-mpm](https://github.com/zeshunzong/warp-mpm) and
[PhysGaussian](https://github.com/XPandora/PhysGaussian). We use [gsplat](https://github.com/nerfstudio-project/gsplat)
for rendering and the [NeRF dataset](https://www.matthewtancik.com/nerf) to train the ficus Gaussians.
The ficus model is by Herberhold (CC0).

The MIT license covers the source code. We use the example videos for academic research.
The videos and their previews remain subject to their original terms.
