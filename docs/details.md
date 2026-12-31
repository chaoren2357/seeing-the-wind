# Running and interpreting the examples

## Examples

| Case | Object size | Intervals | Training (RTX 4090) | Mean position error |
| --- | --- | ---: | ---: | ---: |
| `leaf` | 19 cm wide | 41 | 10 min | 0.65 mm |
| `stickers` | 27 cm across | 43 | 12 min | 1.76 mm |
| `paper_clip` | 15 cm wide | 57 | 20 min | 1.89 mm |
| `ficus` | 2.2 m tall | 60 | 10 min | 0.17 mm |

`render` uses the original video for the three filmed scenes and `truth/video.mp4` for Ficus.

The Ficus demo is separate from the experiment reported in Table 1 of the paper.
To compare the recovered field with `truth/motion.npz`, keep the default Ficus sampling settings and run
`python -m seeingthewind.evaluate outputs/ficus`.

To generate `tracks.npy`, `prepare` jointly fits 3D keypoints across all frames, penalizing stretch and acceleration.
It interpolates motion with a thin-plate spline for each part. Section 3.4 of the paper describes frame-by-frame
fitting with constraints on relative keypoint positions and barycentric interpolation from the three nearest keypoints.

## Force transfer demo

After training `leaf`, apply its recovered field to a paper note. The note needs no separate training.

```bash
python -m seeingthewind.transfer outputs/leaf data/transfer/note --strength 50
```

The demo saves `video.mp4` and `motion.npz` in `outputs/leaf/transfer/note/`.
For any source run, the output path is `<run>/transfer/<picture-folder-name>/`.

To use your own picture, replace `data/transfer/note` with a folder containing an RGBA `picture.png` with
a transparent background, an 8-bit grayscale `clamped.png` marking fixed pixels as nonzero, and `material.json`.
Both images must match the source video resolution. The script writes the new scene files into the picture folder.

## Error metrics

- **Position.** Mean distance between simulated and tracked free particles at the end of each frame interval,
  averaged over intervals. The reported error includes distances below the training noise threshold.
- **Force.** Only `ficus` has ground truth. Across five runs, mean absolute relative error in magnitude was
  **23%** (22–24%) and mean angular error was **9°** (8–10°). We use free particles with nonzero true force
  in intervals where mean true magnitude exceeds 10% of its peak.
- **PSNR.** We average squared pixel errors before converting to dB, once for the full sequence and again for
  the selected intervals. With no wind, only full-sequence PSNR is available.

## How to read the arrows

Arrows point along the force. Blue to red indicates increasing strength on a scale unique to each video.
The renderer smooths vectors over five intervals and scales arrow length with the square root of magnitude.
Colors saturate at the 95th percentile of magnitudes, or at the maximum if that percentile is zero.

For quantitative comparisons, use `field` (grid) or `forces` (particles) in `outputs/<case>/motion.npz`.
Both store unsmoothed force per unit volume (N/m³) during the pulse, excluding gravity. Divide by density for
acceleration. The default pulse lasts half an interval, so the interval average is half the stored value.
For real videos, x points right, y down, and z away from the camera.

Estimates are most reliable near the object. Initial motion can bias the first estimates because the simulation
starts at rest. The capture intervals for `leaf` and `stickers` are unknown. Both assume 0.05 s, so absolute
force magnitudes are uncertain.
