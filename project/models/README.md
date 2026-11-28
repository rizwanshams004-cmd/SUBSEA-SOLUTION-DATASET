# Checkpoint audit: `final_model.pth`

Inspected with `uwinspect inspect-checkpoint` (safe: no code executed, torch not
required). Full tensor list: `final_model_inspection.json`.

## What the file contains
| Item | Value |
|---|---|
| Pickle globals | only `OrderedDict`, `FloatStorage`, `_rebuild_tensor_v2` (plain weights, no custom classes, safe) |
| Top-level keys | `model` (state_dict), `epoch`, `best_score` |
| `epoch` | **2** (very likely 0-based, i.e. 3 epochs of training) |
| `best_score` | 0.7667 (metric **unknown**: SSIM-like range; not PSNR) |
| Tensors / parameters | 81 / **7,453,299** (float32, ~28.5 MB) |
| Optimizer state, config, training args | **absent** |
| BatchNorm running stats | **absent**, so the norm layers are GroupNorm / InstanceNorm(affine) / LayerNorm-style |

## Architecture reconstructed from tensor names and shapes
A custom residual U-Net, **not** Water-Net, Ucolor, UVE-Net or UnDIVE. It is a
single-image model (3 input channels), so it has no temporal input.

```
input RGB (3)
stem   ResBlock 3->48        (conv3x3, norm, conv3x3, norm, 1x1 skip)
d1     conv3x3 48->48 (probably stride 2)  + ResBlock 48->96
d2     conv3x3 96->96                      + ResBlock 96->192
d3     conv3x3 192->192                    + ResBlock 192->384
mid    ResBlock 384->384 (identity skip)
u3     up, 1x1 384->192, concat d2 (192) -> ResBlock 384->192
u2     up, 1x1 192->96,  concat d1 (96)  -> ResBlock 192->96
u1     up, 1x1 96->48,   concat stem(48) -> ResBlock 96->48
refine 3 x ResBlock 48->48
head   conv3x3 48->3 (+bias)
```

## What cannot be recovered from the weights and must come from the training code
1. **Norm type and group count** (GroupNorm(g) vs InstanceNorm vs LayerNorm2d).
2. **Activation** (ReLU / LeakyReLU / GELU / SiLU) and where it is applied.
3. **Downsampling** (stride-2 conv assumed) and **upsampling** (bilinear vs nearest vs transposed).
4. **Output mapping**: residual (`x + head`), `sigmoid`, `tanh` or clamp.
5. **Input normalisation** (0-1, ImageNet mean/std, or -1..1) and the training resolution.
6. **Training data** (UIEB? EUVP? LSUI? own frames?) and the loss. This decides
   which test sets would be data leakage.
7. What `best_score` measures and on which split.

## Decision
The model stays **out of the candidate set** until the training script (or the
`nn.Module` definition plus the data/transform code) is provided. Guessing items
1–5 could still produce plausible-looking images while silently not being the
trained model. That would be scientifically invalid and would not survive a viva
question.

With only ~3 epochs of training, it should be treated as an early baseline, not a
final model, even after verification. Once the code is available:
`load_state_dict(strict=True)` → reproduce `best_score` on the original validation
split → only then benchmark it against the other branches in Stage E.
