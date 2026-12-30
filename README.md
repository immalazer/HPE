# HPE: Hybrid Preference-Aware Image Enhancement (model weights)

Weights for HPE, a research prototype that enhances photos according to user preferences. A fuzzy expert system adjusts the user's request to suit the photo, and a compact image-adaptive 3D lookup table network renders the result. **The weights are for non-commercial research use only** (see [Licensing](#licensing)).

## Contents

```
weight/
  stageA_v3/     best.pt, config.json   baseline retouch, no preferences
  stageB_v1/     best.pt, config.json   preference-conditioned model (research results)
  stageA_aug/    best.pt, config.json   baseline with brightness/saturation augmentation (demo)
hpe_model.py                            network definition
```

All three share one architecture with **366,380 trainable parameters**. The expert system and classical renderer are code, not weights, and are not part of these files.

| Weights | Use | Preference input `p` |
|---|---|---|
| `stageA_v3` | Expert C style retouch | must be all zeros |
| `stageB_v1` | retouch plus six controls | six values in [-1, 1] |
| `stageA_aug` | as `stageA_v3`, more tolerant of exposure changes | must be all zeros |

The order of `p` is: exposure, contrast, vibrance, warmth, shadows, highlights.

## Usage

Requires Python 3.10+, `torch`, `numpy` and `pillow`.

```python
import json
import numpy as np
import torch
from PIL import Image, ImageOps
from hpe_model import HPENet

folder = "weight/stageB_v1"
config = json.load(open(f"{folder}/config.json"))
model = HPENet(**config["model"]).eval()
state = torch.load(f"{folder}/best.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state["model"])

def tensor(im):
    return torch.from_numpy(np.array(im, np.float32) / 255).permute(2, 0, 1)[None]

image = ImageOps.exif_transpose(Image.open("photo.jpg")).convert("RGB")
s = min(1.0, 480 / min(image.size))          # the network looks at a 480 px view
view = image.resize((round(image.width * s), round(image.height * s)), Image.LANCZOS)

p = torch.tensor([[0.0, 0.0, 0.3, 0.0, 0.0, 0.0]])   # a little more vibrance
with torch.no_grad():
    out = model(tensor(image), p, tensor(view)).clamp(0, 1)

Image.fromarray((out[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save("enhanced.png")
```

## Training data

[MIT-Adobe FiveK](https://data.csail.mit.edu/graphics/fivek/), in the sRGB export shared by the [UEGAN](https://github.com/eezkni/UEGAN) authors (inputs "as shot, zeroed", targets retouched by Expert C), resized to a 480 px short side. The split was 4,000 training, 500 validation and 500 test photos. No photos are included in this repository.

## Results

| Weights | Validation PSNR | Test PSNR | Test SSIM | Test LPIPS |
|---|---|---|---|---|
| `stageA_v3` | 24.20 | 23.76 | 0.881 | 0.077 |
| `stageB_v1`, zero preference | 24.17 | 23.74 | 0.879 | 0.078 |
| `stageA_aug` | 24.24 | not evaluated | not evaluated | not evaluated |

PSNR is in dB, against the Expert C retouch. With non-zero preferences, `stageB_v1` is scored against synthetic targets (the classical edit applied to the expert retouch): 23.39 dB on test with sampled preferences. Applying the classical edit to the `stageA_v3` output scored higher (23.75 dB) on the same requests.

## Limitations

- The inputs used in training were unprocessed, dark and flat. Finished phone or camera JPEGs are likely to be over-enhanced.
- Edits are global colour and tone changes only: no local edits, denoising or sharpening.
- In `stageB_v1`, warmth and vibrance respond at only about half to 60% of the intended strength.
- All targets come from a single retoucher's taste.

## Licensing

**Weights (`weight/`): non-commercial research use only.** They were trained on MIT-Adobe FiveK, whose photos are provided under research licences ([LicenseAdobe.txt](https://data.csail.mit.edu/graphics/fivek/legal/LicenseAdobe.txt) and [LicenseAdobeMIT.txt](https://data.csail.mit.edu/graphics/fivek/legal/LicenseAdobeMIT.txt)) that exclude use directed at commercial advantage or monetary compensation. Those licences do not expressly address trained models, so we take the conservative position and apply the same restriction to these weights. By downloading them you agree:

1. to use them only for non-commercial research;
2. not to use them in any product or service offered for commercial advantage or payment;
3. to pass on this notice with any copy or derivative of the weights;
4. to comply with the FiveK licences for any FiveK data you use.

The weights are provided "as is", without warranty of any kind. No endorsement by Adobe or MIT is implied.

**Code: MIT License** (see `LICENSE`). The code licence does not extend to the weights.

## Citation

If you use these weights, please cite this repository and the work it builds on:

- V. Bychkovsky, S. Paris, E. Chan and F. Durand. *Learning Photographic Global Tonal Adjustment with a Database of Input/Output Image Pairs.* CVPR, 2011.
- H. Zeng, J. Cai, L. Li, Z. Cao and L. Zhang. *Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time.* IEEE TPAMI, 2022.
- Z. Ni, W. Yang, S. Wang, L. Ma and S. Kwong. *Towards Unsupervised Deep Image Enhancement with Generative Adversarial Network.* IEEE TIP, 2020.
