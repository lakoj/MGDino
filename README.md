# MGDino

MGDino is a DINOv3 ViT-B/16 encoder pretrained on meibography images. Use it to extract image features or as a frozen backbone for segmentation.

## Downloads

Download the weights you need and save them in `pretrained_pth/` at the repository root.

| Use | Filename | Download |
| --- | --- | --- |
| Feature extraction and downstream segmentation | `MGDino.pth` | [Our pretrained encoder on Baidu Netdisk](https://pan.baidu.com/s/1bqfK7s7ZTT-4LdG-2KNTCw?pwd=3eqc) (extraction code `3eqc`) |
| Self-supervised pretraining from DINOv3 | `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` | [Meta DINOv3 weights](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) (ViT-B/16, LVD-1689M) |

The MGK400 dataset is available on [Zenodo](https://zenodo.org/records/25145855).

## Environment

For pretraining, use Linux or WSL2 with an NVIDIA GPU and NCCL. Install a CUDA build of PyTorch 2.7 or later and a compatible torchvision version (0.22 or later). Run the examples from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Pretraining

Point `--data-root` to a directory containing only the input images. The loader reads subdirectories recursively. Validate the images and initial DINOv3 weights, then start training on GPU 0.

```bash
python scripts/validate_setup.py --data-root ../dataset
python launch_train.py --data-root ../dataset --devices 0
```

The default run uses 100 epochs and 4 images per GPU. Rerun the command to resume from the latest checkpoint in `outputs/vitb16_custom/`. After training, export the teacher encoder with

```bash
python scripts/extract_backbone.py --run-dir outputs/vitb16_custom
```

## Use the pretrained encoder

Replace `image.png` with a meibography image. The encoder returns one 768-dimensional feature vector per image.

```python
import sys
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, "third_party/dinov3")
from dinov3.hub.backbones import dinov3_vitb16

encoder = dinov3_vitb16(pretrained=False)
weights = torch.load("pretrained_pth/MGDino.pth", map_location="cpu", weights_only=True)
encoder.load_state_dict(weights)
encoder.eval()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
with Image.open("image.png") as image:
    x = preprocess(image.convert("RGB")).unsqueeze(0)

with torch.inference_mode():
    features = encoder(x)  # [1, 768]
```

## Downstream segmentation

Reuse the encoder above. `MGDinoSegmentor` freezes it by default and adds a decoder for three binary masks: eyelid (`eyelid`), meibomian gland area (`mg_area`), and gland tissue (`gland`). Train the decoder on labeled images before using it for predictions.

In the example below, supply a `train_loader` that yields preprocessed image batches and a dictionary of aligned binary masks. Each mask has shape `[B, H, W]` with values 0 or 1. Resize masks with nearest-neighbor interpolation and include only the targets annotated for the batch.

```python
from dinov3.models.mgdino_mmd import MGDinoSegmentor, hierarchical_segmentation_loss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MGDinoSegmentor(backbone=encoder).to(device)
optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=1e-4)

model.train()
for images, targets in train_loader:
    optimizer.zero_grad()
    logits = model(images.to(device))
    loss, _ = hierarchical_segmentation_loss(logits, targets)
    loss.backward()
    optimizer.step()
```

Repeat the loop for the desired number of epochs. To predict a gland mask at the preprocessed image resolution, use the trained model and the image tensor `x` from the encoder example.

```python
model.eval()
with torch.inference_mode():
    gland_mask = model(x.to(device))["gland"].sigmoid() >= 0.5  # [1, 1, H, W]
```
