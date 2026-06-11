# %% [markdown]
# # Phase 0 — Blueprint Material Segmentation (Proof of Concept)
#
# **Project:** Civil Engineering Price Estimator
# **Goal of this notebook:**
# 1. Load and explore the client's paving plan PDF.
# 2. Generate a **synthetic (fake) dataset** of blueprint-like images:
#    280 samples → 200 train / 40 validation / 40 test.
# 3. Train a small **U-Net** to segment material regions by their hatch pattern.
# 4. Evaluate it (per-class IoU) and visualize predictions.
# 5. Run the model on a crop of the **real** drawing and demo the area math
#    (pixels → square feet using the drawing scale 1" = 50').
#
# This is a proof of concept: the model is trained only on fake data here.
# In Phase 1–2 we will generate training data that copies the *exact* legend
# patterns and auto-label real vector PDFs.

# %%
import os, math, random, json
import numpy as np
import cv2
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

PROJECT_DIR = os.path.dirname(os.path.abspath("__file__"))
PDF_PATH = os.path.join(PROJECT_DIR, "Site Plan CIVIL SET-TRUCK STOP @LONGVIEW.pdf")
DATA_DIR = os.path.join(PROJECT_DIR, "data", "synthetic")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

# %% [markdown]
# ## 1. Load and explore the client's PDF
#
# The PDF is a CAD export (vector). We render it to an image for viewing,
# and we also peek at the vector geometry inside it — this is the data that
# will later give us *exact* region boundaries and free training labels.

# %%
import fitz  # PyMuPDF

doc = fitz.open(PDF_PATH)
page = doc[0]
print("Page size (points):", page.rect.width, "x", page.rect.height, "(= 36 x 24 inch sheet)")

RENDER_DPI = 150
pix = page.get_pixmap(dpi=RENDER_DPI, colorspace=fitz.csGRAY)
sheet = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
print("Rendered sheet:", sheet.shape)

plt.figure(figsize=(16, 10))
plt.imshow(sheet, cmap="gray")
plt.title("Full sheet — Paving Plan, National Truck Stop, Longview TX (scale 1\" = 50')")
plt.axis("off")
plt.show()

# %%
# Peek inside the vector geometry (the 'live' CAD data inside the PDF)
drawings = page.get_drawings()
small = sum(1 for d in drawings if max(d["rect"].width, d["rect"].height) < 20)
print(f"Total vector paths: {len(drawings)}")
print(f"Tiny fragments (<20pt bounding box, mostly hatch pattern pieces): {small}")
print("→ Hatch patterns are exploded into thousands of tiny lines;")
print("  grouping them into regions is the Phase 1 'vector path' task.")

# %% [markdown]
# ## 2. Generate the synthetic dataset (280 samples: 200 / 40 / 40)
#
# Each fake "blueprint" is a white canvas with 2–4 random polygon regions.
# Every region is filled with one of 4 hatch patterns, copying the style of
# the real paving legend:
#
# | Class | Pattern | Mimics |
# |---|---|---|
# | 0 | empty | background / unpaved |
# | 1 | diagonal lines | heavy duty asphalt |
# | 2 | crosshatch | standard duty asphalt |
# | 3 | dots (stipple) | concrete pavement |
# | 4 | small circles | 6" heavy duty concrete |
#
# We add slight noise and blur so images are not unrealistically clean.

# %%
IMG_SIZE = 256
N_CLASSES = 5
CLASS_NAMES = ["background", "asphalt (diagonal)", "asphalt HD (crosshatch)",
               "concrete (dots)", "concrete HD (circles)"]
# display colors for overlays (RGB)
CLASS_COLORS = np.array([
    [255, 255, 255],   # background - white
    [231,  76,  60],   # red
    [241, 196,  15],   # yellow
    [52,  152, 219],   # blue
    [46,  204, 113],   # green
], dtype=np.uint8)


def make_hatch_texture(cls, size=IMG_SIZE, rng=None):
    """Full-canvas hatch texture for one class (white bg, black ink)."""
    rng = rng or random
    tex = np.full((size, size), 255, np.uint8)
    sp = rng.randint(9, 14)              # hatch spacing in pixels
    if cls == 1:                          # diagonal lines /
        for off in range(-size, size, sp):
            cv2.line(tex, (0, off), (size, off + size), 0, 1)
    elif cls == 2:                        # crosshatch X
        for off in range(-size, size, sp):
            cv2.line(tex, (0, off), (size, off + size), 0, 1)
            cv2.line(tex, (0, off + size), (size, off), 0, 1)
    elif cls == 3:                        # dot stipple
        for y in range(0, size, sp):
            for x in range(0, size, sp):
                jx, jy = x + rng.randint(-3, 3), y + rng.randint(-3, 3)
                cv2.circle(tex, (jx, jy), 1, 0, -1)
    elif cls == 4:                        # small open circles
        for y in range(0, size, sp + 4):
            for x in range(0, size, sp + 4):
                cv2.circle(tex, (x, y), 3, 0, 1)
    return tex


def random_polygon(size, rng):
    """Random blob-like polygon (like a paved area on a plan)."""
    cx, cy = rng.randint(40, size - 40), rng.randint(40, size - 40)
    n_pts = rng.randint(5, 9)
    angles = sorted(rng.uniform(0, 2 * math.pi) for _ in range(n_pts))
    pts = []
    for a in angles:
        r = rng.uniform(25, 85)
        pts.append([int(cx + r * math.cos(a)), int(cy + r * math.sin(a))])
    return np.clip(np.array(pts, np.int32), 2, size - 3)


def make_sample(rng):
    """One fake blueprint image + its ground-truth mask."""
    img = np.full((IMG_SIZE, IMG_SIZE), 255, np.uint8)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    for _ in range(rng.randint(2, 4)):
        cls = rng.randint(1, N_CLASSES - 1)   # one of the 4 material classes
        poly = random_polygon(IMG_SIZE, rng)
        region = np.zeros_like(mask)
        cv2.fillPoly(region, [poly], 1)
        tex = make_hatch_texture(cls, rng=rng)
        img[region == 1] = tex[region == 1]
        cv2.polylines(img, [poly], True, 0, 2)   # black boundary line, like real plans
        mask[region == 1] = cls
    # light realism: noise + occasional blur (like a scan)
    noise = np.random.normal(0, 6, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, mask


SPLITS = {"train": 200, "val": 40, "test": 40}
for split, n in SPLITS.items():
    sdir = os.path.join(DATA_DIR, split)
    os.makedirs(sdir, exist_ok=True)
    rng = random.Random(SEED + hash(split) % 1000)
    for i in range(n):
        img, mask = make_sample(rng)
        cv2.imwrite(os.path.join(sdir, f"img_{i:02d}.png"), img)
        cv2.imwrite(os.path.join(sdir, f"mask_{i:02d}.png"), mask)
    print(f"{split}: {n} samples written to {sdir}")

# %%
# Visualize a few training samples: image | ground-truth mask
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for k in range(4):
    img = cv2.imread(os.path.join(DATA_DIR, "train", f"img_{k:02d}.png"), 0)
    mask = cv2.imread(os.path.join(DATA_DIR, "train", f"mask_{k:02d}.png"), 0)
    axes[0, k].imshow(img, cmap="gray");            axes[0, k].set_title(f"train img_{k:02d}")
    axes[1, k].imshow(CLASS_COLORS[mask]);          axes[1, k].set_title("ground truth")
    for ax in (axes[0, k], axes[1, k]): ax.axis("off")
plt.suptitle("Synthetic training samples — hatch patterns mimic the paving legend")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3. Dataset and DataLoader
# Random flips/rotations on the training split stretch our 15 images further.

# %%
class HatchDataset(Dataset):
    def __init__(self, split, augment=False):
        self.dir = os.path.join(DATA_DIR, split)
        self.n = SPLITS[split]
        self.augment = augment

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        img = cv2.imread(os.path.join(self.dir, f"img_{i:02d}.png"), 0)
        mask = cv2.imread(os.path.join(self.dir, f"mask_{i:02d}.png"), 0)
        if self.augment:
            if random.random() < 0.5:
                img, mask = np.fliplr(img), np.fliplr(mask)
            if random.random() < 0.5:
                img, mask = np.flipud(img), np.flipud(mask)
            k = random.randint(0, 3)
            img, mask = np.rot90(img, k), np.rot90(mask, k)
        x = torch.from_numpy(np.ascontiguousarray(img)).float().unsqueeze(0) / 255.0
        y = torch.from_numpy(np.ascontiguousarray(mask)).long()
        return x, y


train_dl = DataLoader(HatchDataset("train", augment=True), batch_size=8, shuffle=True)
val_dl   = DataLoader(HatchDataset("val"),  batch_size=8)
test_dl  = DataLoader(HatchDataset("test"), batch_size=8)
print("train/val/test sizes:", len(train_dl.dataset), len(val_dl.dataset), len(test_dl.dataset))

# %% [markdown]
# ## 4. A small U-Net
# Classic encoder–decoder with skip connections; small enough to train on CPU.

# %%
class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)


class UNet(nn.Module):
    def __init__(self, n_classes=N_CLASSES, chs=(16, 32, 64)):
        super().__init__()
        self.downs = nn.ModuleList()
        cin = 1
        for c in chs:
            self.downs.append(DoubleConv(cin, c)); cin = c
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(chs[-1], chs[-1] * 2)
        self.ups, self.upconvs = nn.ModuleList(), nn.ModuleList()
        cin = chs[-1] * 2
        for c in reversed(chs):
            self.upconvs.append(nn.ConvTranspose2d(cin, c, 2, stride=2))
            self.ups.append(DoubleConv(c * 2, c)); cin = c
        self.head = nn.Conv2d(chs[0], n_classes, 1)

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x); skips.append(x); x = self.pool(x)
        x = self.bottleneck(x)
        for up, conv, skip in zip(self.upconvs, self.ups, reversed(skips)):
            x = up(x)
            x = conv(torch.cat([skip, x], dim=1))
        return self.head(x)


model = UNet().to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"U-Net parameters: {n_params:,}")

# %% [markdown]
# ## 5. Training

# %%
def iou_per_class(pred, target, n_classes=N_CLASSES):
    """Returns list of IoU per class (nan if class absent in both)."""
    ious = []
    for c in range(n_classes):
        p, t = (pred == c), (target == c)
        inter, union = (p & t).sum().item(), (p | t).sum().item()
        ious.append(inter / union if union > 0 else float("nan"))
    return ious


EPOCHS = 60
CKPT = os.path.join(MODEL_DIR, "unet_phase0.pt")
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()
history = {"train_loss": [], "val_loss": [], "val_miou": []}
best_miou = 0.0

for epoch in range(1, EPOCHS + 1):
    model.train(); tl = 0.0
    for x, y in train_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward(); opt.step()
        tl += loss.item() * x.size(0)
    tl /= len(train_dl.dataset)

    model.eval(); vl = 0.0; ious = []
    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            vl += loss_fn(out, y).item() * x.size(0)
            ious += [iou_per_class(out.argmax(1)[i].cpu(), y[i].cpu()) for i in range(x.size(0))]
    vl /= len(val_dl.dataset)
    miou = np.nanmean(np.array(ious))
    history["train_loss"].append(tl); history["val_loss"].append(vl); history["val_miou"].append(miou)
    if miou > best_miou:                     # keep the best model, not the last one
        best_miou = miou
        torch.save(model.state_dict(), CKPT)
    if epoch % 10 == 0 or epoch == 1:
        print(f"epoch {epoch:3d} | train loss {tl:.4f} | val loss {vl:.4f} | val mIoU {miou:.3f}")

model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
print(f"best val mIoU {best_miou:.3f} — best checkpoint restored and saved → models/unet_phase0.pt")

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(history["train_loss"], label="train"); ax[0].plot(history["val_loss"], label="val")
ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
ax[1].plot(history["val_miou"], color="green"); ax[1].set_title("Validation mean IoU"); ax[1].set_xlabel("epoch")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6. Test-set evaluation

# %%
model.eval()
all_ious = []
fig, axes = plt.subplots(3, 5, figsize=(18, 11))
with torch.no_grad():
    i = 0
    for x, y in test_dl:
        out = model(x.to(DEVICE)).argmax(1).cpu()
        for b in range(x.size(0)):
            all_ious.append(iou_per_class(out[b], y[b]))
            if i < 5:
                axes[0, i].imshow(x[b, 0], cmap="gray");     axes[0, i].set_title(f"test img {i}")
                axes[1, i].imshow(CLASS_COLORS[y[b]]);        axes[1, i].set_title("ground truth")
                axes[2, i].imshow(CLASS_COLORS[out[b]]);      axes[2, i].set_title("prediction")
                for r in range(3): axes[r, i].axis("off")
            i += 1
plt.suptitle("Test set: input | ground truth | U-Net prediction")
plt.tight_layout(); plt.show()

mean_per_class = np.nanmean(np.array(all_ious), axis=0)
print(f"\nPer-class IoU on the {len(test_dl.dataset)} test images:")
for name, v in zip(CLASS_NAMES, mean_per_class):
    print(f"  {name:28s} {v:.3f}")
print(f"  {'MEAN IoU':28s} {np.nanmean(mean_per_class):.3f}")

# %% [markdown]
# ## 7. Try the model on the REAL drawing (illustrative)
#
# We tile a crop of the actual paving plan through the network.
# **Expectation management:** the model has only ever seen our 4 fake patterns,
# so on the real drawing this shows the *pipeline* works (tiling → stitching →
# overlay), not final accuracy. Phase 1–2 trains on the real legend patterns.

# %%
def predict_tiled(gray_img, model, tile=256, stride=224):
    H, W = gray_img.shape
    votes = np.zeros((N_CLASSES, H, W), np.float32)
    model.eval()
    with torch.no_grad():
        for y0 in range(0, max(H - tile, 0) + 1, stride):
            for x0 in range(0, max(W - tile, 0) + 1, stride):
                patch = gray_img[y0:y0 + tile, x0:x0 + tile]
                t = torch.from_numpy(patch).float()[None, None] / 255.0
                prob = torch.softmax(model(t.to(DEVICE)), 1)[0].cpu().numpy()
                votes[:, y0:y0 + tile, x0:x0 + tile] += prob
    return votes.argmax(0).astype(np.uint8)


# crop a hatched part of the real plan (the paved areas around the building)
crop = sheet[900:1924, 1400:3448]
pred = predict_tiled(crop, model)

overlay = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
color = CLASS_COLORS[pred]
blend = (0.55 * overlay + 0.45 * color).astype(np.uint8)

fig, ax = plt.subplots(1, 2, figsize=(18, 7))
ax[0].imshow(crop, cmap="gray"); ax[0].set_title("Real drawing (crop)")
ax[1].imshow(blend);             ax[1].set_title("Model overlay (illustrative — trained on fake data only)")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 8. From pixels to square feet (the measurement math)
#
# The drawing says **1" = 50'** and we rendered at **150 DPI**, so:
# 1 pixel = 50 / 150 = 0.333 ft → 1 px² = 0.111 ft².
# Below: the per-class area table for the crop above. The same math applied to
# *correct* region masks (Phase 1) gives real quantity take-offs; multiply by
# legend thickness for volume, then by unit price for cost.

# %%
FT_PER_PX = 50 / RENDER_DPI
SQFT_PER_PX = FT_PER_PX ** 2
print(f"1 pixel = {FT_PER_PX:.3f} ft, 1 px² = {SQFT_PER_PX:.4f} ft²\n")
print(f"{'class':30s} {'pixels':>10s} {'area (ft²)':>12s}")
for c in range(1, N_CLASSES):
    n_px = int((pred == c).sum())
    print(f"{CLASS_NAMES[c]:30s} {n_px:>10,d} {n_px * SQFT_PER_PX:>12,.0f}")

# %% [markdown]
# ## 9. Conclusions
#
# * A small U-Net learns hatch-pattern segmentation from generated fake data —
#   the patterns are regular, so the task is very learnable. We started with
#   25 samples (mean test IoU ≈ 0.5, unstable per class) and scaled to 280,
#   which is free because the data is synthetic.
#   The hardest pair is diagonal vs crosshatch (a crosshatch *contains*
#   diagonal lines).
# * The full pipeline runs end-to-end: data → training → evaluation →
#   tiled inference on the real sheet → area table.
# * **Next steps (Phase 1):** generate synthetic data using the *exact* legend
#   patterns from the client PDF; auto-label regions from the vector geometry;
#   add the legend-matching step so the system reads each drawing's own legend.
