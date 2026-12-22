import json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign

torch.manual_seed(0)
torch.set_num_threads(2)
S = 64


def sample(rng):
    img = rng.normal(0.2, 0.08, (S, S)).astype("float32")
    sem = np.zeros((S, S), "int64")
    inst = []
    yy, xx = np.mgrid[:S, :S]
    for _ in range(rng.integers(2, 4)):
        cls = int(rng.integers(1, 3))
        r = int(rng.integers(7, 13))
        cx, cy = rng.integers(r, S - r, 2)
        m = (
            ((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r)
            if cls == 1
            else ((abs(xx - cx) <= r * 0.85) & (abs(yy - cy) <= r * 0.85))
        )
        img[m] = rng.uniform(0.55, 0.95) + rng.normal(0, 0.08, m.sum())
        sem[m] = cls
        inst = [(c, o & ~m) for c, o in inst]
        inst.append((cls, m))
    return (
        img[None],
        sem,
        [
            (c, m)
            for c, m in inst
            if m.sum() > 20
            and np.ptp(np.where(m)[0]) > 1
            and np.ptp(np.where(m)[1]) > 1
        ],
    )


def data(n, seed):
    rng = np.random.default_rng(seed)
    return [sample(rng) for _ in range(n)]


train, test = data(1200, 1), data(200, 2)
X = torch.tensor(np.stack([d[0] for d in train]))
Y = torch.tensor(np.stack([d[1] for d in train]))
Xt = torch.tensor(np.stack([d[0] for d in test]))
Yt = torch.tensor(np.stack([d[1] for d in test]))


def block(i, o, d=1):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=d, dilation=d, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(),
    )


class UNet(nn.Module):
    def __init__(s, n=3, c=16):
        super().__init__()
        s.e1, s.e2, s.b = block(1, c), block(c, 2 * c), block(2 * c, 4 * c)
        s.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2)
        s.d2 = block(4 * c, 2 * c)
        s.u1 = nn.ConvTranspose2d(2 * c, c, 2, 2)
        s.d1 = block(2 * c, c)
        s.out = nn.Conv2d(c, n, 1)

    def forward(s, x):
        a = s.e1(x)
        b = s.e2(F.max_pool2d(a, 2))
        z = s.b(F.max_pool2d(b, 2))
        y = s.d2(torch.cat([s.u2(z), b], 1))
        y = s.d1(torch.cat([s.u1(y), a], 1))
        return s.out(y)


class DeepLab(nn.Module):
    def __init__(s, n=3, c=32):
        super().__init__()
        s.low = block(1, c)
        s.mid = nn.Sequential(
            nn.MaxPool2d(2), block(c, c), nn.MaxPool2d(2), block(c, c)
        )
        s.aspp = nn.ModuleList([block(c, c, d=r) for r in (1, 2, 4, 6)])
        s.fuse = nn.Conv2d(4 * c, c, 1)
        s.dec = nn.Sequential(block(2 * c, c), nn.Conv2d(c, n, 1))

    def forward(s, x):
        low = s.low(x)
        h = s.mid(low)
        h = s.fuse(torch.cat([a(h) for a in s.aspp], 1))
        h = F.interpolate(h, size=low.shape[2:], mode="bilinear", align_corners=False)
        return s.dec(torch.cat([h, low], 1))


def train_sem(model, epochs=8):
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    log = []
    for ep in range(epochs):
        model.train()
        tot = 0
        for i in torch.randperm(len(X)).split(16):
            loss = F.cross_entropy(model(X[i]), Y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(i)
        log.append(tot / len(X))
        print(ep, log[-1], flush=True)
    model.eval()
    with torch.no_grad():
        P = torch.cat([model(b).argmax(1) for b in Xt.split(50)])
    iou = [
        (((P == c) & (Yt == c)).sum() / ((P == c) | (Yt == c)).sum()).item()
        for c in range(3)
    ]
    return P, dict(
        loss=log,
        iou=iou,
        miou=float(np.mean(iou)),
        acc=(P == Yt).float().mean().item(),
        params=sum(p.numel() for p in model.parameters()),
    )


res = {}
cm = ListedColormap(["#14213D", "#E4572E", "#F2A93B"])


def show(P, name):
    fig, ax = plt.subplots(3, 4, figsize=(8, 5.6))
    for j in range(4):
        for r, (im, kw) in enumerate(
            [
                (Xt[j, 0], dict(cmap="gray", vmin=0, vmax=1)),
                (Yt[j], dict(cmap=cm, vmin=0, vmax=2)),
                (P[j], dict(cmap=cm, vmin=0, vmax=2)),
            ]
        ):
            ax[r, j].imshow(im, interpolation="nearest", **kw)
            ax[r, j].set_xticks([])
            ax[r, j].set_yticks([])
    for r, t in enumerate(["Input", "Ground truth", "Prediction"]):
        ax[r, 0].set_ylabel(t, fontsize=13)
    plt.tight_layout()
    plt.savefig(f"output/{name}.png", dpi=200)
    plt.close()


for name, cls in [("unet", UNet), ("deeplab", DeepLab)]:
    t = time.time()
    torch.manual_seed(0)
    P, res[name] = train_sem(cls())
    res[name]["sec"] = time.time() - t
    show(P, name)
    print(name, res[name], flush=True)


# Mask R-CNN
class Backbone(nn.Module):
    out_channels = 64

    def __init__(s):
        super().__init__()
        s.body = nn.Sequential(
            block(3, 32),
            nn.MaxPool2d(2),
            block(32, 64),
            nn.MaxPool2d(2),
            block(64, 64),
            block(64, 64),
        )

    def forward(s, x):
        return s.body(x)


def target(inst):
    boxes = [
        [
            np.where(m)[1].min(),
            np.where(m)[0].min(),
            np.where(m)[1].max() + 1,
            np.where(m)[0].max() + 1,
        ]
        for c, m in inst
    ]
    return dict(
        boxes=torch.tensor(np.array(boxes), dtype=torch.float32),
        labels=torch.tensor([c for c, m in inst]),
        masks=torch.tensor(np.stack([m for c, m in inst]), dtype=torch.uint8),
    )


model = MaskRCNN(
    Backbone(),
    num_classes=3,
    min_size=128,
    max_size=128,
    rpn_anchor_generator=AnchorGenerator(((24, 36, 48),), ((1.0,),)),
    box_roi_pool=MultiScaleRoIAlign(["0"], 7, 2),
    mask_roi_pool=MultiScaleRoIAlign(["0"], 14, 2),
    rpn_post_nms_top_n_train=100,
    box_batch_size_per_image=64,
)
opt = torch.optim.Adam(model.parameters(), 1e-3)
t = time.time()
log = []
imgs = [torch.tensor(d[0]).repeat(3, 1, 1) for d in train[:800]]
tg = [target(d[2]) for d in train[:800]]
for ep in range(6):
    model.train()
    tot = 0
    order = torch.randperm(len(imgs)).split(8)
    for i in order:
        losses = model([imgs[k] for k in i], [tg[k] for k in i])
        loss = sum(losses.values())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        tot += loss.item()
    log.append(tot / len(order))
    print(ep, log[-1], time.time() - t, flush=True)
model.eval()
with torch.no_grad():
    out = [model([torch.tensor(d[0]).repeat(3, 1, 1)])[0] for d in test]
tp = fp = 0
ng = 0
ious = []
for d, o in zip(test, out):
    gt = d[2]
    used = set()
    ng += len(gt)
    for k in range(len(o["scores"])):
        if o["scores"][k] < 0.5:
            continue
        m = o["masks"][k, 0].numpy() > 0.5
        best, bi = 0, None
        for g, (c, gm) in enumerate(gt):
            if g in used or c != int(o["labels"][k]):
                continue
            v = (m & gm).sum() / (m | gm).sum()
            if v > best:
                best, bi = v, g
        if best >= 0.5:
            used.add(bi)
            tp += 1
            ious.append(best)
        else:
            fp += 1
res["mrcnn"] = dict(
    loss=log,
    precision=tp / max(tp + fp, 1),
    recall=tp / ng,
    miou=float(np.mean(ious)) if ious else 0,
    sec=time.time() - t,
    params=sum(p.numel() for p in model.parameters()),
)
cols = ["#E4572E", "#F2A93B", "#3C8D5A", "#4FA8E0", "#B86BD6"]
fig, ax = plt.subplots(2, 4, figsize=(8, 4))
for j in range(4):
    for r in range(2):
        ax[r, j].imshow(test[j][0][0], cmap="gray", vmin=0, vmax=1)
        ax[r, j].set_xticks([])
        ax[r, j].set_yticks([])
    o = out[j]
    keep = o["scores"] >= 0.5
    pred = [
        (int(l), m[0].numpy() > 0.5, float(sc))
        for l, m, sc, k in zip(o["labels"], o["masks"], o["scores"], keep)
        if k
    ]
    for r, items in enumerate([[(c, m, None) for c, m in test[j][2]], pred]):
        for n, (c, m, sc) in enumerate(items):
            rgba = np.zeros((S, S, 4))
            rgba[m] = matplotlib.colors.to_rgba(cols[n % 5], 0.65)
            ax[r, j].imshow(rgba)
            y, x = np.where(m)
            if len(x):
                ax[r, j].text(
                    x.mean(),
                    y.mean(),
                    ["", "circle", "square"][c],
                    color="white",
                    fontsize=8,
                    ha="center",
                    weight="bold",
                )
ax[0, 0].set_ylabel("Ground truth", fontsize=13)
ax[1, 0].set_ylabel("Prediction", fontsize=13)
plt.tight_layout()
plt.savefig("output/mrcnn.png", dpi=200)
plt.close()
json.dump(res, open("output/res.json", "w"), indent=1)
print(res["mrcnn"])