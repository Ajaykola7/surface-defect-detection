"""Three detectors with one interface: heat(images) gives a map per image, score(images) one number per image."""
import cv2
import numpy as np


class Contrast:
    """The classic rule: subtract the local average, then look for pixels that stick out."""
    name = "Contrast rule"

    def heat(self, images):
        x = images.astype(np.float32)
        return np.array([cv2.GaussianBlur(np.abs(i - cv2.GaussianBlur(i, (0, 0), 12)), (0, 0), 1.0) for i in x])

    def score(self, images):
        return self.heat(images).reshape(len(images), -1).max(1)


class NormalTexture:
    """Learns what good material looks like, from good images only.

    Every pixel is described by its response to a set of filters (edges and lines at several sizes). On good
    material those responses form one cloud, described by a mean and a covariance. The heat is the Mahalanobis
    distance from that cloud: how unusual a spot is, given how much good material varies anyway.
    """
    name = "Learned from good parts only"

    def __init__(self, sigmas=(1.0, 2.0, 4.0, 8.0)):
        self.sigmas = sigmas

    def features(self, image):
        x = image.astype(np.float32)
        x = x - cv2.GaussianBlur(x, (0, 0), 24)             # ignore the overall light level
        out = []
        for s in self.sigmas:
            g = cv2.GaussianBlur(x, (0, 0), s)
            dx, dy = cv2.Sobel(g, cv2.CV_32F, 1, 0) * s, cv2.Sobel(g, cv2.CV_32F, 0, 1) * s
            dxx, dyy, dxy = (cv2.Sobel(g, cv2.CV_32F, *o) * s * s for o in ((2, 0), (0, 2), (1, 1)))
            out += [g, dx, dy, dxx, dyy, dxy]
        return np.stack(out, axis=-1)

    def fit(self, good):
        f = np.concatenate([self.features(i)[::3, ::3].reshape(-1, 6 * len(self.sigmas)) for i in good]).astype(float)
        self.mean = f.mean(0)
        cov = np.cov(f, rowvar=False)
        self.whiten = np.linalg.cholesky(np.linalg.inv(cov + 1e-6 * np.trace(cov) / len(cov) * np.eye(len(cov))))
        return self

    def heat(self, images):
        out = []
        for i in images:
            z = (self.features(i) - self.mean) @ self.whiten
            out.append(cv2.GaussianBlur((z ** 2).sum(-1).astype(np.float32), (0, 0), 1.0))
        return np.array(out)

    def score(self, images):
        return self.heat(images).reshape(len(images), -1).max(1)


class SmallCNN:
    """A small segmentation network, trained on labelled defects."""
    name = "CNN trained on labelled defects"

    def __init__(self, seed=0, epochs=30):
        self.seed, self.epochs = seed, epochs

    @staticmethod
    def _prepare(images):
        import torch

        x = torch.from_numpy(images.astype(np.float32))[:, None]
        return (x - x.mean((2, 3), keepdim=True)) / 12.0

    def fit(self, images, masks):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        layers, width = [], 1
        for out, dilation in ((16, 1), (16, 1), (24, 2), (24, 4), (24, 8)):
            layers += [nn.Conv2d(width, out, 3, padding=dilation, dilation=dilation), nn.BatchNorm2d(out), nn.ReLU()]
            width = out
        self.net = nn.Sequential(*layers, nn.Conv2d(width, 1, 1))
        x, y = self._prepare(images), torch.from_numpy(masks.astype(np.float32))[:, None]
        steps = max(self.epochs * len(x) // 16, 300)        # small training sets still get enough steps
        opt = torch.optim.AdamW(self.net.parameters(), lr=3e-3)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=steps)
        loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.0))
        self.net.train()
        for _ in range(steps):
            i = torch.from_numpy(rng.choice(len(x), min(16, len(x)), replace=False))
            r, c = rng.integers(0, x.shape[2] - 64 + 1, 2)      # random crops: faster, and more variety
            a, b = x[i, :, r:r + 64, c:c + 64], y[i, :, r:r + 64, c:c + 64]
            if rng.random() < 0.5:
                a, b = a.flip(3), b.flip(3)
            if rng.random() < 0.5:
                a, b = a.flip(2), b.flip(2)
            opt.zero_grad()
            loss(self.net(a), b).backward()
            opt.step()
            plan.step()
        self.net.eval()
        return self

    def heat(self, images):
        import torch

        with torch.no_grad():
            return np.concatenate([self.net(self._prepare(images[i:i + 64]))[:, 0].numpy() for i in range(0, len(images), 64)])

    def score(self, images):
        heat = self.heat(images)
        return np.array([cv2.GaussianBlur(h, (0, 0), 1.0).max() for h in heat])
