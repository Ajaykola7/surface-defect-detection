# surface-defect-detection

Finding scratches, stains, bubbles and pinholes on a brushed surface, three ways: a simple contrast rule, a model that has only ever seen **good** material, and a small CNN trained on labelled defects. The question is the one a production line faces early on: there are thousands of good parts and almost no pictures of bad ones, so what should you build?

![The four defects, what looks unusual about them, and how many each method catches](docs/defects.png)

## Results

`python3 run_study.py`: 200 test images of each defect and 1,000 good ones. Each method's limit is set on 1,000 *other* good images to reject 1% of good parts. The table shows the share of defects **caught** at that limit. CNN rows are averages of 3 trainings; brackets show the lowest and highest.

| Detector | scratch | stain | bubble | pinhole | False rejects |
|---|---|---|---|---|---|
| Contrast rule | 4% | 4% | 26% | 40% | 1.0% |
| Learned from good parts only | 100% | 55% | 100% | 100% | 0.8% |
| CNN, 160 labelled defects of all four kinds | 67% | 80% | 89% | 96% | 1.0% |
| CNN, 160 labelled defects, **this kind left out** | 72% (56% to 82%) | 54% (48% to 61%) | 79% (64% to 95%) | 99% (98% to 100%) | 1.2% |

### What the numbers say

- **With few defect pictures, start by learning what good looks like.** That model saw 200 good images and no defects. It caught all but one of the 600 scratches, bubbles and pinholes, and fits in about two seconds.
- **It has a clear weak spot: stains.** A stain is large, soft and low in contrast, so no small patch of it looks unusual. The CNN, which saw labelled stains, caught 80% against 55%.
- **The CNN needs many labels.** See below: even with 160 labelled defects it is behind on scratches and bubbles.
- **I expected the CNN to fail on a defect it was never shown. Mostly it did not.** Leaving out stains cost it the most (80% to 54%) and bubbles cost some, but scratches and pinholes did not get worse. The spread between trainings is wide, so small differences here mean nothing.
- **The contrast rule fails** because the brushed grain itself has as much contrast as many of the defects.

A sensible system here would run the good-parts model from day one, collect the rejects, and add a trained model for stains once there are enough of them.

### How many labelled defects does the CNN need?

The same number of good images is added each time.

| Labelled defects for the CNN | scratch | stain | bubble | pinhole | False rejects |
|---|---|---|---|---|---|
| 8 | 34% | 30% | 41% | 32% | 1.3% |
| 20 | 45% | 45% | 56% | 46% | 0.8% |
| 40 | 46% | 62% | 69% | 58% | 0.8% |
| 160 | 67% | 80% | 89% | 96% | 1.0% |

### Ranking quality

AUROC: the chance that a defective part scores higher than a good one. 0.5 is guessing.

| AUROC | scratch | stain | bubble | pinhole |
|---|---|---|---|---|
| Contrast rule | 0.676 | 0.541 | 0.812 | 0.844 |
| Learned from good parts only | 1.000 | 0.902 | 1.000 | 1.000 |
| CNN, 160 labelled defects of all four kinds | 0.980 | 0.961 | 0.993 | 0.999 |

AUROC can flatter a detector. The CNN's 0.980 on scratches sounds excellent, but at a limit a factory could live with it misses a third of them. Choose a detector at the false reject rate you will really run.

### Does it point at the right place?

| Hottest spot is on the defect | scratch | stain | bubble | pinhole |
|---|---|---|---|---|
| Contrast rule | 52% | 22% | 68% | 75% |
| Learned from good parts only | 100% | 78% | 100% | 100% |
| CNN, 160 labelled defects of all four kinds | 99% | 94% | 100% | 100% |

## How it works

| Method | Idea | Code |
|---|---|---|
| Contrast rule | Subtract the local average, look for pixels that stick out. | `Contrast` |
| Learned from good parts | Describe each pixel by 24 filter responses (edges and lines at 4 sizes). On good material these form one cloud. Score each pixel by its Mahalanobis distance from that cloud. | `NormalTexture` |
| CNN | Five dilated convolution layers that mark defect pixels, trained in PyTorch on labelled masks. | `SmallCNN` |

All three are in `surface/detectors.py` and share one interface: `heat(images)` gives a map, `score(images)` gives one number per image.

```python
from surface.detectors import NormalTexture
from surface.metrics import threshold

model = NormalTexture().fit(good_images)                      # 8-bit grey, shape (n, height, width)
limit = threshold(model.score(other_good_images), 0.01)       # never the images it was fitted on
reject = model.score(new_images) > limit
```

## Quick start

Python 3.9+, NumPy, OpenCV and PyTorch (CPU is enough). Matplotlib is only needed for the figure.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .    # 12 tests, under a minute
python3 run_study.py --seeds 1                # a quicker look
python3 run_study.py                          # the tables above; trains 24 networks, about 35 minutes
```

## Limits

- **Simulated images.** Good material here is the same everywhere, which suits a model that learns one cloud of "normal". Real material changes between lots, and that would raise its false rejects.
- The CNN is small, trained from scratch, and was not tuned much. A larger network, or one pretrained on real photos, would probably need fewer labels. This is not a verdict on CNNs.
- Defect strength was chosen to be hard but visible. The percentages depend on that choice; the comparison between methods matters more than the exact values.
- One defect per image, and a fixed grain direction.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT. See [LICENSE](LICENSE).
