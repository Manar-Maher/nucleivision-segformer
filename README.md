# NucleiVision: SegFormer-B2, versions V1 to V5

Five trained versions of one model (SegFormer with the `nvidia/mit-b2` encoder) that finds cell nuclei in the NuInsSeg tissue images. Each file is the best epoch of its run, chosen by validation PQ.

**V4 is the final version**, because it has the best validation PQ.

The models are in the `models` folder. Each one is a `.zip` with the original `best_model.pt` inside, because the `.pt` (about 110 MB) is over GitHub's 100 MiB limit. V4 is there now, and V1, V2, V3 and V5 will be added.

| Version | File | Image size | Gap weight | Stain colors | Best epoch |
|---|---|---|---|---|---|
| V1 | `V1_best_model.zip` | 512 | none | no | 42 |
| V2 | `V2_best_model.zip` | 512 | 2 | no | 42 |
| V3 | `V3_best_model.zip` | 512 | 3 | no | 34 |
| **V4** | `V4_best_model.zip` | 768 | 2 | no | 37 |
| V5 | `V5_best_model.zip` | 768 | 2 | yes | 25 |

- **Gap weight:** extra weight in the loss on the background between two close nuclei.
- **Stain colors:** random changes to the stain colors of the training images.
- For 768, the image is enlarged before the model and the result is brought back to 512.

## Validation scores (86 images)

| Version | PQ | AJI+ | Dice | F1 | Merges per image | Splits per image | Watershed: threshold / seed prominence |
|---|---|---|---|---|---|---|---|
| V1 | 0.470 | 0.579 | 0.841 | 0.626 | 6.87 | 5.20 | 0.5 / 2.0 |
| V2 | 0.476 | 0.584 | 0.841 | 0.633 | 6.31 | 5.55 | 0.5 / 2.0 |
| V3 | 0.476 | 0.591 | 0.844 | 0.636 | 5.58 | 6.72 | 0.4 / 1.0 |
| **V4** | **0.485** | **0.594** | 0.843 | **0.646** | 5.60 | 6.92 | 0.5 / 1.0 |
| V5 | 0.483 | 0.588 | 0.845 | 0.642 | 6.42 | 6.06 | 0.5 / 2.0 |

Each version was trained once, so small differences between them may be chance.

## Use a model

Clone or download this repository, then run this from its folder:

```python
from load_model import load_model, predict

model = load_model("models/V4_best_model.zip")
probability = predict(model, image, version="V4")  # image: 512x512x3, RGB, 0-255
```

It needs `torch` and `transformers`. The result is the probability that each pixel is a nucleus. The team's `foreground_to_instances` then splits it into separate nuclei, using the watershed settings above.
