"""Load one of the five SegFormer-B2 versions and find the nuclei in an image.

    from load_model import load_model, predict
    model = load_model("models/V4_best_model.zip")
    probability = predict(model, image, version="V4")   # image: 512x512x3, RGB, 0-255

The result is a 512x512 map: the probability that each pixel is a nucleus.
To get separate nuclei, give it to the team's watershed with that version's settings:

    foreground_to_instances(probability, **VERSIONS["V4"]["decoder"])
"""
import io
import re
import zipfile

import torch
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

device = "cuda" if torch.cuda.is_available() else "cpu"

# "size" is the image size given to the model.
VERSIONS = {
    "V1": {"size": 512, "decoder": {"threshold": 0.5, "seed_prominence": 2.0}},
    "V2": {"size": 512, "decoder": {"threshold": 0.5, "seed_prominence": 2.0}},
    "V3": {"size": 512, "decoder": {"threshold": 0.4, "seed_prominence": 1.0}},
    "V4": {"size": 768, "decoder": {"threshold": 0.5, "seed_prominence": 1.0}},
    "V5": {"size": 768, "decoder": {"threshold": 0.5, "seed_prominence": 2.0}},
}

# Some transformers versions use other names for the same weights.
RENAMES = [
    (r"segformer\.stages\.(\d+)\.patch_embeddings\.", r"segformer.encoder.patch_embeddings.\1."),
    (r"segformer\.stages\.(\d+)\.blocks\.(\d+)\.", r"segformer.encoder.block.\1.\2."),
    (r"segformer\.stages\.(\d+)\.layer_norm\.", r"segformer.encoder.layer_norm.\1."),
    (r"\.layernorm_before\.", ".layer_norm_1."),
    (r"\.layernorm_after\.", ".layer_norm_2."),
    (r"\.attention\.q_proj\.", ".attention.self.query."),
    (r"\.attention\.k_proj\.", ".attention.self.key."),
    (r"\.attention\.v_proj\.", ".attention.self.value."),
    (r"\.attention\.o_proj\.", ".attention.output.dense."),
    (r"\.attention\.sequence_reduction\.sequence_reduction\.", ".attention.self.sr."),
    (r"\.attention\.sequence_reduction\.layer_norm\.", ".attention.self.layer_norm."),
    (r"\.mlp\.fc(\d)\.", r".mlp.dense\1."),
    (r"decode_head\.linear_projections\.", "decode_head.linear_c."),
]


def old_name(name):
    for new, old in RENAMES:
        name = re.sub(new, old, name)
    return name


def load_model(path):
    """path: the .zip from the models folder, or the .pt file inside it."""
    source = path
    if str(path).endswith(".zip"):
        with zipfile.ZipFile(path) as file:
            source = io.BytesIO(file.read(next(n for n in file.namelist() if n.endswith(".pt"))))
    model = SegformerForSemanticSegmentation(SegformerConfig(
        depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768, num_labels=2,
    ))
    weights = torch.load(source, map_location="cpu", weights_only=True)
    names = {old_name(name): name for name in model.state_dict()}
    weights = {names[old_name(name)]: value for name, value in weights.items()}
    model.load_state_dict(weights)      # stops if anything is missing
    return model.to(device).eval()


@torch.no_grad()
def predict(model, image, version):
    size = VERSIONS[version]["size"]
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    x = torch.as_tensor(image, device=device).permute(2, 0, 1)[None].float() / 255
    x = (x - mean) / std
    if size != 512:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    logits = model(pixel_values=x).logits
    logits = F.interpolate(logits.float(), size=(512, 512), mode="bilinear", align_corners=False)
    return logits.softmax(dim=1)[0, 1].cpu().numpy()
