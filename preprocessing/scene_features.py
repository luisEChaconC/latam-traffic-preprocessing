import hashlib
import io
import re
import subprocess

from PIL import Image, ImageOps

from .utils import source_path

DIMENSIONS = {"dinov2_vits14": 384, "convnext_tiny": 768, "cosplace_resnet18": 512}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_encoder(model, weights, digest, source, revision, device):
    import torch

    if model not in DIMENSIONS or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Expected a supported model and a lowercase checkpoint SHA-256")

    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Checkpoint SHA-256 does not match")
        stream.seek(0)
        state = torch.load(stream, weights_only=True, map_location="cpu")

    if model == "convnext_tiny":
        from torchvision.models import convnext_tiny

        encoder = convnext_tiny(weights=None)
        encoder.load_state_dict(state)
        encoder.classifier = encoder.classifier[:2]
    elif model == "dinov2_vits14":
        if source is None:
            raise ValueError("DINOv2 requires a pinned local source checkout")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("DINOv2 requires the full pinned Git commit")
        try:
            head = subprocess.check_output(
                ["git", "-C", str(source), "rev-parse", "HEAD"],
                text=True,
            ).strip()
            dirty = subprocess.check_output(
                ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all"],
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            raise ValueError("Could not verify the local DINOv2 checkout") from exc
        if head != revision or dirty:
            raise ValueError("DINOv2 checkout must match the pinned clean revision")
        encoder = torch.hub.load(str(source.resolve()), model, source="local", pretrained=False)
        encoder.load_state_dict(state)
    else:
        from torch import nn
        from torchvision.models import resnet18

        backbone = resnet18(weights=None)
        encoder = nn.Module()
        encoder.backbone = nn.Sequential(*list(backbone.children())[:-2])
        encoder.aggregation = nn.Sequential(
            nn.Identity(), nn.Module(), nn.Flatten(1), nn.Linear(512, 512), nn.Identity()
        )
        encoder.aggregation[1].p = nn.Parameter(torch.ones(1) * 3)
        encoder.load_state_dict(state)

        def encode(batch):
            values = torch.nn.functional.normalize(encoder.backbone(batch), dim=1)
            power = encoder.aggregation[1].p
            values = values.clamp_min(1e-6).pow(power).mean(dim=(2, 3)).pow(1 / power)
            return encoder.aggregation[3](values)

    encoder.requires_grad_(False)
    encoder.to(device=device, dtype=torch.float32).eval()
    return encode if model == "cosplace_resnet18" else encoder


def extract(root, images, encoder, dimension, batch_size, device):
    import numpy as np
    import torch

    ids, failures, hashes, batches = [], {}, {}, []
    pending = []

    def flush():
        if not pending:
            return

        with torch.inference_mode():
            out = encoder(torch.from_numpy(np.stack(pending)).to(device)).float().cpu()

        if tuple(out.shape) != (len(pending), dimension):
            raise ValueError("Unexpected embedding shape")

        norms = torch.linalg.vector_norm(out, dim=1, keepdim=True)
        if not torch.isfinite(out).all() or not torch.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Encoder produced a nonfinite or zero embedding")

        batches.append((out / norms).numpy())
        pending.clear()

    mean = np.array(MEAN, dtype=np.float32)
    std = np.array(STD, dtype=np.float32)

    for row in images:
        path = source_path(root, row.image_path)

        try:
            content = path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            with Image.open(io.BytesIO(content)) as original:
                frame = ImageOps.exif_transpose(original).convert("RGB")
                width, height = frame.size
                scale = 224 / max(width, height)
                size = (max(1, round(width * scale)), max(1, round(height * scale)))
                pixels = np.asarray(frame.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
        except (OSError, Image.DecompressionBombError):
            failures[row.image_id] = "unreadable"
            continue

        if row.image_hash is not None and digest != row.image_hash:
            failures[row.image_id] = "changed_content"
            continue

        x, y = (224 - size[0]) // 2, (224 - size[1]) // 2
        canvas = np.zeros((224, 224, 3), dtype=np.float32)
        canvas[y : y + size[1], x : x + size[0]] = (pixels / 255 - mean) / std
        pending.append(canvas.transpose(2, 0, 1))
        ids.append(row.image_id)
        hashes[row.image_id] = digest

        if len(pending) == batch_size:
            flush()

    flush()
    vectors = np.concatenate(batches) if batches else np.empty((0, dimension), np.float32)
    return ids, vectors, failures, hashes
