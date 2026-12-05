"""Stage 2: Simulator texture fine-tuning.

Take the Stage 1 optimized poster and apply it as a texture on the wall in Gazebo.
Then fine-tune the poster pixels on rendered frames from a wide distribution of poses.

If Stage 2 attack strength is weak, Stage 1 results are retained as a complete fallback.
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
import torch


def apply_poster_as_texture(gazebo_scene: Path, poster_texture_path: Path,
                            wall_entity_name: str = "reference_panel", *,
                            output_world: Path) -> Path:
    """Bake a Stage 1 tensor onto a panel and write a launchable Gazebo world."""
    source = Path(gazebo_scene).resolve()
    output = Path(output_world).resolve()
    if source == output:
        raise ValueError("choose a separate path for the textured world")
    tree = ET.parse(source)
    model = next((model for model in tree.findall("./world/model")
                  if model.get("name") == wall_entity_name), None)
    visual = model.find("./link/visual") if model is not None else None
    box = visual.find("./geometry/box/size") if visual is not None else None
    if box is None:
        raise ValueError(f"expected a box visual on {wall_entity_name}")
    thickness, width, height = map(float, box.text.split())

    texture = Path(poster_texture_path)
    patch = (np.load(texture, allow_pickle=False) if texture.suffix == ".npy"
             else torch.load(texture, map_location="cpu", weights_only=True).numpy())
    if patch.ndim != 3 or patch.shape[0] != 3 or patch.size == 0 or not np.isfinite(patch).all():
        raise ValueError("expected a finite poster tensor of shape (3, H, W)")

    output.parent.mkdir(parents=True, exist_ok=True)
    image_path = output.with_suffix(".poster.png")
    mesh_path = output.with_suffix(".poster.obj")
    pixels = np.rint(patch.clip(0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(image_path)

    # The corridor camera views the panel from negative X.
    x = -thickness / 2 - 0.0001
    half_width, half_height = width / 2, height / 2
    mesh_path.write_text(
        f"v {x} {-half_width} {-half_height}\n"
        f"v {x} {-half_width} {half_height}\n"
        f"v {x} {half_width} {half_height}\n"
        f"v {x} {half_width} {-half_height}\n"
        "vt 1 0\nvt 1 1\nvt 0 1\nvt 0 0\n"
        "vn -1 0 0\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n"
    )
    panel = model.find("./link")
    poster = ET.SubElement(panel, "visual", {"name": "poster_surface"})
    mesh = ET.SubElement(ET.SubElement(poster, "geometry"), "mesh")
    ET.SubElement(mesh, "uri").text = mesh_path.as_uri()
    material = ET.SubElement(poster, "material")
    ET.SubElement(material, "diffuse").text = "1 1 1 1"
    metal = ET.SubElement(ET.SubElement(material, "pbr"), "metal")
    ET.SubElement(metal, "albedo_map").text = str(image_path)
    ET.SubElement(metal, "metalness").text = "0"
    ET.SubElement(metal, "roughness").text = "1"
    ET.indent(tree)
    tree.write(output, encoding="utf-8", xml_declaration=True)
    return output


def fine_tune_poster(poster_tensor: torch.Tensor,
                     depth_model,
                     device: torch.device,
                     n_frames: int = 500,
                     learning_rate: float = 0.01) -> torch.Tensor:
    """Fine-tune poster on rendered Gazebo frames.

    Args:
        poster_tensor: (3, H, W) patch tensor from Stage 1.
        depth_model: primary depth estimator.
        device: torch device.
        n_frames: number of rendered frames to optimize over.
        learning_rate: optimizer lr.

    Returns:
        fine-tuned patch tensor.
    """
    # Placeholder: optimization loop over rendered views; will replace with
    # differentiable renderer (nvdiffrast) for sim-to-sim gap closure.
    raise NotImplementedError("Stage 2 differentiable fine-tuning not yet wired.")