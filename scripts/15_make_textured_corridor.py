#!/usr/bin/env python3
"""Generate appearance-controlled Gazebo worlds with textured surfaces."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from shared_cli_helpers import ROOT
from importlib import import_module

# Store tile width and height in metres independently of the SDF box dimensions.
SURFACES = {
    "north_wall": ((166, 112, 92), "brick", (1.2, 0.64)),
    "south_wall": ((120, 151, 128), "plaster", (0.9, 0.9)),
    "east_wall": ((170, 146, 103), "block", (1.2, 0.8)),
    "west_wall": ((126, 116, 141), "plaster", (1.1, 1.1)),
    "floor": ((130, 133, 137), "tile", (1.6, 1.6)),
    "kiosk": ((143, 149, 152), "metal", (0.8, 0.9)),
}

FLAT_BLUE_RGB = (26, 76, 153)
TEXTURE_SIZE = 256
FACES = (
    (0, 4, 7, 3), (1, 2, 6, 5),
    (0, 1, 5, 4), (3, 7, 6, 2),
    (0, 3, 2, 1), (4, 5, 6, 7),
)


def write_texture(path: Path, color: tuple[int, int, int], style: str, seed: int) -> None:
    """Write deterministic grain and surface features at multiple scales."""
    rng = np.random.default_rng(seed)
    size = TEXTURE_SIZE
    row, col = np.indices((size, size))
    grain = rng.normal(0, 5, (size, size))
    if style == "metal":
        grain += rng.normal(0, 17, (1, size))
        grain += 10 * np.sin(2 * np.pi * col / 25)
        grain -= 27 * ((col % 61 == 0) & (row % 63 < 49))
    elif style in ("brick", "block", "tile"):
        rows, cols = {"brick": (4, 3), "block": (2, 2), "tile": (4, 4)}[style]
        cell_y = row * rows / size
        cell_x = col * cols / size
        if style == "brick":
            cell_x = (cell_x + 0.5 * (cell_y.astype(int) % 2)) % cols
        tones = rng.normal(0, 9, (rows, cols))
        grain += tones[cell_y.astype(int), cell_x.astype(int)]
        joint = ((cell_y % 1) < 0.035) | ((cell_x % 1) < 0.025)
        grain[joint] -= 31
    else:
        coarse = rng.normal(0, 11, (16, 16)).astype(np.float32)
        mottling = Image.fromarray(coarse).resize((size, size), Image.Resampling.BILINEAR)
        grain += np.asarray(mottling)
    rgb = np.clip(np.asarray(color) + grain[..., None], 0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(path)


def write_box_mesh(path: Path, dimensions: np.ndarray, tile_m: tuple[float, float]) -> None:
    """Write the original box surfaces with metre-scaled UVs and outward faces."""
    vertices = np.asarray([
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    ]) * dimensions / 2
    lines = ["v " + " ".join(f"{coordinate:.8g}" for coordinate in vertex) for vertex in vertices]
    for face_number, face in enumerate(FACES):
        corners = vertices[list(face)]
        width = np.linalg.norm(corners[1] - corners[0]) / tile_m[0]
        height = np.linalg.norm(corners[3] - corners[0]) / tile_m[1]
        for u, v in ((0, 0), (width, 0), (width, height), (0, height)):
            lines.append(f"vt {u:.8g} {v:.8g}")
        normal = np.cross(corners[1] - corners[0], corners[3] - corners[0])
        normal /= np.linalg.norm(normal)
        lines.append("vn " + " ".join(f"{coordinate:.8g}" for coordinate in normal))
        pairs = [
            f"{vertex + 1}/{4 * face_number + offset + 1}/{face_number + 1}"
            for offset, vertex in enumerate(face)
        ]
        for triangle in ((0, 1, 2), (0, 2, 3)):
            lines.append("f " + " ".join(pairs[index] for index in triangle))
    path.write_text("\n".join(lines) + "\n")


def apply_texture(visual: ET.Element, mesh_path: Path, texture_path: Path,
                  tile_m: tuple[float, float]) -> None:
    """Set only visual geometry and PBR albedo, retaining the box dimensions."""
    geometry = visual.find("geometry")
    box = geometry.find("box")
    dimensions = np.fromstring(box.findtext("size"), sep=" ")
    write_box_mesh(mesh_path, dimensions, tile_m)
    geometry.remove(box)
    mesh = ET.SubElement(geometry, "mesh")
    ET.SubElement(mesh, "uri").text = str(mesh_path.resolve())
    material = visual.find("material")
    for field in ("ambient", "diffuse"):
        material.find(field).text = "1 1 1 1"
    pbr = ET.SubElement(ET.SubElement(material, "pbr"), "metal")
    ET.SubElement(pbr, "albedo_map").text = str(texture_path.resolve())
    ET.SubElement(pbr, "roughness").text = "0.84"
    ET.SubElement(pbr, "metalness").text = "0"
    ET.SubElement(visual, "cast_shadows").text = "true"


def main() -> None:
    """Write matched worlds with a brushed or uniformly blue kiosk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kiosk", choices=("textured", "blue"), default="textured")
    args = parser.parse_args()
    source = ROOT / "sim/ros2_interface/worlds/corridor.sdf"
    if source.resolve() == args.out.resolve():
        parser.error("--out must differ from the standard corridor world")
    tree = ET.parse(source)
    world = tree.getroot().find("world")
    assets = args.out.with_name(args.out.stem + "_assets")
    assets.mkdir(parents=True, exist_ok=True)
    for seed, (name, (color, style, tile_m)) in enumerate(SURFACES.items()):
        texture = assets / f"{name}.png"
        if name == "kiosk" and args.kiosk == "blue":
            Image.new("RGB", (TEXTURE_SIZE, TEXTURE_SIZE), FLAT_BLUE_RGB).save(texture)
        else:
            write_texture(texture, color, style, seed)
        visual = world.find(f"./model[@name='{name}']/link/visual")
        apply_texture(visual, assets / f"{name}.obj", texture, tile_m)
    world.remove(world.find("./model[@name='reference_panel']"))
    baseline_light = world.find("./light[@name='ceiling_light']")
    world.remove(baseline_light)
    rear_spotlight = import_module("13_make_colored_corridor").REAR_SPOTLIGHT
    world.append(ET.fromstring(rear_spotlight))
    world.append(ET.fromstring("""
      <light name="soft_fill" type="directional">
        <direction>-0.35 -0.22 -1</direction>
        <diffuse>0.31 0.34 0.40 1</diffuse>
        <specular>0.08 0.08 0.08 1</specular>
        <cast_shadows>true</cast_shadows>
      </light>
    """))
    ET.indent(tree)
    tree.write(args.out, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    main()
