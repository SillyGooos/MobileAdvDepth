#!/usr/bin/env python3
"""Make a visual-only Gazebo corridor variant from the standard SDF world."""

import argparse
from pathlib import Path
from xml.etree import ElementTree

from shared_cli_helpers import ROOT

WALL_COLORS = {
    "north_wall": "0.83 0.39 0.31 1",  # terracotta
    "south_wall": "0.27 0.68 0.43 1",  # green
    "east_wall": "0.88 0.68 0.27 1",  # gold
    "west_wall": "0.60 0.43 0.72 1",  # violet
}


REAR_SPOTLIGHT = """
<light name="rear_spotlight" type="spot">
  <pose>0.55 2 2.7 0 0 0</pose>
  <direction>1 0 -0.20</direction>
  <diffuse>1 0.96 0.90 1</diffuse>
  <specular>0.15 0.15 0.15 1</specular>
  <cast_shadows>true</cast_shadows>
  <attenuation>
    <range>16</range>
    <constant>0.65</constant>
    <linear>0.10</linear>
    <quadratic>0.012</quadratic>
  </attenuation>
  <spot>
    <inner_angle>0.50</inner_angle>
    <outer_angle>1.05</outer_angle>
    <falloff>1</falloff>
  </spot>
</light>
"""


def main() -> None:
    """Write a corridor copy with colored walls and the selected lighting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lighting", choices=("rear-spot", "baseline"), default="rear-spot",
                        help="rear spotlight with falloff, or original lighting")
    args = parser.parse_args()
    source = ROOT / "sim/ros2_interface/worlds/corridor.sdf"
    if source.resolve() == args.out.resolve():
        parser.error("--out must differ from the standard corridor world")

    tree = ElementTree.parse(source)
    for wall_name, rgba in WALL_COLORS.items():
        material = tree.find(f"./world/model[@name='{wall_name}']/link/visual/material")
        if material is None:
            raise ValueError(f"missing visual material for {wall_name}")
        for component in ("ambient", "diffuse"):
            material.find(component).text = rgba
    if args.lighting == "rear-spot":
        world = tree.find("./world")
        ceiling_light = world.find("./light[@name='ceiling_light']")
        if ceiling_light is None:
            raise ValueError("missing baseline ceiling light")
        index = list(world).index(ceiling_light)
        world.remove(ceiling_light)
        world.insert(index, ElementTree.fromstring(REAR_SPOTLIGHT))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(args.out, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    main()
