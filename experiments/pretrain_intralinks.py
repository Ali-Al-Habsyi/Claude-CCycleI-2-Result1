"""Pre-train (and cache) intralink autoencoders of a world.

Usage: python experiments/pretrain_intralinks.py [world] [node ...]
  world ∈ {star5, random<N>, cluster32}; default star5 with all nodes.
"""
import sys

from common import default_world, get_intralink, load_data, log

from creation.world import World, WorldSpec


def world_from_name(name: str) -> World:
    from common import world_by_name
    return world_by_name(name)


if __name__ == "__main__":
    wname = sys.argv[1] if len(sys.argv) > 1 else "star5"
    world = world_from_name(wname)
    data = load_data(world)
    nodes = sys.argv[2:] or world.spec.names
    for node in nodes:
        log(f"training intralink {wname}/{node}")
        link = get_intralink(world, data, node, verbose=True)
        log(f"done {node}: {link.num_parameters()} parameters")
