"""Drawing a graph into an image."""

import networkx as nx
import numpy as np


def draw_graph(
        graph: nx.Graph,
        image_shape: tuple[int, ...] | None = None,
        node_color: tuple[int, int, int] = (255, 0, 0),
        node_voxels_color: tuple[int, int, int] = (255, 255, 255),
        edge_color: tuple[int, int, int] = (0, 0, 255),
        out_image: np.ndarray | None = None,
        ) -> np.ndarray:
    """Draws a NetworkX graph into an image array.

    Requires nodes to have 'skeleton_voxels' attributes and edges to have 'skeleton_path'
    attributes. Optionally uses 'center' node attributes for the node center color.

    Args:
        graph: Graph whose nodes contain 'skeleton_voxels' and optionally 'center' attributes,
            and whose edges contain a 'skeleton_path' attribute.
        image_shape: Shape of the output image. If None, uses `graph.graph['image_shape']`.
        node_color: RGB color for the center voxel of each node.
        node_voxels_color: RGB color for the skeleton voxels of each node other than its center.
        edge_color: RGB color for the edge path voxels.
        out_image: If provided, the graph is drawn onto this array. Otherwise a new
            array is created.

    Returns:
        Image array with the graph drawn onto it.
    """

    if image_shape is None:
        image_shape = graph.graph["image_shape"]

    if out_image is None:
        out_image = np.zeros((*image_shape, 3), dtype=np.uint8)

    for _, voxels in graph.nodes(data="skeleton_voxels"):
        for voxel in voxels:
            out_image[tuple(voxel)] = node_voxels_color

    has_center = all("center" in graph.nodes[n] for n in graph.nodes)
    if has_center:
        for _, center in graph.nodes(data="center"):
            out_image[tuple(center)] = node_color

    for _, _, path in graph.edges(data="skeleton_path"):
        for voxel in path:
            out_image[tuple(voxel)] = edge_color

    return out_image
