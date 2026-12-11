"""Drawing a graph into an image."""

import networkx as nx
import numpy as np


def graph_to_img(
        graph: nx.Graph,
        img_shape: tuple[int, ...] | None = None,
        node_color: tuple[int, int, int] = (255, 0, 0),
        node_pixels_color: tuple[int, int, int] = (255, 255, 255),
        edge_color: tuple[int, int, int] = (0, 0, 255),
        out_img: np.ndarray | None = None,
        ) -> np.ndarray:
    """Draws a NetworkX graph into an image array.

    Requires nodes to have 'pixels' attributes and edges to have 'path' attributes.
    Optionally uses 'center' node attributes for the node center color.

    Args:
        graph: Graph whose nodes contain 'pixels' and optionally 'center' attributes,
            and whose edges contain a 'path' attribute.
        img_shape: Shape of the output image. If None, uses `graph.graph['img_shape']`.
        node_color: RGB color for the center pixel of each node.
        node_pixels_color: RGB color for all non-center pixels of each node.
        edge_color: RGB color for the edge path pixels.
        out_img: If provided, the graph is drawn onto this array. Otherwise a new
            array is created.

    Returns:
        Image array with the graph drawn onto it.
    """

    if img_shape is None:
        img_shape = graph.graph["img_shape"]

    if out_img is None:
        out_img = np.zeros((*img_shape, 3), dtype=np.uint8)

    for _, pixels in graph.nodes(data="pixels"):
        for pixel in pixels:
            out_img[tuple(pixel)] = node_pixels_color

    has_center = all("center" in graph.nodes[n] for n in graph.nodes)
    if has_center:
        for _, center in graph.nodes(data="center"):
            out_img[tuple(center)] = node_color

    for _, _, path in graph.edges(data="path"):
        for pixel in path:
            out_img[tuple(pixel)] = edge_color

    return out_img
