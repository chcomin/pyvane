import networkx as nx
import numpy as np
import pytest

from pyvane.graph.build import build
from pyvane.refinement import MergeDegreeTwo, PruneBulges, Refiner
from pyvane.refinement.bulges import LeafMaps, bulge_region, corner_region, cut_bulge
from pyvane.refinement.projection import junction_leaves
from pyvane.skeletonization.lee import skeletonize


def _capsule(shape, start, end, radius):
    rows, cols = np.indices(shape)
    p = np.stack([rows, cols], -1).astype(float)
    a, b = np.asarray(start, float), np.asarray(end, float)
    t = np.clip(((p - a) @ (b - a)) / max((b - a) @ (b - a), 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * (b - a)), axis=-1) <= radius


def _loop_with_bump(bump_height):
    """A closed rectangular loop of vessels of radius 4 with a bump of radius 3 on its top side,
    reaching ``bump_height`` voxels beyond the vessel's surface."""
    shape = (170, 170)
    corners = [(60, 20), (60, 150), (150, 150), (150, 20), (60, 20)]
    label = np.zeros(shape, bool)
    for a, b in zip(corners[:-1], corners[1:]):
        label |= _capsule(shape, a, b, 4)
    label |= _capsule(shape, (60, 85), (60 - 4 - bump_height + 3, 85), 3)
    return label


def _t_junction(branch_length, branch_radius=3, vessel_radius=4):
    """A horizontal vessel with a vertical branch going up from its middle, the branch's end
    ``branch_length`` voxels above the vessel's axis."""
    shape = (120, 121)
    label = _capsule(shape, (90, 10), (90, 110), vessel_radius)
    label |= _capsule(shape, (90, 60), (90 - branch_length, 60), branch_radius)
    return label


def _cut_bulges(label):
    graph = Refiner(repeated_steps=(MergeDegreeTwo(),), final_steps=(),
                    record_decisions=False).run(build(skeletonize(label)), label).graph
    maps = LeafMaps(graph, label)
    found = {}
    for tip, parent, data in junction_leaves(graph):
        key = next(k for k, d in graph[tip][parent].items() if d is data)
        found[tuple(int(c) for c in graph.nodes[tip]["center"])] = cut_bulge(
            graph, tip, parent, key, maps)
    return found


def test_bulge_of_a_bump_is_its_height_over_its_radius():
    # the bump's mouth is its own width, 2 * (3 + 0.5) at the vessel's surface, and its label
    # reaches bump_height - 0.5 beyond the corners' voxel centers; the corner spur of the loop is
    # a bump of its own, much smaller
    for height in (6, 10, 18):
        parts = _cut_bulges(_loop_with_bump(height))
        (bump,) = [p for tip, p in parts.items() if tip[0] < 60]
        (corner,) = [p for tip, p in parts.items() if tip[0] > 140]
        assert bump["radius"] == pytest.approx(3.5)
        assert bump["length"] + bump["stretch"] == pytest.approx(height - 0.5, abs=0.5)
        assert bump["bulge"] == pytest.approx((height - 0.5) / 3.5, abs=0.15)
        assert corner["bulge"] < 1


def test_prune_bulges_removes_the_small_bumps_and_records_their_size():
    label = _loop_with_bump(10)            # bulge size 9.5 / 3.5, about 2.7
    raw = build(skeletonize(label))
    for threshold, bump_kept in ((1.5, True), (3.0, False)):
        refiner = Refiner(repeated_steps=(MergeDegreeTwo(), PruneBulges(threshold, None)),
                          final_steps=())
        result = refiner.run(raw.copy(), label)
        tips = [tuple(result.graph.nodes[n]["center"]) for n in result.graph.nodes
                if result.graph.degree(n) == 1]
        assert any(t[0] < 60 for t in tips) == bump_kept
        assert not any(t[0] > 140 for t in tips)          # the corner spur goes
        removed = [d for d in result.decisions if d.step == "PruneBulges" and d.action == "remove_leaf"]
        assert removed and all(d.value < threshold == d.threshold for d in removed)


def test_a_spur_on_a_lone_loop_is_removed():
    # the loop is a single edge from the spur's node back to it: the node has degree 3
    label = _loop_with_bump(0)
    refiner = Refiner(repeated_steps=(MergeDegreeTwo(), PruneBulges(1.0, None)), final_steps=())
    graph = refiner.run(build(skeletonize(label)), label).graph
    assert not [n for n in graph.nodes if graph.degree(n) == 1]
    assert graph.number_of_edges() == 1


def test_cut_bulge_of_a_branch_is_measured_beyond_the_vessel_wall():
    # the branch leaves the vessel's wall at row 90 - 4 = 86; its label ends at row 90 - 30 - 3
    parts = _cut_bulges(_t_junction(30))
    (tip, branch), = [(t, p) for t, p in parts.items() if t[0] < 80]
    assert len(branch["corners"]) == 2
    # the corners are where the branch meets the vessel's wall, on each side of the branch
    assert all(abs(c[0] - 86) <= 2 for c in branch["corners"])
    assert abs(branch["cut_point"][0] - 86) <= 2
    # the length from the cut to the tip plus the tip stretch is the branch's height above the wall
    assert branch["length"] + branch["stretch"] == pytest.approx(90 - 4 - (90 - 30 - 3), abs=2)
    # the radius is the branch's, not inflated by the junction
    assert branch["radius"] == pytest.approx(3, abs=1)
    assert branch["bulge"] == pytest.approx((86 - 57) / 3, rel=0.2)


def test_cut_bulge_grows_with_the_branch_and_ranks_a_bump_below_a_branch():
    short = [p for t, p in _cut_bulges(_t_junction(8)).items() if t[0] < 85][0]["bulge"]
    long = [p for t, p in _cut_bulges(_t_junction(20)).items() if t[0] < 85][0]["bulge"]
    assert short < 2 < long


def test_prune_bulges_keeps_the_branch_and_removes_the_bump():
    for length, kept in ((8, False), (30, True)):
        label = _t_junction(length)
        refiner = Refiner(repeated_steps=(MergeDegreeTwo(), PruneBulges(3.0, None)),
                          final_steps=())
        graph = refiner.run(build(skeletonize(label)), label).graph
        tips = [graph.nodes[n]["center"] for n in graph.nodes if graph.degree(n) == 1]
        assert any(t[0] < 85 for t in tips) == kept


def test_the_bulge_is_2d_only():
    label = np.zeros((5, 20, 20), bool)
    label[2, 5:15, 10] = True
    graph = nx.MultiGraph()
    graph.add_node(0, center=np.array([2, 5, 10]))
    graph.add_node(1, center=np.array([2, 14, 10]))
    graph.add_edge(0, 1, skeleton_path=np.array([(2, y, 10) for y in range(6, 14)]))
    with pytest.raises(ValueError):
        cut_bulge(graph, 1, 0, 0, None)


def test_cut_bulge_without_crossing_is_measured_from_the_cut_line():
    # the branch's centerline is cut short inside the vessel, so it never crosses the line between
    # the corners: the bulge is then the label's reach beyond that line
    label = _t_junction(30)
    graph = Refiner(repeated_steps=(MergeDegreeTwo(),), final_steps=(),
                    record_decisions=False).run(build(skeletonize(label)), label).graph
    (tip, parent, data), = [leaf for leaf in junction_leaves(graph)
                            if graph.nodes[leaf[0]]["center"][0] < 80]
    key = next(k for k, d in graph[tip][parent].items() if d is data)
    path = np.asarray(data["skeleton_path"]).reshape(-1, 2)
    kept = path[path[:, 0] >= 87]        # the parent is at row 88, inside the vessel
    data["skeleton_path"] = kept if parent < tip else kept[::-1]
    graph.nodes[tip]["center"] = np.array([86, 60])
    parts = cut_bulge(graph, tip, parent, key, LeafMaps(graph, label))
    assert not parts["crossed"]
    assert parts["length"] == 0
    # the corners lie on the vessel's wall, near row 85; the branch's label ends at row 57
    assert parts["stretch"] == pytest.approx(85 - 57 + 0.5, abs=2)
    # no centerline point lies beyond the line: the radius is the half width of the bulge's mouth,
    # the branch's radius
    assert parts["radius"] == pytest.approx(3.5, abs=0.6)


def test_nearest_inside_goes_around_the_background():
    from pyvane.refinement.bulges import _nearest_inside
    # a U of one-voxel walls: the tops of its arms are 6 voxels apart in a straight line and
    # about 24 apart inside
    region = np.zeros((12, 7), bool)
    region[:, 0] = region[:, 6] = region[-1, :] = True
    sources = np.array([(0, 0), (11, 3)])
    distance, nearest = _nearest_inside(region, sources)
    assert nearest[0, 6] == 1                     # the bottom source is nearer inside the U
    # from (11, 3): two steps along the bottom, one diagonal, ten up the right arm
    assert distance[0, 6] == pytest.approx(2 + np.sqrt(2) + 10)
    assert distance[0, 0] == 0 and nearest[0, 0] == 0
    assert np.isinf(distance[5, 3]) and nearest[5, 3] == -1      # background
    # a source outside the image is ignored
    distance, nearest = _nearest_inside(region, np.array([(0, 0), (40, 40)]))
    assert nearest[0, 6] == 0


def test_cut_bulge_stretch_counts_only_the_label_beyond_the_tip():
    # the branch's centerline is extended to the end of its label, so the tip lies on the surface:
    # nothing of the label goes on beyond it, and the voxels beside the tip must not count
    label = _t_junction(30)
    graph = Refiner(repeated_steps=(MergeDegreeTwo(),), final_steps=(),
                    record_decisions=False).run(build(skeletonize(label)), label).graph
    (tip, parent, data), = [leaf for leaf in junction_leaves(graph)
                            if graph.nodes[leaf[0]]["center"][0] < 80]
    key = next(k for k, d in graph[tip][parent].items() if d is data)
    path = np.asarray(data["skeleton_path"]).reshape(-1, 2)
    from_parent = path if parent < tip else path[::-1]
    end = int(graph.nodes[tip]["center"][0])
    extended = np.vstack([from_parent, [(row, 60) for row in range(end, 57, -1)]])
    data["skeleton_path"] = extended if parent < tip else extended[::-1]
    graph.nodes[tip]["center"] = np.array([57, 60])          # the label's top row
    parts = cut_bulge(graph, tip, parent, key, LeafMaps(graph, label))
    assert parts["stretch"] == pytest.approx(0.5)


def test_cut_bulge_stretch_ignores_voxels_nearer_the_line_than_the_tip():
    # the voxels given to the tip include some beside it; the top of the bulge must be one beyond
    # it (no farther from the tip than from the cut line), here straight ahead at the label's end
    label = _t_junction(30)
    graph = Refiner(repeated_steps=(MergeDegreeTwo(),), final_steps=(),
                    record_decisions=False).run(build(skeletonize(label)), label).graph
    (tip, parent, data), = [leaf for leaf in junction_leaves(graph)
                            if graph.nodes[leaf[0]]["center"][0] < 80]
    key = next(k for k, d in graph[tip][parent].items() if d is data)
    parts = cut_bulge(graph, tip, parent, key, LeafMaps(graph, label))
    # with the tip at row 61 and the label's end at row 57, the top is straight beyond the tip
    assert parts["stretch"] == pytest.approx(61 - 57 + 0.5, abs=0.6)


def test_typical_radius_of_a_strip_is_its_half_width():
    from pyvane.refinement.bulges import typical_radius
    strip = np.zeros((40, 200), bool)
    strip[10:19, :] = True                  # 9 voxels wide: the surface lies 4.5 voxels from the axis
    assert typical_radius(strip) == pytest.approx(4.5, abs=0.1)
    assert typical_radius(np.zeros((5, 5), bool)) == 0


def test_prune_bulges_keeps_a_wide_bulge_that_is_tall_compared_with_the_vessels():
    # a short, wide branch (radius 7) on a vessel of radius 4: its bulge size is low (about 1.3),
    # but its height (about 9.5) is more than 1.5 typical radii of the label (about 5)
    from pyvane.refinement.bulges import MIN_BULGE_SIZE, MIN_SALIENT_HEIGHT
    label = _t_junction(10, branch_radius=7)
    for salient, kept in ((None, False), (MIN_SALIENT_HEIGHT, True)):
        step = PruneBulges(MIN_BULGE_SIZE, min_salient_height=salient)
        graph = Refiner(repeated_steps=(MergeDegreeTwo(), step), final_steps=()).run(
            build(skeletonize(label)), label).graph
        tips = [graph.nodes[n]["center"] for n in graph.nodes if graph.degree(n) == 1]
        assert any(t[0] < 85 for t in tips) == kept


def _masks(rows):
    """Leaf, other-region and background masks from strings: "L" a voxel of the leaf, "o" a voxel
    of another edge, "." background."""
    grid = np.array([list(r) for r in rows])
    return grid == "L", grid == "o"


def _outline(rows, tip):
    from pyvane.refinement.bulges import _surface_voxels, leaf_outline
    leaf, other = _masks(rows)
    return leaf_outline(leaf, other, _surface_voxels(leaf | other), np.asarray(tip, float))


def test_leaf_outline_structures():
    # a bump on a vessel: its outline leaves the vessel at two corners, one on each side
    structure, corners, main_run = _outline([".......",
                                             "..LLL..",
                                             "..LLL..",
                                             "..LLL..",
                                             "ooLLLoo",
                                             "ooooooo"], (1, 3))
    assert structure == "two corners"
    assert sorted(map(tuple, corners.astype(int))) == [(3, 2), (3, 4)]
    assert main_run.sum() == 5
    # a leaf inside the label: no free surface
    assert _outline(["ooooo", "ooLoo", "ooooo"], (1, 2))[0] == "no free surface"
    # a leaf that meets no other region: its free surface touches no corner
    assert _outline(["....", ".LL.", "...."], (1, 1))[0] == "no corner"


def test_leaf_outline_one_corner_where_the_two_ends_meet():
    # a branch one voxel wide leaving a vessel diagonally: the voxels where it leaves the vessel
    # touch each other, so the two ends of its outline are one corner group
    structure, corners, _ = _outline(["....L",
                                      "...L.",
                                      "oLL..",
                                      "oo..."], (0, 4))
    assert structure == "one corner" and len(corners) == 1


def test_leaf_outline_main_run_is_the_largest_and_corners_face_it():
    # a run of one voxel on the left is set apart by a corner group; the main run is the larger
    # one, and the corners of the groups it touches are their voxels nearest it
    structure, corners, main_run = _outline(["........",
                                             "L.LLLL..",
                                             "LoLLLL..",
                                             "LoLLLLoo",
                                             "oooooooo"], (1, 4))
    assert structure == "two corners"
    assert main_run[1, 3] and not main_run[1, 0]


# a crop of a real 2D label with a stub on the rim of a hole, whose outline has one corner
_ONE_CORNER_CROP = ["################",
                    "################",
                    "################",
                    "################",
                    "##..###.########",
                    "###......#######",
                    "#####....#######",
                    "######..########",
                    "##..##..########",
                    "........########",
                    "........########",
                    ".####..########.",
                    "##############..",
                    "#############...",
                    "############....",
                    "############...."]


def test_a_short_leaf_with_one_corner_is_removed_with_its_voxels_beyond_the_corner():
    label = np.array([[c == "#" for c in row] for row in _ONE_CORNER_CROP])
    parts = [p for tip, p in _cut_bulges(label).items() if p["structure"] == "one corner"]
    assert len(parts) == 1
    (stub,) = parts
    assert 0 < stub["length"] < 3 and len(stub["cut"])
    result = Refiner(repeated_steps=(MergeDegreeTwo(), PruneBulges()), final_steps=()).run(
        build(skeletonize(label)), label)
    removed = [d for d in result.decisions if d.step == "PruneBulges" and d.action == "remove_leaf"]
    assert any(d.value == pytest.approx(stub["length"]) and d.threshold > d.value for d in removed)
    # the stub's voxels beyond its corner are recorded as spurious, and only label voxels are
    assert result.removed_voxels[tuple(np.asarray(stub["cut"]).T)].all()
    assert not (result.removed_voxels & ~label).any()


def test_bulge_region_takes_a_branch_that_winds_back_over_the_mouth_line():
    """The mouth runs along row 5 between the corners; the branch beyond it winds back below the
    row, where the line through the corners would leave it. The leaf's voxels below the mouth,
    which meet the parent's vessel (row 7), stay, and so does the mouth."""
    leaf, other = _masks([".........",
                          ".LLLLLLL.",
                          ".LLLLLLL.",
                          ".LLL..LL.",
                          ".LLL..LL.",
                          ".LLL..LL.",
                          "oLLLo.LL.",
                          "ooooo.LL.",
                          "......LL."])
    main_run = np.zeros(leaf.shape, bool)
    main_run[1, 1:8] = True
    no_path = np.zeros(leaf.shape, bool)
    region = bulge_region(leaf, other, np.array([[5.0, 1.0], [5.0, 3.0]]), main_run, no_path)
    expected = leaf.copy()
    expected[5, 1:4] = expected[6, 1:4] = False
    assert np.array_equal(region, expected)
    # beyond the mouth, a part that touches another branch is not taken
    other[8, 8] = True
    assert not bulge_region(leaf, other, np.array([[5.0, 1.0], [5.0, 3.0]]), main_run, no_path).any()


def test_bulge_region_takes_the_pieces_the_path_goes_into():
    """Beyond the mouth (row 3) the label bulges out twice; the leaf's path (column 8) goes into the
    bulge on the right, and only that one is taken. Without a path beyond the mouth, both are."""
    leaf, other = _masks(["ooooooooooo",
                          "LLLLLLLLLLL",
                          "LLLLLLLLLLL",
                          "LLLLLLLLLLL",
                          ".LLL...LLL.",
                          ".LLL...LLL."])
    main_run = np.zeros(leaf.shape, bool)
    main_run[5, 1:4] = main_run[5, 7:10] = True
    corners = np.array([[3.0, 0.0], [3.0, 10.0]])
    path_voxels = np.zeros(leaf.shape, bool)
    path_voxels[1:6, 8] = True
    expected = np.zeros(leaf.shape, bool)
    expected[4:6, 7:10] = True
    assert np.array_equal(bulge_region(leaf, other, corners, main_run, path_voxels), expected)
    path_voxels[3:6] = False
    expected[4:6, 1:4] = True
    assert np.array_equal(bulge_region(leaf, other, corners, main_run, path_voxels), expected)


def test_bulge_region_does_not_depend_on_where_the_coordinates_start():
    """Voxels exactly half a diagonal from the mouth segment, such as (5, 3) here, are part of the
    wall, wherever the masks' coordinates start."""
    leaf = np.zeros((8, 16), bool)
    leaf[1:7, 1:15] = True
    other = np.zeros(leaf.shape, bool)
    other[7] = True
    main_run = np.zeros(leaf.shape, bool)
    main_run[1, 1:15] = True
    corners = np.array([[6.0, 1.0], [4.0, 15.0]])
    region = bulge_region(leaf, other, corners, main_run, np.zeros(leaf.shape, bool))
    assert not region[5, 3] and not region[5, 13]
    for pad in range(1, 6):
        def padded(mask):
            return np.pad(mask, ((pad, 0), (pad, 0)))
        assert np.array_equal(bulge_region(padded(leaf), padded(other), corners + pad, padded(main_run),
                                           np.zeros(padded(leaf).shape, bool))[pad:, pad:],
                              region)


def test_corner_region_takes_a_branch_that_winds_back_over_the_line():
    """The wall runs along row 2 from the corner (2, 1) and ends where the leaf does, at column 2;
    the branch beyond it winds back above the row, where the line would leave it. The leaf's
    voxels above the wall, which meet the parent's vessel (row 0), stay, and so does the wall."""
    leaf, other = _masks(["oooo......",
                          "oLLo..LL..",
                          "oLLo..LL..",
                          ".LL...LL..",
                          ".LLLLLLL..",
                          ".........."])
    main_run = np.zeros(leaf.shape, bool)
    main_run[4, 1:8] = True
    no_path = np.zeros(leaf.shape, bool)
    corner, toward_tip = np.array([2.0, 1.0]), np.array([1.0, 0.0])
    region = corner_region(leaf, other, corner, toward_tip, main_run, no_path)
    expected = leaf.copy()
    expected[1:3, 1:3] = False
    assert np.array_equal(region, expected)
    # beyond the wall, a part that touches another branch, as the far side of a hole's rim does,
    # is not taken
    other[0, 6] = True
    assert not corner_region(leaf, other, corner, toward_tip, main_run, no_path).any()


def test_a_removed_bump_records_the_label_beyond_its_mouth():
    label = _loop_with_bump(10)
    given = label.copy()
    refiner = Refiner(repeated_steps=(MergeDegreeTwo(), PruneBulges(3.0, None)), final_steps=())
    result = refiner.run(build(skeletonize(label)), label)
    # the bump rises from the vessel's surface at row 56; all of it above is recorded
    assert np.array_equal(result.removed_voxels[:55, 78:93], label[:55, 78:93]) and label[50, 85]
    # nothing of the vessel is, and the label given is not changed
    assert not result.removed_voxels[57:64].any()
    assert np.array_equal(label, given)
    # each voxel is recorded by the removal of the leaf it belonged to: here, the bump's tip
    recorded = [d for d in result.decisions if len(d.removed_voxels)]
    assert all((d.step, d.action) == ("PruneBulges", "remove_leaf") for d in recorded)
    union = np.zeros(label.shape, bool)
    for d in recorded:
        union[tuple(d.removed_voxels.T)] = True
    assert np.array_equal(union, result.removed_voxels)
    (bump,) = [d for d in recorded if d.removed_voxels[:, 0].min() < 55]
    assert bump.location[0, 0] < 56


def test_a_kept_leaf_records_no_voxels():
    label = _t_junction(30)
    result = Refiner(repeated_steps=(MergeDegreeTwo(), PruneBulges()), final_steps=()).run(
        build(skeletonize(label)), label)
    assert not result.removed_voxels.any()
