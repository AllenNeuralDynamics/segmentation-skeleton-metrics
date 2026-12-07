"""Unit tests for MergeCountMetric, SelfMergeCountMetric, and graph helpers."""

import itertools
import unittest
from unittest.mock import patch

import numpy as np

from segmentation_skeleton_metrics import skeleton_metrics as sm
from segmentation_skeleton_metrics.datamodules.graph_classes import (
    FragmentGraph,
    LabeledGraph,
)
from segmentation_skeleton_metrics.skeleton_metrics import (
    MergeCountMetric,
    SelfMergeCountMetric,
)


def _build_graph(graph, xyz_list, edges):
    """Populates a SkeletonGraph with integer voxel coords and edges."""
    graph.set_nodes(len(xyz_list))
    # SkeletonGraph.node_xyz reverses voxel order: xyz = voxel[::-1] * aniso.
    voxels = np.array([[z, y, x] for x, y, z in xyz_list], dtype=np.int32)
    graph.set_voxels(voxels)
    graph.add_edges_from(edges)
    return graph


def _make_gt(xyz_list, edges, label="1", name="gt1"):
    """Creates a LabeledGraph with all nodes assigned to a single label."""
    gt = _build_graph(LabeledGraph(name=name), xyz_list, edges)
    gt.node_label = np.array([label] * len(xyz_list), dtype=object)
    return gt


def _make_frag(xyz_list, edges, label="1", name="frag1"):
    """Creates a FragmentGraph with the given coordinates and edges."""
    frag = FragmentGraph(name=name, label=label, segment_id=name)
    return _build_graph(frag, xyz_list, edges)


def _line_coords(x0, x1, y=0, z=0, step=1):
    """Generates collinear integer coordinates along the x-axis."""
    return [(x, y, z) for x in range(x0, x1 + 1, step)]


class TestLongestPathLength(unittest.TestCase):
    """Tests for SkeletonGraph.longest_path_length."""

    def test_empty_and_singleton(self):
        """Returns 0.0 for empty or single-node sets."""
        g = _make_frag([(0, 0, 0)], [])
        self.assertEqual(g.longest_path_length(set()), 0.0)
        self.assertEqual(g.longest_path_length({0}), 0.0)

    def test_branched_star_vs_cable_length(self):
        """Longest simple path of a 3x20um star is 40um, not 60um cable."""
        coords = [(0, 0, 0)]
        edges = []
        for arm in range(3):
            prev = 0
            for step in range(1, 21):
                idx = len(coords)
                if arm == 0:
                    coords.append((step, 0, 0))
                elif arm == 1:
                    coords.append((-step, 0, 0))
                else:
                    coords.append((0, step, 0))
                edges.append((prev, idx))
                prev = idx
        g = _make_frag(coords, edges)
        nodes = set(g.nodes)
        self.assertAlmostEqual(g.cable_length(nodes), 60.0)
        self.assertAlmostEqual(g.longest_path_length(nodes), 40.0)


class TestMergeCountMetric(unittest.TestCase):
    """Tests for MergeCountMetric junction detection and NMS."""

    def test_branched_overlap_uses_longest_path(self):
        """Rejects a 3x20um branched overlap (cable=60, longest_path=40)."""
        gt_coords = (
            [(x, 0, 0) for x in range(-25, 26)]
            + [(0, y, 0) for y in range(1, 26)]
        )
        gt_edges = [(i, i + 1) for i in range(50)] + [(25, 51)] + [
            (51 + i, 52 + i) for i in range(24)
        ]
        gt = _make_gt(gt_coords, gt_edges)

        coords = [(0, 0, 0)]
        edges = []
        for dx, dy, dz, length in [
            (1, 0, 0, 20),
            (-1, 0, 0, 20),
            (0, 1, 0, 20),
            (0, 0, 1, 70),
        ]:
            prev = 0
            for s in range(1, length + 1):
                idx = len(coords)
                coords.append((dx * s, dy * s, dz * s))
                edges.append((prev, idx))
                prev = idx
        frag = _make_frag(coords, edges)

        metric = MergeCountMetric(verbose=False)
        res = metric({"gt1": gt}, {"frag1": frag})
        self.assertEqual(int(res.loc["gt1", "# Merges"]), 0)

    def test_bridge_short_gaps(self):
        """Bridges a 1-node off-GT drift (<5um) when max_gap_length=5."""
        gt = _make_gt(_line_coords(0, 80), [(i, i + 1) for i in range(80)])

        # Drift from y=4 to y=6 at x=31 (gap cable = 2*sqrt(5) ~ 4.47um < 5um)
        frag_coords = (
            [(x, 4, 0) for x in range(0, 31)]
            + [(31, 6, 0)]
            + [(x, 4, 0) for x in range(32, 65)]
        )
        edges = [(i, i + 1) for i in range(len(frag_coords) - 1)]
        prev = 50
        for y in range(5, 75):
            idx = len(frag_coords)
            frag_coords.append((50, y, 0))
            edges.append((prev, idx))
            prev = idx
        frag = _make_frag(frag_coords, edges)

        m_bridge = MergeCountMetric(verbose=False, max_gap_length=5)
        self.assertEqual(
            int(m_bridge({"gt1": gt}, {"frag1": frag}).loc["gt1", "# Merges"]),
            1,
        )

        m_nobridge = MergeCountMetric(verbose=False, max_gap_length=0)
        self.assertEqual(
            int(
                m_nobridge({"gt1": gt}, {"frag1": frag}).loc["gt1", "# Merges"]
            ),
            0,
        )

    def test_side_branch_and_near_excursion(self):
        """Detects a far branch (>50um) and ignores a near one (<=50um)."""
        gt = _make_gt(_line_coords(0, 100), [(i, i + 1) for i in range(100)])
        coords = _line_coords(0, 100)
        edges = [(i, i + 1) for i in range(100)]

        # j1 at x=25: far side branch reaching y=65 (>50)
        prev = 25
        for y in range(1, 66):
            idx = len(coords)
            coords.append((25, y, 0))
            edges.append((prev, idx))
            prev = idx

        # j2 at x=75: near excursion reaching y=-35 (<=50)
        prev = 75
        for y in range(-1, -36, -1):
            idx = len(coords)
            coords.append((75, y, 0))
            edges.append((prev, idx))
            prev = idx

        frag = _make_frag(coords, edges)
        metric = MergeCountMetric(verbose=False)
        res = metric({"gt1": gt}, {"frag1": frag})
        self.assertEqual(int(res.loc["gt1", "# Merges"]), 1)
        self.assertAlmostEqual(metric.merge_sites["World"].iloc[0][0], 25.0)

    def test_far_bridge_labels_both_junctions_within_nms(self):
        """Far bridge labels both junctions and keeps both within r_nms."""
        gt = _make_gt(_line_coords(0, 150), [(i, i + 1) for i in range(150)])

        # Two sustained on-GT runs: x=0..60 and x=75..150 (15um apart < r_nms)
        coords = _line_coords(0, 60)
        edges = [(i, i + 1) for i in range(60)]
        run2_start = len(coords)
        coords.extend(_line_coords(75, 150))
        edges.extend([(run2_start + i, run2_start + i + 1) for i in range(75)])

        # Asymmetric far bridge: climbs straight to y=60 at x=60 (closer to
        # j3), then descends via a longer horizontal detour at y=40 to x=75 so
        # j4's Voronoi region stays <=40um while the bridge peak exceeds 50um.
        bridge_pts = (
            [(60, y, 0) for y in range(1, 61)]
            + [(60 + s, 60 - s, 0) for s in range(1, 21)]
            + [(80, 40, 0)]
            + [(x, 40, 0) for x in range(79, 74, -1)]
            + [(75, y, 0) for y in range(39, 0, -1)]
        )
        prev = 60
        for pt in bridge_pts:
            idx = len(coords)
            coords.append(pt)
            edges.append((prev, idx))
            prev = idx
        edges.append((prev, run2_start))

        frag = _make_frag(coords, edges)
        metric = MergeCountMetric(verbose=False, repeat_site_dist=20)
        res = metric({"gt1": gt}, {"frag1": frag})
        self.assertEqual(int(res.loc["gt1", "# Merges"]), 2)
        xs = sorted(w[0] for w in metric.merge_sites["World"])
        self.assertEqual(xs, [60.0, 75.0])

    def test_near_bridge_is_not_flagged(self):
        """Bridge staying within d_far=50um produces zero merge sites."""
        gt = _make_gt(_line_coords(0, 150), [(i, i + 1) for i in range(150)])
        coords = _line_coords(0, 60)
        edges = [(i, i + 1) for i in range(60)]
        run2_start = len(coords)
        coords.extend(_line_coords(75, 150))
        edges.extend([(run2_start + i, run2_start + i + 1) for i in range(75)])

        bridge_pts = (
            [(60, y, 0) for y in range(1, 31)]
            + [(x, 30, 0) for x in range(61, 76)]
            + [(75, y, 0) for y in range(29, 0, -1)]
        )
        prev = 60
        for pt in bridge_pts:
            idx = len(coords)
            coords.append(pt)
            edges.append((prev, idx))
            prev = idx
        edges.append((prev, run2_start))

        frag = _make_frag(coords, edges)
        metric = MergeCountMetric(verbose=False)
        res = metric({"gt1": gt}, {"frag1": frag})
        self.assertEqual(int(res.loc["gt1", "# Merges"]), 0)

    def test_crossover_suppresses_across_components(self):
        """4-way crossover splits into 2 off-GT comps; NMS keeps 1 site."""
        gt = _make_gt(_line_coords(0, 100), [(i, i + 1) for i in range(100)])
        coords = _line_coords(0, 100)
        edges = [(i, i + 1) for i in range(100)]

        # Arm 1 (shorter, 60um) going up from x=50
        prev = 50
        for y in range(1, 61):
            idx = len(coords)
            coords.append((50, y, 0))
            edges.append((prev, idx))
            prev = idx

        # Arm 2 (longer, 90um) going down from x=50 (different off-GT comp)
        prev = 50
        for y in range(-1, -91, -1):
            idx = len(coords)
            coords.append((50, y, 0))
            edges.append((prev, idx))
            prev = idx

        frag = _make_frag(coords, edges)
        metric = MergeCountMetric(verbose=False, repeat_site_dist=20)
        res = metric({"gt1": gt}, {"frag1": frag})
        self.assertEqual(int(res.loc["gt1", "# Merges"]), 1)
        # Longer arm (~85um off-GT) wins over shorter arm (~55um off-GT)
        added = metric.merge_sites["Added Cable Length (μm)"].iloc[0]
        self.assertGreater(added, 80.0)

    def test_nms_order_invariant_and_tie_break_by_node_id(self):
        """NMS ranks by descending cable and breaks ties by node ID."""
        base_sites = [
            {
                "Fragment_Name": "f1",
                "Segment_ID": "f1",
                "GroundTruth_ID": "gt1",
                "Label": "1",
                "Voxel": (0, 0, 0),
                "World": (0.0, 0.0, 0.0),
                "Added Cable Length (μm)": 60.0,
            },
            {
                "Fragment_Name": "f1",
                "Segment_ID": "f1",
                "GroundTruth_ID": "gt1",
                "Label": "1",
                "Voxel": (0, 0, 15),
                "World": (15.0, 0.0, 0.0),
                "Added Cable Length (μm)": 100.0,
            },
            {
                "Fragment_Name": "f1",
                "Segment_ID": "f1",
                "GroundTruth_ID": "gt1",
                "Label": "1",
                "Voxel": (0, 0, 30),
                "World": (30.0, 0.0, 0.0),
                "Added Cable Length (μm)": 80.0,
            },
        ]
        for perm in itertools.permutations(base_sites):
            metric = MergeCountMetric(verbose=False, repeat_site_dist=20)
            metric.merge_sites = [dict(s) for s in perm]
            metric.remove_repeat_merge_sites()
            self.assertEqual(len(metric.merge_sites), 1)
            self.assertEqual(
                metric.merge_sites["World"].iloc[0], (15.0, 0.0, 0.0)
            )
            self.assertEqual(metric.merge_sites.index[0], "merge-1.swc")

        # Tie-break by node ID across different components
        tied = [
            (
                {
                    "Fragment_Name": "f1",
                    "Segment_ID": "f1",
                    "GroundTruth_ID": "gt1",
                    "Label": "1",
                    "Voxel": (0, 0, 10),
                    "World": (10.0, 0.0, 0.0),
                    "Added Cable Length (μm)": 75.0,
                },
                (("gt1", 1), 42),
            ),
            (
                {
                    "Fragment_Name": "f1",
                    "Segment_ID": "f1",
                    "GroundTruth_ID": "gt1",
                    "Label": "1",
                    "Voxel": (0, 0, 12),
                    "World": (12.0, 0.0, 0.0),
                    "Added Cable Length (μm)": 75.0,
                },
                (("gt1", 2), 7),
            ),
        ]
        for perm in (tied, list(reversed(tied))):
            metric = MergeCountMetric(verbose=False, repeat_site_dist=20)
            metric.merge_sites = [dict(s) for s, _ in perm]
            metric._site_meta = [m for _, m in perm]
            metric.remove_repeat_merge_sites()
            self.assertEqual(len(metric.merge_sites), 1)
            self.assertEqual(
                metric.merge_sites["World"].iloc[0], (12.0, 0.0, 0.0)
            )

    def test_backwards_compat_class_override_and_reset(self):
        """Class-level overrides work, and repeated calls reset state."""
        gt = _make_gt(_line_coords(0, 80), [(i, i + 1) for i in range(80)])
        coords = _line_coords(0, 80)
        edges = [(i, i + 1) for i in range(80)]
        prev = 40
        for y in range(1, 71):
            idx = len(coords)
            coords.append((40, y, 0))
            edges.append((prev, idx))
            prev = idx
        merging_frag = _make_frag(coords, edges, name="f_merge")
        clean_frag = _make_frag(
            _line_coords(0, 80),
            [(i, i + 1) for i in range(80)],
            name="f_clean",
        )

        metric = MergeCountMetric(verbose=False)
        orig_far = MergeCountMetric.far_dist_threshold
        try:
            MergeCountMetric.far_dist_threshold = 200
            res = metric({"gt1": gt}, {"f_merge": merging_frag})
            self.assertEqual(int(res.iloc[0, 0]), 0)
        finally:
            MergeCountMetric.far_dist_threshold = orig_far

        metric({"gt1": gt}, {"f_merge": merging_frag})
        self.assertEqual(metric.fragments_with_merge, {"f_merge"})
        metric({"gt1": gt}, {"f_clean": clean_frag})
        self.assertEqual(metric.fragments_with_merge, set())

    def test_kdtree_built_once_per_gt_label(self):
        """Caches labeled KD-tree across fragments with the same label."""
        gt = _make_gt(_line_coords(0, 80), [(i, i + 1) for i in range(80)])
        frags = {
            f"f{k}": _make_frag(
                _line_coords(0, 80),
                [(i, i + 1) for i in range(80)],
                name=f"f{k}",
            )
            for k in range(5)
        }
        orig_kdtree = sm.KDTree
        with patch.object(sm, "KDTree", wraps=orig_kdtree) as mock_kd:
            metric = MergeCountMetric(verbose=False)
            metric({"gt1": gt}, frags)
            self.assertEqual(mock_kd.call_count, 1)

    def test_direct_search_for_merges_two_arg_compat(self):
        """Direct 2-arg search_for_merges works without a precomputed tree."""
        gt = _make_gt(_line_coords(0, 80), [(i, i + 1) for i in range(80)])
        gt.set_kdtree()
        coords = _line_coords(0, 80)
        edges = [(i, i + 1) for i in range(80)]
        prev = 40
        for y in range(1, 71):
            idx = len(coords)
            coords.append((40, y, 0))
            edges.append((prev, idx))
            prev = idx
        frag = _make_frag(coords, edges)

        metric = MergeCountMetric(verbose=False)
        metric.search_for_merges(gt, frag)
        self.assertEqual(len(metric.merge_sites), 1)


class TestSelfMergeCountMetric(unittest.TestCase):
    """Tests for SelfMergeCountMetric."""

    def _make_u_shaped_gt(self):
        """Builds a U-shaped GT neuron with two arms 4um apart (>200um)."""
        coords = (
            [(x, 0, 0) for x in range(0, 101)]
            + [(100, y, 0) for y in range(1, 5)]
            + [(x, 4, 0) for x in range(99, -1, -1)]
        )
        edges = [(i, i + 1) for i in range(len(coords) - 1)]
        return _make_gt(coords, edges)

    def test_detects_self_merge_and_schema(self):
        """Detects a fragment bridging two distant arms of a U-shaped GT."""
        gt = self._make_u_shaped_gt()
        coords = (
            [(x, 0, 0) for x in range(40, -1, -1)]
            + [(0, 2, 0)]
            + [(x, 4, 0) for x in range(0, 41)]
        )
        edges = [(i, i + 1) for i in range(len(coords) - 1)]
        frag = _make_frag(coords, edges)

        metric = SelfMergeCountMetric(verbose=False)
        res = metric({"gt1": gt}, {"frag1": frag})
        self.assertEqual(int(res.loc["gt1", "# Self Merges"]), 1)
        self.assertEqual(metric.merge_sites.index[0], "self-merge-1.swc")
        self.assertIn("GT Path Length (μm)", metric.merge_sites.columns)

    def test_prunes_short_grazing_run(self):
        """Ignores a self-merge jump whose second arm is shorter than 30um."""
        gt = self._make_u_shaped_gt()
        coords = (
            [(x, 0, 0) for x in range(40, -1, -1)]
            + [(0, 2, 0)]
            + [(x, 4, 0) for x in range(0, 15)]
        )
        edges = [(i, i + 1) for i in range(len(coords) - 1)]
        frag = _make_frag(coords, edges)

        metric = SelfMergeCountMetric(verbose=False)
        res = metric({"gt1": gt}, {"frag1": frag})
        self.assertEqual(int(res.loc["gt1", "# Self Merges"]), 0)


if __name__ == "__main__":
    unittest.main()
