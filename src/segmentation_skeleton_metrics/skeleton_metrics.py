"""
Created on Mon Oct 20 12:00:00 2025

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Code for computing skeleton-based metrics by comparing a predicted neuron
segmentation to a set of ground truth graphs.

"""

from abc import ABC, abstractmethod
from collections import defaultdict
from scipy.spatial import KDTree
from tqdm import tqdm

import heapq
import networkx as nx
import numpy as np
import os
import pandas as pd

from segmentation_skeleton_metrics import plot
from segmentation_skeleton_metrics.utils import graph_util as gutil


class SkeletonMetric(ABC):
    """
    Abstract base class for skeleton-based evaluation metrics.
    """

    def __init__(self, verbose=True):
        """
        Instantiates a SkeletonMetric object.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        """
        # Instance attributes
        self.verbose = verbose

    @abstractmethod
    def __call__(self, gt_graphs):
        """
        Abstract method to be implemented by the subclasses.
        """
        pass

    def get_iterator(self, iterator):
        """
        Gets the iterator wrapped in a progress bar if "verbose" is True,
        otherwise returns the iterator unchanged.

        Parameters
        ----------
        iterator : iterable
            Object to be iterated over.

        Returns
        -------
        iterable
            Object to be iterated over.
        """
        return tqdm(iterator, desc=self.name) if self.verbose else iterator

    def reformat(self, results):
        """
        Converts a dictionary of results into a pandas DataFrame.

        Parameters
        ----------
        results : Dict[str, float]
            Dictionary where keys will become the DataFrame index and values
            are used as the single column data.

        Returns
        -------
        results : pandas.DataFrame
            DataFrame where the indices are the dictionary keys and values are
            stored under a column called "self.name".
        """
        results = pd.DataFrame.from_dict(
            results, orient="index", columns=[self.name]
        )
        return results


# --- Subclasses ---
class SplitEdgePercentMetric(SkeletonMetric):
    """
    A skeleton metric subclass that computes the percentage of split edges.
    """

    name = "% Split Edges"

    def __call__(self, gt_graphs):
        """
        Computes the percentage of split edges in the given graphs.

        Parameters
        ----------
        gt_graphs : Dict[str, LabeledGraph]
            Graphs to be evaluated.

        Returns
        -------
        results : pandas.DataFrame
            DataFrame where the indices are the dictionary keys and values are
            stored under a column called "self.name".
        """
        results = dict()
        for name, graph in self.get_iterator(gt_graphs.items()):
            num_split_edges = self.count_split_edges(graph)
            results[name] = 100 * num_split_edges / graph.number_of_edges()
        return self.reformat(results)

    @staticmethod
    def count_split_edges(graph):
        """
        Counts the number of split edges in the given graph.

        Parameters
        ----------
        graph : LabeledGraph
            Graph to be evaluated.

        Returns
        -------
        num_split_edges : int
            Number fo split edges in the given graph.
        """
        num_split_edges = 0
        for i, j in nx.dfs_edges(graph):
            is_different = graph.node_label[i] != graph.node_label[j]
            is_nonzero = graph.node_label[i] and graph.node_label[j]
            if is_different and is_nonzero:
                num_split_edges += 1
        return num_split_edges


class OmitEdgePercentMetric(SkeletonMetric):
    """
    A skeleton metric subclass that computes the percentage of omit edges.
    """

    name = "% Omit Edges"

    def __call__(self, gt_graphs):
        """
        Computes the percentage of omit edges in the given graphs.

        Parameters
        ----------
        gt_graphs : Dict[str, LabeledGraph]
            Graphs to be evaluated.

        Returns
        -------
        results : pandas.DataFrame
            DataFrame where the indices are the dictionary keys and values are
            stored under a column called "self.name".
        """
        results = dict()
        for name, graph in self.get_iterator(gt_graphs.items()):
            num_omit_edges = self.count_omit_edges(graph)
            omit_edge_percent = 100 * num_omit_edges / graph.number_of_edges()
            results[name] = omit_edge_percent
        return self.reformat(results)

    @staticmethod
    def count_omit_edges(graph):
        """
        Counts the number of omit edges in the given graph.

        Parameters
        ----------
        graph : LabeledGraph
            Graph to be evaluated.

        Returns
        -------
        num_omit_edges : int
            Number fo omit edges in the given graph.
        """
        num_omit_edges = 0
        for i, j in nx.dfs_edges(graph):
            if graph.node_label[i] == "0" or graph.node_label[j] == "0":
                num_omit_edges += 1
        return num_omit_edges


class MergedEdgePercentMetric(SkeletonMetric):
    """
    A skeleton metric subclass that computes the percentage of edges that
    are associated with a merge mistake.
    """

    name = "% Merged Edges"

    def __call__(self, gt_graphs):
        """
        Computes the percentage of merged edges in the given graphs.

        Parameters
        ----------
        gt_graphs : Dict[str, LabeledGraph]
            Graph to be evaluated.

        Returns
        -------
        results : pandas.DataFrame
            DataFrame where the indices are the dictionary keys and values are
            stored under a column called "self.name".
        """
        # Find graphs with common labels
        self.detect_label_intersections(gt_graphs)

        # Compile results
        results = dict()
        for name, graph in gt_graphs.items():
            # Count number of edges associated with a merge
            num_merged_edges = 0
            for label in graph.labels_with_merge:
                num_merged_edges += len(graph.nodes_with_label(label)) - 1

            # Compute result
            percent = 100 * num_merged_edges / graph.number_of_edges()
            results[name] = percent
        return self.reformat(results)

    def detect_label_intersections(self, gt_graphs):
        """
        Detects pairs of distinct graphs that contain nodes that share the
        same label.

        Parameters
        ----------
        gt_graphs : Dict[str, LabeledGraph]
            Graphs to be searched for intersecting labels.
        """
        # Build inverted index: label -> graphs containing it
        label_to_graphs = defaultdict(list)
        for name, graph in self.get_iterator(gt_graphs.items()):
            for label in graph.node_labels():
                label_to_graphs[label].append(graph)

        # Flag label as merge in every graph that has sufficient coverage
        for label, graphs in label_to_graphs.items():
            if len(graphs) < 2:
                continue
            large = [g for g in graphs if len(g.nodes_with_label(label)) > 50]
            if len(large) >= 2:
                for g in large:
                    g.labels_with_merge.add(label)


class SplitCountMetric(SkeletonMetric):
    """
    A skeleton metric subclass that counts the number of splits.
    """

    name = "# Splits"

    def __call__(self, gt_graphs):
        """
        Counts the number of split mistakes in each of the given graphs.

        Parameters
        ----------
        gt_graphs : Dict[str, LabeledGraph]
            Graphs to be evaluated.

        Returns
        -------
        results : pandas.DataFrame
            DataFrame where the indices are the dictionary keys and values are
            stored under a column called "self.name".
        """
        results = dict()
        for name, graph in self.get_iterator(gt_graphs.items()):
            num_splits = max(len(graph.node_labels()) - 1, 0)
            results[name] = int(num_splits)
        return self.reformat(results)


class OmitLengthsMetric(SkeletonMetric):
    """
    A skeleton metric subclass that measures the cable lengths of omit regions
    (label=0), distinguishing two types:

    - Splits: the omit component has no leaf node in the original skeleton,
      meaning it bridges two labeled fragments.
    - Truncations: the omit component contains at least one leaf node of the
      original skeleton, reflecting cable omitted at neuron endpoints.
    """

    name = "Omit Lengths"

    def __init__(self, verbose=True):
        """
        Instantiates an OmitLengthsMetric object.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        """
        # Call parent class
        super().__init__(verbose=verbose)

        # Instance attributes
        self.split_lengths = []
        self.truncation_lengths = []
        self.records = []

    def _append_record(self, neuron, kind, length, num_nodes, xyz):
        """Appends one omit-region record and updates summary length lists."""
        if kind == "truncation":
            self.truncation_lengths.append(length)
        else:
            self.split_lengths.append(length)
        x, y, z = xyz
        self.records.append(
            {
                "neuron": neuron,
                "type": kind,
                "length": length,
                "num_nodes": num_nodes,
                "x": x,
                "y": y,
                "z": z,
            }
        )

    def _classify_graph(self, name, graph):
        """Classifies omit components and zero-length splits for one graph."""
        zero_nodes = set(np.where(graph.node_label == "0")[0])
        leaf_nodes = set(graph.leafs())

        # Classify label=0 connected components as splits or truncations
        split_count, truncation_count = 0, 0
        for comp in graph.connected_components(zero_nodes):
            length = graph.cable_length(comp)
            xyz = graph.node_xyz_arr(list(comp)).mean(axis=0)
            if comp & leaf_nodes:
                self._append_record(name, "truncation", length, len(comp), xyz)
                truncation_count += 1
            else:
                self._append_record(name, "split", length, len(comp), xyz)
                split_count += 1

        # Count zero-length splits where adjacent nodes have different labels
        for i, j in graph.edges():
            li, lj = graph.node_label[i], graph.node_label[j]
            if li != "0" and lj != "0" and li != lj:
                mid = (graph.node_xyz(i) + graph.node_xyz(j)) / 2
                self._append_record(name, "split", 0, 0, mid)
                split_count += 1

        # Record a 0-length entry for split-free neurons
        if split_count == 0:
            self._append_record(name, "split", 0, 0, (np.nan, np.nan, np.nan))
        return split_count, truncation_count

    def __call__(self, gt_graphs):
        """
        Classifies every label=0 connected component in each graph as a split
        or a truncation, and records the cable length of each component.

        Parameters
        ----------
        gt_graphs : Dict[str, LabeledGraph]
            Graphs to be evaluated.

        Returns
        -------
        results : pandas.DataFrame
            Per-graph counts of splits and truncations in separate columns.
        """
        # Reset per-run accumulators
        self.split_lengths = []
        self.truncation_lengths = []
        self.records = []
        self.n_neurons = 0
        self.n_truncated = 0

        # Classify omit regions for each ground truth graph
        results = dict()
        for name, graph in self.get_iterator(gt_graphs.items()):
            self.n_neurons += 1
            split_count, truncation_count = self._classify_graph(name, graph)
            if truncation_count > 0:
                self.n_truncated += 1
            results[name] = {
                "# Splits": split_count,
                "# Truncations": truncation_count,
            }
        return pd.DataFrame.from_dict(results, orient="index")

    def save_lengths(
        self, output_dir, filename="omit_length_distributions.csv"
    ):
        """
        Saves the cable length of every omit region, with a column giving
        whether it is a split or a truncation.

        Parameters
        ----------
        output_dir : str
            Directory where the CSV will be saved.
        filename : str, optional
            Name of the saved CSV. Default is
            "omit_length_distributions.csv".

        Returns
        -------
        str
            Path to the saved CSV.
        """
        path = os.path.join(output_dir, filename)
        rows = [("Split", length) for length in self.split_lengths]
        rows += [("Truncation", length) for length in self.truncation_lengths]
        df = pd.DataFrame(rows, columns=["Type", "Cable Length (μm)"])
        df.to_csv(path, index=False)
        return path

    def plot_distributions(
        self, output_dir, filename="omit_length_distributions.png"
    ):
        """
        Plots and saves the cable length distributions for splits and
        truncations.

        Parameters
        ----------
        output_dir : str
            Directory where the figure will be saved.
        filename : str, optional
            Name of the saved figure. Default is
            "omit_length_distributions.png".

        Returns
        -------
        str
            Path to the saved figure.
        """
        return plot.plot_omit_length_distributions(
            self.split_lengths,
            self.truncation_lengths,
            output_dir,
            filename=filename,
        )


class MergeCountMetric(SkeletonMetric):
    """
    A skeleton metric subclass that counts inter-neuron merge errors.
    """

    name = "# Merges"
    far_dist_threshold = 50       # μm beyond which a node is far from GT
    near_dist_threshold = 5       # μm within which a node overlaps GT
    min_intersection_length = 50  # μm longest path for sustained GT overlap
    max_gap_length = 5            # μm off-GT gap bridged between on-GT runs
    repeat_site_dist = 20         # μm NMS radius across off-GT components
    site_prefix = "merge"
    cable_col = "Added Cable Length (μm)"

    def __init__(
        self,
        verbose=True,
        far_dist_threshold=None,
        near_dist_threshold=None,
        min_intersection_length=None,
        max_gap_length=None,
        repeat_site_dist=None,
    ):
        """
        Instantiates a MergeCountMetric object. Any threshold left as None
        falls back to the corresponding class attribute.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        far_dist_threshold, near_dist_threshold, min_intersection_length,
        max_gap_length, repeat_site_dist : float, optional
            Per-instance overrides for the class-level distance thresholds.
        """
        super().__init__(verbose=verbose)
        for attr, val in (
            ("far_dist_threshold", far_dist_threshold),
            ("near_dist_threshold", near_dist_threshold),
            ("min_intersection_length", min_intersection_length),
            ("max_gap_length", max_gap_length),
            ("repeat_site_dist", repeat_site_dist),
        ):
            if val is not None:
                setattr(self, attr, val)

        self.fragments_with_merge = set()
        self.merge_sites = list()

    # --- Core Routines ---
    def __call__(self, gt_graphs, fragment_graphs):
        """
        Counts merge errors in each of the given ground truth graphs.

        Parameters
        ----------
        gt_graphs : Dict[str, LabeledGraph]
            Graphs to be evaluated.
        fragment_graphs : Dict[str, FragmentGraph]
            Graphs corresponding to the predicted segmentation.

        Returns
        -------
        results : pandas.DataFrame
            DataFrame indexed by GT graph name with counts under "self.name".
        """
        label_to_fragments = defaultdict(list)
        for fragment_graph in fragment_graphs.values():
            label_to_fragments[fragment_graph.label].append(fragment_graph)

        self.merge_sites = list()
        self.fragments_with_merge = set()
        for gt_graph in self.get_iterator(gt_graphs.values()):
            self._search_gt_graph(gt_graph, label_to_fragments)

        self.remove_repeat_merge_sites()

        results = dict()
        for name in gt_graphs:
            if len(self.merge_sites) > 0:
                num_merges = (self.merge_sites["GroundTruth_ID"] == name).sum()
            else:
                num_merges = 0
            results[name] = num_merges
        return self.reformat(results)

    def _search_gt_graph(self, gt_graph, label_to_fragments):
        """Searches all intersecting fragments for one GT graph."""
        gt_graph.set_kdtree()
        for label in gt_graph.node_labels():
            fragments = label_to_fragments.get(label, [])
            if not fragments:
                continue
            labeled_nodes = gt_graph.nodes_with_label(label)
            if len(labeled_nodes) == 0:
                continue
            labeled_kdtree = KDTree(gt_graph.node_xyz_arr(labeled_nodes))
            for fragment_graph in fragments:
                self.search_for_merges(
                    gt_graph,
                    fragment_graph,
                    labeled_nodes=labeled_nodes,
                    labeled_kdtree=labeled_kdtree,
                )

    def _project_to_gt(
        self,
        gt_graph,
        fragment_graph,
        labeled_nodes=None,
        labeled_kdtree=None,
    ):
        """Projects fragment nodes onto the nearest GT nodes with its label."""
        if labeled_nodes is None:
            labeled_nodes = gt_graph.nodes_with_label(fragment_graph.label)
        if len(labeled_nodes) == 0:
            return None, None, None
        if labeled_kdtree is None:
            labeled_kdtree = KDTree(gt_graph.node_xyz_arr(labeled_nodes))
        dists, idxs = labeled_kdtree.query(fragment_graph.node_xyz_arr())
        return labeled_nodes, dists, idxs

    def search_for_merges(
        self,
        gt_graph,
        fragment_graph,
        labeled_nodes=None,
        labeled_kdtree=None,
    ):
        """
        Searches for merge errors in a fragment graph by comparing it to a
        ground truth graph.

        Parameters
        ----------
        gt_graph : LabeledGraph
            Graph to be evaluated.
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        labeled_nodes : numpy.ndarray, optional
            Precomputed GT node IDs carrying "fragment_graph.label".
        labeled_kdtree : scipy.spatial.KDTree, optional
            Precomputed KD-tree built over "labeled_nodes".
        """
        labeled_nodes, dists, _ = self._project_to_gt(
            gt_graph, fragment_graph, labeled_nodes, labeled_kdtree
        )
        if labeled_nodes is None:
            return

        near_nodes, far_nodes = self._partition_nodes(fragment_graph, dists)
        for site, region, comp_id in self.find_merge_junctions(
            fragment_graph, near_nodes, far_nodes, dists
        ):
            self.record_merge_site(
                gt_graph,
                fragment_graph,
                site,
                region,
                component_id=comp_id,
            )

    # --- 1. Overlap Partition ---
    def _partition_nodes(self, fragment_graph, dists):
        """Partitions nodes into sustained overlap (N) and off-GT (N-bar)."""
        near_nodes = {
            i
            for i in fragment_graph.nodes
            if dists[i] <= self.near_dist_threshold
        }
        far_nodes = set(fragment_graph.nodes) - near_nodes
        self._bridge_short_gaps(fragment_graph, near_nodes, far_nodes)

        for comp in list(fragment_graph.connected_components(near_nodes)):
            if (
                fragment_graph.longest_path_length(comp)
                < self.min_intersection_length
            ):
                far_nodes |= comp
                near_nodes -= comp
        return near_nodes, far_nodes

    def _bridge_short_gaps(self, fragment_graph, near_nodes, far_nodes):
        """Absorbs short off-GT gaps bounded on >=2 sides by near_nodes."""
        if self.max_gap_length <= 0:
            return
        for gap in list(fragment_graph.connected_components(far_nodes)):
            boundary = [
                (i, j)
                for i in gap
                for j in fragment_graph.neighbors(i)
                if j in near_nodes
            ]
            if len({j for _, j in boundary}) < 2:
                continue
            gap_cable = fragment_graph.cable_length(gap) + sum(
                fragment_graph.physical_dist(i, j) for i, j in boundary
            )
            if gap_cable < self.max_gap_length:
                near_nodes |= gap
                far_nodes -= gap

    # --- 2. Merge Junctions ---
    def find_merge_junctions(
        self, fragment_graph, near_nodes, far_nodes, dists
    ):
        """
        Finds merge junctions where a fragment leaves sustained GT overlap
        and either reaches beyond "far_dist_threshold" or forms a far bridge.

        Parameters
        ----------
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        near_nodes : Set[int]
            Sustained overlapping fragment node IDs.
        far_nodes : Set[int]
            Non-overlapping fragment node IDs.
        dists : numpy.ndarray
            Distance from each fragment node to the labeled ground truth.

        Yields
        ------
        Tuple[int, Set[int], int]
            "(site_node, region, component_id)" for each merge junction.
        """
        junctions = [
            (a, b)
            for a in far_nodes
            for b in fragment_graph.neighbors(a)
            if b in near_nodes
        ]
        if not junctions:
            return

        owner, max_dist = self._nearest_junction(
            fragment_graph, junctions, far_nodes, dists
        )
        merge_juncs = self._label_merge_junctions(
            fragment_graph, owner, max_dist, dists
        )
        if not merge_juncs:
            return

        regions = defaultdict(set)
        for node, junc in owner.items():
            regions[junc].add(node)

        node_to_comp = {
            node: min(comp)
            for comp in fragment_graph.connected_components(far_nodes)
            for node in comp
        }
        for a, b in sorted(merge_juncs):
            yield b, regions[(a, b)], node_to_comp[a]

    @staticmethod
    def _nearest_junction(fragment_graph, junctions, far_nodes, dists):
        """Multi-source Dijkstra on F[far_nodes] from all junction edges."""
        heap = [
            (fragment_graph.physical_dist(a, b), (a, b), a, float(dists[a]))
            for a, b in junctions
        ]
        heapq.heapify(heap)

        owner, max_dist = dict(), dict()
        while heap:
            path_dist, junc, u, mu = heapq.heappop(heap)
            if u in owner:
                continue
            owner[u] = junc
            max_dist[u] = mu
            for v in fragment_graph.neighbors(u):
                if v in far_nodes and v not in owner:
                    nd = path_dist + fragment_graph.physical_dist(u, v)
                    nmu = max(mu, float(dists[v]))
                    heapq.heappush(heap, (nd, junc, v, nmu))
        return owner, max_dist

    def _label_merge_junctions(self, fragment_graph, owner, max_dist, dists):
        """Labels junctions reaching > d_far or bounding a far bridge."""
        far_dist = self.far_dist_threshold
        merge_juncs = {owner[v] for v in owner if dists[v] > far_dist}
        for v, junc_v in owner.items():
            for w in fragment_graph.neighbors(v):
                if w in owner and v < w and owner[w] != junc_v:
                    if max(max_dist[v], max_dist[w]) > far_dist:
                        merge_juncs.update((junc_v, owner[w]))
        return merge_juncs

    # --- 3. Recording & Deduplication ---
    def _record_site(
        self, gt_graph, fragment_graph, fragment_node, cable_val, comp_key=None
    ):
        """Snaps a site to a nearby branch point and appends it to records."""
        fragment_node = gutil.search_branching_node(
            fragment_graph, gt_graph.kdtree, fragment_node
        )
        voxel = fragment_graph.node_voxel[fragment_node]
        xyz = fragment_graph.node_xyz(fragment_node)

        gt_graph.labels_with_merge.add(fragment_graph.label)
        self.fragments_with_merge.add(fragment_graph.name)
        self.merge_sites.append(
            {
                "Fragment_Name": fragment_graph.name,
                "Segment_ID": fragment_graph.segment_id,
                "GroundTruth_ID": gt_graph.name,
                "Label": fragment_graph.label,
                "Voxel": tuple(map(int, voxel)),
                "World": tuple([float(round(t, 2)) for t in xyz]),
                self.cable_col: round(float(cable_val), 2),
                "_component_key": comp_key,
                "_node_id": int(fragment_node),
            }
        )

    def record_merge_site(
        self,
        gt_graph,
        fragment_graph,
        fragment_node,
        component,
        component_id=None,
    ):
        """
        Saves a merge site after snapping it to a nearby branching point.

        Parameters
        ----------
        gt_graph : LabeledGraph
            Graph to be evaluated.
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        fragment_node : int
            Node ID in the fragment graph corresponding to the candidate site.
        component : Set[int]
            Node IDs of the junction region that produced this site.
        component_id : int, optional
            Connected component ID of F[far_nodes] containing this junction.
        """
        comp_key = (
            (gt_graph.name, component_id) if component_id is not None else None
        )
        self._record_site(
            gt_graph,
            fragment_graph,
            fragment_node,
            fragment_graph.cable_length(component),
            comp_key=comp_key,
        )

    def add_merge_site_names(self):
        """Assigns unique names to detected merge sites."""
        self.merge_sites.index = [
            f"{self.site_prefix}-{i}.swc"
            for i in range(1, len(self.merge_sites) + 1)
        ]
        self.merge_sites.index.name = "Merge_ID"

    def _suppress_group(self, idxs):
        """Returns indices in one fragment group suppressed by greedy NMS."""
        sites = self.merge_sites
        idxs.sort(
            key=lambda i: (
                -sites[i].get(self.cable_col, 0.0),
                sites[i].get("_node_id", i),
                sites[i]["World"],
            )
        )
        xyz_arr = [sites[i]["World"] for i in idxs]
        kdtree = KDTree(xyz_arr)
        suppressed = set()
        for i, xyz in zip(idxs, xyz_arr):
            if i in suppressed:
                continue
            comp_i = sites[i].get("_component_key")
            for n in kdtree.query_ball_point(xyz, self.repeat_site_dist):
                j = idxs[n]
                comp_j = sites[j].get("_component_key")
                if j != i and (
                    comp_i is None or comp_j is None or comp_i != comp_j
                ):
                    suppressed.add(j)
        return suppressed

    def remove_repeat_merge_sites(self):
        """
        Applies greedy 3D NMS within each fragment: ranks sites by descending
        cable length (ties broken by node ID) and suppresses neighbors within
        "repeat_site_dist" that come from a different non-overlapping
        component.
        """
        if len(self.merge_sites) == 0:
            self.merge_sites = pd.DataFrame()
            return

        groups = defaultdict(list)
        for i, site in enumerate(self.merge_sites):
            groups[site["Fragment_Name"]].append(i)

        rm_idxs = set()
        for idxs in groups.values():
            rm_idxs |= self._suppress_group(idxs)

        kept = [
            {k: v for k, v in site.items() if not k.startswith("_")}
            for i, site in enumerate(self.merge_sites)
            if i not in rm_idxs
        ]
        self.merge_sites = pd.DataFrame(kept)
        self.add_merge_site_names()


class SelfMergeCountMetric(MergeCountMetric):
    """
    A skeleton metric subclass that counts self merges, where a fragment
    connects two parts of the same ground truth graph that are far apart
    along that graph.
    """

    name = "# Self Merges"
    min_shortcut_length = 100     # μm GT detour skipped to count as a jump
    min_intersection_length = 30  # μm fragment cable required on each side
    site_prefix = "self-merge"
    cable_col = "GT Path Length (μm)"

    def __init__(
        self,
        verbose=True,
        min_shortcut_length=None,
        near_dist_threshold=None,
        min_intersection_length=None,
        repeat_site_dist=None,
    ):
        """
        Instantiates a SelfMergeCountMetric object. Any threshold left as None
        falls back to the corresponding class attribute.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        min_shortcut_length, near_dist_threshold, min_intersection_length,
        repeat_site_dist : float, optional
            Per-instance overrides for the class-level distance thresholds.
        """
        super().__init__(
            verbose=verbose,
            near_dist_threshold=near_dist_threshold,
            min_intersection_length=min_intersection_length,
            repeat_site_dist=repeat_site_dist,
        )
        if min_shortcut_length is not None:
            self.min_shortcut_length = min_shortcut_length

    def search_for_merges(
        self,
        gt_graph,
        fragment_graph,
        labeled_nodes=None,
        labeled_kdtree=None,
    ):
        """
        Searches for self merges in a fragment graph by comparing it to a
        ground truth graph.

        Parameters
        ----------
        gt_graph : LabeledGraph
            Graph to be evaluated.
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        labeled_nodes : numpy.ndarray, optional
            Precomputed GT node IDs carrying "fragment_graph.label".
        labeled_kdtree : scipy.spatial.KDTree, optional
            Precomputed KD-tree built over "labeled_nodes".
        """
        # Root ground truth once for geodesic path length queries
        if gt_graph.node_parent is None:
            gt_graph.set_rooted_tree()

        # Project fragment nodes onto the labeled ground truth
        labeled_nodes, dists, idxs = self._project_to_gt(
            gt_graph, fragment_graph, labeled_nodes, labeled_kdtree
        )
        if labeled_nodes is None:
            return
        gt_nodes = {
            i: labeled_nodes[idxs[i]]
            for i in fragment_graph.nodes
            if dists[i] <= self.near_dist_threshold
        }

        # Iteratively prune short grazing runs and recompute jumps
        jumps = self.find_jumps(gt_graph, fragment_graph, gt_nodes)
        while jumps:
            short_nodes = self.find_short_runs(fragment_graph, gt_nodes, jumps)
            if not short_nodes:
                break
            for i in short_nodes:
                del gt_nodes[i]
            jumps = self.find_jumps(gt_graph, fragment_graph, gt_nodes)

        # Record each remaining jump as a self-merge site
        for fragment_node, (_, gt_path_length) in jumps.items():
            self._record_site(
                gt_graph, fragment_graph, fragment_node, gt_path_length
            )

    def find_jumps(self, gt_graph, fragment_graph, gt_nodes):
        """
        Finds fragment nodes where the GT projection jumps by more than
        "min_shortcut_length" beyond the traversed fragment cable.

        Parameters
        ----------
        gt_graph : LabeledGraph
            Graph to be evaluated.
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        gt_nodes : Dict[int, int]
            Closest GT node for each on-GT fragment node.

        Returns
        -------
        Dict[int, Tuple[int, float]]
            Maps each jump node to "(parent_node, gt_path_length)".
        """
        jumps = dict()
        for component in nx.connected_components(fragment_graph):
            # Start DFS from any on-GT node in this component
            root = next((i for i in component if i in gt_nodes), None)
            if root is None:
                continue

            # Track last on-GT anchor and fragment cable since that anchor
            anchors = dict()
            for i, j in nx.dfs_edges(fragment_graph, source=root):
                anchor, length = (i, 0.0) if i in gt_nodes else anchors[i]
                length += fragment_graph.physical_dist(i, j)
                anchors[j] = (anchor, length)

                # Flag jump if GT geodesic detour exceeds min_shortcut_length
                if j in gt_nodes:
                    max_length = length + self.min_shortcut_length
                    gt_i, gt_j = gt_nodes[anchor], gt_nodes[j]
                    if gt_graph.path_length(gt_i, gt_j, max_length) == np.inf:
                        jumps[j] = (i, gt_graph.path_length(gt_i, gt_j))
        return jumps

    def find_short_runs(self, fragment_graph, gt_nodes, jumps):
        """
        Finds on-GT nodes belonging to runs shorter than
        "min_intersection_length" after cutting the fragment at every jump.

        Parameters
        ----------
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        gt_nodes : Dict[int, int]
            Closest GT node for each on-GT fragment node.
        jumps : Dict[int, Tuple[int, float]]
            Jump map returned by "find_jumps".

        Returns
        -------
        Set[int]
            On-GT fragment node IDs belonging to short runs.
        """
        # Cut fragment at jump edges and accumulate on-GT cable per run
        cuts = {frozenset((i, j)) for j, (i, _) in jumps.items()}
        runs = {i: i for i in fragment_graph.nodes}
        lengths = defaultdict(float)
        for i, j in nx.dfs_edges(fragment_graph):
            runs[j] = j if frozenset((i, j)) in cuts else runs[i]
            if i in gt_nodes and j in gt_nodes and runs[i] == runs[j]:
                lengths[runs[j]] += fragment_graph.physical_dist(i, j)

        # Return on-GT nodes in runs below min_intersection_length
        min_length = self.min_intersection_length
        return {i for i in gt_nodes if lengths[runs[i]] < min_length}


class ERLMetric(SkeletonMetric):
    """
    A skeleton metric subclass that computes the expected run length (ERL).
    """

    name = "ERL"

    def __call__(self, gt_graphs):
        """
        Comptues the expected run length (ERL) of the given graphs.

        gt_graphs : Dict[str, LabeledGraph]
            Graphs to be evaluated.

        Returns
        -------
        results : pandas.DataFrame
            DataFrame where the indices are the dictionary keys and values are
            stored under a column called "self.name".
        """
        results = dict()
        for name, graph in self.get_iterator(gt_graphs.items()):
            results[name] = round(self.compute_graph_erl(graph), 2)
        return self.reformat(results)

    @staticmethod
    def compute_graph_erl(graph):
        """
        Computes the ERL of the given graph.

        Parameters
        ----------
        graph : LabeledGraph
            Graph to be evaluated.

        Returns
        -------
        float
            ERL of the given graph.
        """
        wgts = list()
        run_lengths = list()
        for label in graph.node_labels():
            # Compute run length for label
            nodes = graph.nodes_with_label(label)
            run_length = graph.run_length_from(nodes[0])
            graph.labeled_run_length += run_length

            # Update
            wgts.append(run_length)
            run_lengths.append(
                0 if label in graph.labels_with_merge else run_length
            )
        return np.average(run_lengths, weights=wgts) if len(wgts) > 0 else 0


# --- Derived Skeleton Metrics ---
class SplitRateMetric(SkeletonMetric):
    """
    A skeleton metric subclass that computes split rate as µm / num_splits.
    """

    name = "Split Rate"

    def __call__(self, gt_graphs, results):
        """
        Computes split rates for the given graphs.

        Parameters
        ----------
        gt_graphs : Dict[str, LabeledGraph]
            Graphs to be evaluated.
        results : pandas.DataFrame
            DataFrame containing the skeleton metric results computed so far.

        Returns
        -------
        results : pandas.DataFrame
            DataFrame where the indices are the dictionary keys and values are
            stored under a column called "self.name".
        """
        new_results = dict()
        for name, graph in self.get_iterator(gt_graphs.items()):
            if results["# Splits"][name] > 0:
                rl = gutil.compute_segmented_run_length(graph, results, name)
                new_results[name] = round(rl / results["# Splits"][name], 2)
            else:
                new_results[name] = np.nan
        return self.reformat(new_results)


class MergeRateMetric(SkeletonMetric):
    """
    A skeleton metric subclass that computes merge rate as µm / num_merges.
    """

    name = "Merge Rate"

    def __call__(self, gt_graphs, results):
        """
        Computes merge rates for the given graphs.

        Parameters
        ----------
        gt_graphs : Dict[str, LabeledGraph]
            Graphs to be evaluated.
        results : pandas.DataFrame
            Data frame containing the skeleton metric results computed so far.

        Returns
        -------
        results : pandas.DataFrame
            DataFrame where the indices are the dictionary keys and values are
            stored under a column called "self.name".
        """
        new_results = dict()
        for name, graph in self.get_iterator(gt_graphs.items()):
            if results["# Merges"][name] > 0:
                rl = gutil.compute_segmented_run_length(graph, results, name)
                new_results[name] = round(rl / results["# Merges"][name], 2)
            else:
                new_results[name] = np.nan
        return self.reformat(new_results)


class EdgeAccuracyMetric(SkeletonMetric):
    """
    A skeleton metric subclass that computes edge accuracy.
    """

    name = "Edge Accuracy"

    def __call__(self, gt_graphs, results):
        """
        Computes the edge accuracy of the given graphs.

        Parameters
        ----------
        gt_graphs : Dict[str, LabeledGraph]
            Graphs to be evaluated.
        results : pandas.DataFrame
            DataFrame containing the skeleton metric results computed so far.

        Returns
        -------
        results : pandas.DataFrame
            DataFrame where the indices are dictionary keys and values are
            stored under a column called "self.name".
        """
        new_results = dict()
        for idx in self.get_iterator(results.index):
            edge_accuracy = 100 - (
                results["% Split Edges"].loc[idx]
                + results["% Omit Edges"].loc[idx]
                + results["% Merged Edges"].loc[idx]
            )
            new_results[idx] = round(edge_accuracy, 2)
        return self.reformat(new_results)


class NormalizedERLMetric(SkeletonMetric):
    """
    A skeleton metric subclass that computes normalized expected run
    length (ERL).
    """

    name = "Normalized ERL"

    def __call__(self, gt_graphs, results):
        """
        Computes the normalized ERL of the given graphs.

        Parameters
        ----------
        gt_graphs : Dict[str, LabeledGraph]
            Graphs to be evaluated.
        results : pandas.DataFrame
            DataFrame containing the skeleton metric results computed so far.

        Returns
        -------
        results : pandas.DataFrame
            DataFrame where the indices are the dictionary keys and values are
            stored under a column called "self.name".
        """
        new_results = dict()
        for name, graph in self.get_iterator(gt_graphs.items()):
            normalized_erl = results["ERL"][name] / graph.run_length
            new_results[name] = round(normalized_erl, 4)
        return self.reformat(new_results)
