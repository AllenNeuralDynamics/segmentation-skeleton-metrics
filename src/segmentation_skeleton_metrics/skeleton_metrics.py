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

    def __init__(self, verbose=True):
        """
        Instantiates a SplitEdgePercentMetric object.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        """
        # Call parent class
        super().__init__(verbose=verbose)

        # Instance attributes
        self.name = "% Split Edges"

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

    def __init__(self, verbose=True):
        """
        Instantiates an OmitEdgePercentMetric object.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        """
        # Call parent class
        super().__init__(verbose=verbose)

        # Instance attributes
        self.name = "% Omit Edges"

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

    def __init__(self, verbose=True):
        """
        Instantiates a MergedEdgePercentMetric object.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        """
        # Call parent class
        super().__init__(verbose=verbose)

        # Instance attributes
        self.name = "% Merged Edges"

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

    def __init__(self, verbose=True):
        """
        Instantiates a SplitCountMetric object.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        """
        # Call parent class
        super().__init__(verbose=verbose)

        # Instance attributes
        self.name = "# Splits"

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
        self.name = "Omit Lengths"
        self.split_lengths = []
        self.truncation_lengths = []
        self.records = []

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
        self.split_lengths = []
        self.truncation_lengths = []
        self.records = []
        self.n_neurons = 0
        self.n_truncated = 0
        results = dict()

        for name, graph in self.get_iterator(gt_graphs.items()):
            self.n_neurons += 1
            zero_nodes = set(np.where(graph.node_label == "0")[0])
            leaf_nodes = set(graph.leafs())

            split_count = 0
            truncation_count = 0
            for component in graph.connected_components(zero_nodes):
                length = graph.cable_length(component)
                is_truncation = bool(component & leaf_nodes)
                if is_truncation:
                    self.truncation_lengths.append(length)
                    truncation_count += 1
                else:
                    self.split_lengths.append(length)
                    split_count += 1
                x, y, z = graph.node_xyz_arr(list(component)).mean(axis=0)
                self.records.append(
                    {
                        "neuron": name,
                        "type": "truncation" if is_truncation else "split",
                        "length": length,
                        "num_nodes": len(component),
                        "x": x,
                        "y": y,
                        "z": z,
                    }
                )

            # Zero-length splits: adjacent nodes with different non-zero labels
            for i, j in graph.edges():
                li, lj = graph.node_label[i], graph.node_label[j]
                if li != "0" and lj != "0" and li != lj:
                    self.split_lengths.append(0)
                    split_count += 1
                    x, y, z = (
                        graph.node_xyz(i) + graph.node_xyz(j)
                    ) / 2
                    self.records.append(
                        {
                            "neuron": name,
                            "type": "split",
                            "length": 0,
                            "num_nodes": 0,
                            "x": x,
                            "y": y,
                            "z": z,
                        }
                    )

            # Include 0 for neurons with no splits
            if split_count == 0:
                self.split_lengths.append(0)
                self.records.append(
                    {
                        "neuron": name,
                        "type": "split",
                        "length": 0,
                        "num_nodes": 0,
                        "x": np.nan,
                        "y": np.nan,
                        "z": np.nan,
                    }
                )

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
    A skeleton metric subclass that counts the number merges.
    """

    # Distance (μm) beyond which a node is considered off the ground truth
    far_dist_threshold = 100

    # Distance (μm) within which a node is considered on the ground truth
    near_dist_threshold = 10

    # Cable length (μm) a fragment must follow the ground truth to intersect
    min_intersection_length = 50

    # Radius (μm) used to prune near-gt nodes when measuring added cable
    overlap_dist_threshold = 50

    # Distance (μm) within which two sites on one fragment are the same site
    repeat_site_dist = 40

    # Prefix of the names assigned to detected sites
    site_prefix = "merge"

    def __init__(self, verbose=True):
        """
        Instantiates a MergeCountMetric object.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        """
        # Call parent class
        super().__init__(verbose=verbose)

        # Instance attributes
        self.fragments_with_merge = set()
        self.merge_sites = list()
        self.name = "# Merges"

    # --- Core Routines ---
    def __call__(self, gt_graphs, fragment_graphs):
        """
        Counts the number of split merges in each of the given ground truth
        graphs.

        Parameters
        ----------
        gt_graphs : Dict[str, LabeledGraph]
            Graphs to be evaluated.
        fragment_graphs : Dict[str, FragmentGraph]
            Graphs corresponding to the predicted segmentation.

        Results
        -------
        results : pandas.DataFrame
            DataFrame where the indices are the dictionary keys and values are
            stored under a column called "self.name".
        """
        # Build label -> fragment lookup once
        label_to_fragments = defaultdict(list)
        for fragment_graph in fragment_graphs.values():
            label_to_fragments[fragment_graph.label].append(fragment_graph)

        # Main
        self.merge_sites = list()
        for gt_graph in self.get_iterator(gt_graphs.values()):
            # Build ground truth kd-tree
            gt_graph.set_kdtree()

            # Search intersecting fragments
            for label in gt_graph.node_labels():
                for fragment_graph in label_to_fragments.get(label, []):
                    self.search_for_merges(gt_graph, fragment_graph)

        # Postprocess merge sites
        self.remove_repeat_merge_sites()

        # Compile results
        results = dict()
        for name in gt_graphs:
            if len(self.merge_sites) > 0:
                num_merges = (self.merge_sites["GroundTruth_ID"] == name).sum()
            else:
                num_merges = 0
            results[name] = num_merges
        return self.reformat(results)

    def search_for_merges(self, gt_graph, fragment_graph):
        """
        Searches for potential merge errors in a fragment graph by comparing
        it to a ground truth graph.

        Parameters
        ----------
        gt_graph : LabeledGraph
            Graph to be evaluated.
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        """
        # Build KD-tree from only gt_graph nodes with this fragment's class label.
        # Using the full graph would cause false positives when multiple fragments map
        # to the same class, since adjacent ground-truth neurons can be spatially close.
        labeled_nodes = gt_graph.nodes_with_label(fragment_graph.label)
        if len(labeled_nodes) == 0:
            return

        # Distance from every fragment node to the labeled ground truth
        labeled_kdtree = KDTree(gt_graph.node_xyz_arr(labeled_nodes))
        dists, _ = labeled_kdtree.query(fragment_graph.node_xyz_arr())

        # Each far component that reaches ground truth marks a merge site
        for component in self.find_far_components(fragment_graph, dists):
            site = self.find_merge_site(fragment_graph, component, dists)
            if site is not None:
                self.record_merge_site(
                    gt_graph, fragment_graph, site, component
                )

    def find_far_components(self, fragment_graph, dists):
        """
        Finds connected components of fragment nodes that are far from the
        labeled ground truth and are anchored by a leaf that lies beyond
        "far_dist_threshold".

        Parameters
        ----------
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        dists : numpy.ndarray
            Distance from each fragment node to the labeled ground truth.

        Yields
        ------
        Set[int]
            Node IDs forming a single far component.
        """
        # Partition nodes into near and far
        near_dist = MergeCountMetric.near_dist_threshold
        far_dist = MergeCountMetric.far_dist_threshold
        far_nodes = {i for i in fragment_graph.nodes if dists[i] > near_dist}
        near_nodes = set(fragment_graph.nodes) - far_nodes

        # Absorb near runs that only brush past the ground truth
        min_length = MergeCountMetric.min_intersection_length
        for intersection in fragment_graph.connected_components(near_nodes):
            if fragment_graph.cable_length(intersection) < min_length:
                far_nodes |= intersection

        # Ignore components not anchored by a far leaf
        for component in fragment_graph.connected_components(far_nodes):
            if any(
                fragment_graph.degree[i] == 1 and dists[i] > far_dist
                for i in component
            ):
                yield component

    def find_merge_site(self, fragment_graph, component, dists):
        """
        Finds the node where a far component meets the ground truth.

        Parameters
        ----------
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        component : Set[int]
            Node IDs forming a far component.
        dists : numpy.ndarray
            Distance from each fragment node to the labeled ground truth.

        Returns
        -------
        int or None
            Node ID where the component meets the ground truth, or None if it
            never reaches the ground truth.
        """
        boundary = set()
        for i in component:
            for j in fragment_graph.neighbors(i):
                if j not in component:
                    boundary.add(j)
        return min(boundary, key=lambda j: dists[j]) if boundary else None

    def record_merge_site(
        self, gt_graph, fragment_graph, fragment_node, component
    ):
        """
        Saves a merge site to an internal data structure, after moving it to a
        nearby branching point when one exists.

        Parameters
        ----------
        gt_graph : LabeledGraph
            Graph to be evaluated.
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        fragment_node : int
            Node ID in the fragment graph corresponding to the candidate site.
        component : Set[int]
            Node IDs of the far component that produced this site. Its cable
            length is the cable added by this merge.
        """
        # Move site to nearby branching point if possible
        fragment_node = gutil.search_branching_node(
            fragment_graph, gt_graph.kdtree, fragment_node
        )

        # Record site as merge mistake
        voxel = fragment_graph.node_voxel[fragment_node]
        xyz = fragment_graph.node_xyz(fragment_node)
        added_length = fragment_graph.cable_length(component)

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
                "Added Cable Length (μm)": round(float(added_length), 2),
            }
        )

    # --- Helpers ---
    def add_merge_site_names(self):
        """
        Assigns unique name to detected merge sites.
        """
        row_names = list()
        for i, _ in enumerate(self.merge_sites.index, 1):
            row_names.append(f"{self.site_prefix}-{i}.swc")
        self.merge_sites.index = row_names
        self.merge_sites.index.name = "Merge_ID"

    def remove_repeat_merge_sites(self):
        """
        Removes merge sites that are spatially redundant, meaning they arise
        from the same fragment and lie within "repeat_site_dist" of each other.
        Sites from different fragments are distinct mistakes and are never
        combined. Sites from the same fragment detected from different ground
        truth graph perspectives (which happens when a segment merges two
        neurons) are deduplicated here to avoid double-counting.
        """
        if len(self.merge_sites) == 0:
            self.merge_sites = pd.DataFrame()
            return

        # Group sites by the fragment they arise from. Using Fragment_Name
        # (not Label) so that the same merge site detected from two different
        # ground truth graph perspectives collapses into one entry.
        groups = defaultdict(list)
        for i, site in enumerate(self.merge_sites):
            groups[site["Fragment_Name"]].append(i)

        # Search for repeat sites within each group
        rm_idxs = set()
        for idxs in groups.values():
            xyz_arr = [self.merge_sites[i]["World"] for i in idxs]
            kdtree = KDTree(xyz_arr)
            for i, xyz in zip(idxs, xyz_arr):
                if i not in rm_idxs:
                    nbs = kdtree.query_ball_point(
                        xyz, MergeCountMetric.repeat_site_dist
                    )
                    rm_idxs |= {idxs[n] for n in nbs if idxs[n] != i}

        # Remove repeat sites
        self.merge_sites = pd.DataFrame(self.merge_sites).drop(rm_idxs)
        self.add_merge_site_names()


class SelfMergeCountMetric(MergeCountMetric):
    """
    A skeleton metric subclass that counts the number of self merges, which
    are fragments that connect two parts of the same ground truth graph that
    are far apart along that graph.

    Walking along a fragment, the closest ground truth node normally advances
    along the ground truth at the same rate. At a self merge it jumps: the
    fragment reaches within a few microns a ground truth location that the
    ground truth itself only reaches after a long detour.
    """

    # Ground truth cable (μm) a fragment path must skip to be a jump
    min_shortcut_length = 100

    # Cable length (μm) a fragment must follow each side of a jump
    min_intersection_length = 30

    site_prefix = "self-merge"

    def __init__(self, verbose=True):
        """
        Instantiates a SelfMergeCountMetric object.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        """
        # Call parent class
        super().__init__(verbose=verbose)

        # Instance attributes
        self.name = "# Self Merges"

    # --- Core Routines ---
    def search_for_merges(self, gt_graph, fragment_graph):
        """
        Searches for self merges in a fragment graph by comparing it to a
        ground truth graph.

        Parameters
        ----------
        gt_graph : LabeledGraph
            Graph to be evaluated.
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        """
        # Root ground truth so that path lengths can be measured
        if gt_graph.node_parent is None:
            gt_graph.set_rooted_tree()

        # Project fragment nodes onto the labeled ground truth
        labeled_nodes = gt_graph.nodes_with_label(fragment_graph.label)
        if len(labeled_nodes) == 0:
            return

        labeled_kdtree = KDTree(gt_graph.node_xyz_arr(labeled_nodes))
        dists, idxs = labeled_kdtree.query(fragment_graph.node_xyz_arr())
        gt_nodes = {
            i: labeled_nodes[idxs[i]]
            for i in fragment_graph.nodes
            if dists[i] <= self.near_dist_threshold
        }

        # Drop runs that only brush past another strand, then search again
        jumps = self.find_jumps(gt_graph, fragment_graph, gt_nodes)
        while len(jumps) > 0:
            short_nodes = self.find_short_runs(fragment_graph, gt_nodes, jumps)
            if len(short_nodes) == 0:
                break
            for i in short_nodes:
                del gt_nodes[i]
            jumps = self.find_jumps(gt_graph, fragment_graph, gt_nodes)

        # Each remaining jump marks a self merge site
        for fragment_node, (_, gt_path_length) in jumps.items():
            self.record_self_merge_site(
                gt_graph, fragment_graph, fragment_node, gt_path_length
            )

    def find_jumps(self, gt_graph, fragment_graph, gt_nodes):
        """
        Finds fragment nodes where the projection onto the ground truth jumps
        to a distant part of the ground truth graph. Each node on the ground
        truth is compared with its anchor, which is the last node on the
        ground truth on the way back to the root of the search. The node is a
        jump if the ground truth path between them is longer than the fragment
        path by more than "min_shortcut_length".

        Parameters
        ----------
        gt_graph : LabeledGraph
            Graph to be evaluated.
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        gt_nodes : Dict[int, int]
            Closest ground truth node for each fragment node that is on the
            ground truth.

        Returns
        -------
        jumps : Dict[int, Tuple[int, float]]
            Dictionary that maps each jump node to its parent in the search
            and the length of the ground truth path that the fragment skips.
        """
        jumps = dict()
        for component in nx.connected_components(fragment_graph):
            # Search fragment from a node on the ground truth
            root = next((i for i in component if i in gt_nodes), None)
            if root is None:
                continue

            anchors = dict()
            for i, j in nx.dfs_edges(fragment_graph, source=root):
                # Find anchor of node j
                anchor, length = (i, 0) if i in gt_nodes else anchors[i]
                length += fragment_graph.physical_dist(i, j)
                anchors[j] = (anchor, length)

                # Check whether ground truth takes a detour between them
                if j in gt_nodes:
                    max_length = length + self.min_shortcut_length
                    gt_i, gt_j = gt_nodes[anchor], gt_nodes[j]
                    if gt_graph.path_length(gt_i, gt_j, max_length) == np.inf:
                        jumps[j] = (i, gt_graph.path_length(gt_i, gt_j))
        return jumps

    def find_short_runs(self, fragment_graph, gt_nodes, jumps):
        """
        Finds nodes on the ground truth that belong to a run which is too
        short to be an intersection, where a run is a piece of the fragment
        that is left after cutting it at every jump.

        Parameters
        ----------
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        gt_nodes : Dict[int, int]
            Closest ground truth node for each fragment node that is on the
            ground truth.
        jumps : Dict[int, Tuple[int, float]]
            Dictionary that maps each jump node to its parent in the search
            and the length of the ground truth path that the fragment skips.

        Returns
        -------
        short_nodes : Set[int]
            Nodes on the ground truth that belong to a short run.
        """
        # Assign nodes to runs and measure the cable on the ground truth
        cuts = {frozenset((i, j)) for j, (i, _) in jumps.items()}
        runs = {i: i for i in fragment_graph.nodes}
        lengths = defaultdict(float)
        for i, j in nx.dfs_edges(fragment_graph):
            runs[j] = j if frozenset((i, j)) in cuts else runs[i]
            if i in gt_nodes and j in gt_nodes and runs[i] == runs[j]:
                lengths[runs[j]] += fragment_graph.physical_dist(i, j)

        # Find nodes in short runs
        min_length = self.min_intersection_length
        return {i for i in gt_nodes if lengths[runs[i]] < min_length}

    def record_self_merge_site(
        self, gt_graph, fragment_graph, fragment_node, gt_path_length
    ):
        """
        Saves a self merge site to an internal data structure, after moving
        it to a nearby branching point when one exists.

        Parameters
        ----------
        gt_graph : LabeledGraph
            Graph to be evaluated.
        fragment_graph : FragmentGraph
            Graph corresponding to a segment in the predicted segmentation.
        fragment_node : int
            Node ID in the fragment graph corresponding to the candidate site.
        gt_path_length : float
            Length of the ground truth path between the two parts of the
            ground truth graph that the fragment connects.
        """
        # Move site to nearby branching point if possible
        fragment_node = gutil.search_branching_node(
            fragment_graph, gt_graph.kdtree, fragment_node
        )

        # Record site as merge mistake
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
                "GT Path Length (μm)": round(float(gt_path_length), 2),
            }
        )


class ERLMetric(SkeletonMetric):
    """
    A skeleton metric subclass that computes the expected run length (ERL).
    """

    def __init__(self, verbose):
        """
        Instantiates an ERL object.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        """
        # Call parent class
        super().__init__(verbose=verbose)

        # Instance attributes
        self.name = "ERL"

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

    def __init__(self, verbose=True):
        """
        Instantiates a SplitRateMetric object.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        """
        # Call parent class
        super().__init__(verbose=verbose)

        # Instance attributes
        self.name = "Split Rate"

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

    def __init__(self, verbose=True):
        """
        Instantiates a MergeRateMetric object.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        """
        # Call parent class
        super().__init__(verbose=verbose)

        # Instance attributes
        self.name = "Merge Rate"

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

    def __init__(self, verbose=True):
        """
        Instantiates an EdgeAccuracyMetric object.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        """
        # Call parent class
        super().__init__(verbose=verbose)

        # Instance attributes
        self.name = "Edge Accuracy"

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

    def __init__(self, verbose=True):
        """
        Instantiates a NormalizedERLMetric object.

        Parameters
        ----------
        verbose : bool, optional
            Indication of whether to display a progress bar. Default is True.
        """
        # Call parent class
        super().__init__(verbose=verbose)

        # Instance attributes
        self.name = "Normalized ERL"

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
