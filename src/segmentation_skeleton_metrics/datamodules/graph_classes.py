"""
Created on Wed Dec 21 19:00:00 2022

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Implementation of a custom subclass of NetworkX.Graph called SkeletonGraph.

"""

from collections import defaultdict, deque
from io import StringIO
from scipy.spatial import KDTree

import networkx as nx
import numpy as np
import os

from segmentation_skeleton_metrics.utils import util


class SkeletonGraph(nx.Graph):
    """
    A subclass of the NetworkX.Graph designed for graphs built from SWC files.
    This class extends the functionality of the standard Graph class by adding
    support for handling node labels and voxel coordinates. In this subclass,
    node IDs serve as direct indices for accessing the labels and voxels
    attributes.

    Attributes
    ----------
    anisotropy : numpy.ndarray
        Image to physical coordinates scaling factors to account for the
        anisotropy of the microscope.
    filename : str
        Filename of SWC file that graph is built from.
    run_length : float
        Physical cable length of the graph.
    voxels : numpy.ndarray
        A 3D array that contains a voxel coordinate for each node.
    """

    colors = [
        "# COLOR 1.0 0.0 1.0",  # pink
        "# COLOR 0.0 1.0 1.0",  # cyan
        "# COLOR 1.0 1.0 0.0",  # yellow
        "# COLOR 0.0 0.5 1.0",  # blue
        "# COLOR 1.0 0.5 0.0",  # orange
        "# COLOR 0.5 0.0 1.0",  # purple
        "# COLOR 0.0 0.8 0.8",  # teal
        "# COLOR 0.6 0.0 0.6",  # plum
    ]

    def __init__(self, anisotropy=(1.0, 1.0, 1.0), name=None, swc_color=""):
        """
        Initializes a SkeletonGraph, including setting the anisotropy and
        initializing the run length attributes.

        Parameters
        ----------
        anisotropy : ArrayLike, optional
            Image to physical coordinates scaling factors to account for the
            anisotropy of the microscope. Default is (1.0, 1.0, 1.0).
        name : str, optional
            Name of the SWC file that graph is built from.
        swc_color : str, optional
            Color used in SWC file of the graph. Default is an empty string.
        """
        # Call parent class
        super().__init__()

        # Instance attributes
        self.anisotropy = np.array(anisotropy)
        self.filename = None
        self.highlighted_nodes = set()
        self.kdtree = None
        self.name = name
        self.node_voxel = None
        self.run_length = 0
        self.swc_color = swc_color

    def set_kdtree(self):
        """
        Builds a KD-Tree from the node physical coordinates.
        """
        self.kdtree = KDTree(self.node_xyz_arr())

    def set_voxels(self, voxels):
        """
        Sets the "node_voxel" attribute for the graph.

        Parameters
        ----------
        voxels : ArrayLike
            Voxel coordinates for each node in the graph.
        """
        self.node_voxel = np.array(voxels, dtype=np.int32)

    def set_filename(self, filename):
        """
        Sets the filename attribute which corresponds to the SWC file that the
        graph is built from.

        Parameters
        ----------
        filename : str
            Name of the SWC file that the graph is built from.
        """
        self.filename = filename

    def set_nodes(self, num_nodes):
        """
        Adds nodes to the graph. The nodes are assigned indices from 0 to
        "num_nodes".

        Parameters
        ----------
        num_nodes : int
            Number of nodes to be added to the graph.
        """
        self.add_nodes_from(np.arange(num_nodes))

    def add_graph(self, graph, set_kdtree=True):
        """
        Adds nodes and edges of another graph to this graph.

        Parameters
        ----------
        graph : SkeletonGraph
            Graph to add.
        set_kdtree : bool, optional
            If True, rebuilds KD-Tree after updating graph. Default is True.
        """
        # Add nodes and edges
        offset = len(self.node_voxel)
        self.add_edges_from((u + offset, v + offset) for u, v in graph.edges)

        # Add voxel coordinates
        self.node_voxel = np.concatenate(
            (self.node_voxel, graph.node_voxel), axis=0
        )
        if set_kdtree:
            self.set_kdtree()

    # --- Getters ---
    def dist(self, i, j):
        """
        Computes the Euclidean distance between the voxel coordinates
        cooresponding to the given nodes.

        Parameters
        ----------
        i : int
            Node ID.
        j : int
            Node ID.

        Returns
        -------
        float
            Distance between voxel coordinates of the given nodes.
        """
        return np.linalg.norm(self.node_voxel[i] - self.node_voxel[j])

    def physical_dist(self, i, j):
        """
        Computes the Euclidean distance between the physical coordinates
        cooresponding to the given nodes.

        Parameters
        ----------
        i : int
            Node ID.
        j : int
            Node ID.

        Returns
        -------
        float
            Euclidean distance between physical coordinates of the given
            nodes.
        """
        return np.linalg.norm(self.node_xyz(i) - self.node_xyz(j))

    def leafs(self):
        """
        Gets all leafs nodes.

        Returns
        -------
        List[int]
            Leaf nodes in the given graph.
        """
        return [node for node in self.nodes if self.degree[node] == 1]

    def cable_length(self, nodes):
        """
        Computes the cable length spanned by the given nodes.

        Parameters
        ----------
        nodes : Set[int]
            Node IDs to compute the cable length of.

        Returns
        -------
        float
            Cable length in microns.
        """
        length = 0
        for i in nodes:
            for j in self.neighbors(i):
                if j in nodes and i < j:
                    length += self.physical_dist(i, j)
        return length

    def _farthest_node(self, start, nodes):
        """
        Finds the node in "nodes" at maximum path distance from "start"
        within the subgraph induced by "nodes".

        Parameters
        ----------
        start : int
            Starting node ID in "nodes".
        nodes : Set[int]
            Node IDs that induce the subgraph.

        Returns
        -------
        Tuple[int, float]
            Farthest node ID and its physical path distance from "start".
        """
        best_node, best_dist = start, 0.0
        visited = {start}
        queue = deque([(start, 0.0)])
        while queue:
            i, dist = queue.popleft()
            if dist > best_dist:
                best_node, best_dist = i, dist
            for j in self.neighbors(i):
                if j in nodes and j not in visited:
                    visited.add(j)
                    queue.append((j, dist + self.physical_dist(i, j)))
        return best_node, best_dist

    def longest_path_length(self, nodes):
        """
        Computes the physical length of the longest path in the connected
        subgraph induced by "nodes" (tree diameter via two-pass BFS).

        Parameters
        ----------
        nodes : Set[int]
            Node IDs forming a connected subgraph.

        Returns
        -------
        float
            Length of the longest path in microns.
        """
        if len(nodes) < 2:
            return 0.0
        start = next(iter(nodes))
        endpoint, _ = self._farthest_node(start, nodes)
        _, diameter = self._farthest_node(endpoint, nodes)
        return diameter

    def connected_components(self, nodes):
        """
        Finds the connected components of the subgraph induced on "nodes".

        Parameters
        ----------
        nodes : Set[int]
            Node IDs that induce the subgraph.

        Yields
        ------
        Set[int]
            Node IDs forming a single connected component.
        """
        visited = set()
        for root in nodes:
            if root in visited:
                continue
            component, queue = set(), deque([root])
            visited.add(root)
            while queue:
                i = queue.popleft()
                component.add(i)
                for j in self.neighbors(i):
                    if j in nodes and j not in visited:
                        queue.append(j)
                        visited.add(j)
            yield component

    def node_xyz(self, i):
        """
        Gets the physical coordinate of the given node.

        Parameters
        ----------
        i : int
            Node ID.

        Returns
        -------
        numpy.ndarray
            Physical coordinate of the given node.
        """
        return self.node_voxel[i][::-1] * self.anisotropy

    def node_xyz_arr(self, nodes=None):
        """
        Gets the physical coordinates of the given nodes.

        Parameters
        ----------
        nodes : ArrayLike, optional
            Node IDs to get coordinates of. Default is None, which uses all
            nodes in the graph.

        Returns
        -------
        numpy.ndarray
            Physical coordinates, of shape (len(nodes), 3).
        """
        voxels = self.node_voxel if nodes is None else self.node_voxel[nodes]
        return voxels[:, [2, 1, 0]] * self.anisotropy

    def color(self):
        """
        Gets the display color of the skeleton to be written to an SWC file.

        Returns
        -------
        str
            String representing the color in the format "# COLOR R G B".
        """
        return self.swc_color or util.sample_once(SkeletonGraph.colors)

    def radius(self):
        """
        Gets the radius of the skeleton to be written to an SWC file.

        Returns
        -------
        float
            Radius of the skeleton.
        """
        return 3

    def run_length_from(self):
        """
        Placeholder method to be implemented by subclasses.
        """
        pass

    # --- Writers ---
    def to_zipped_swcs(self, zip_writer, use_color=True):
        """
        Writes the graph to an SWC file format, which is then stored in a ZIP
        archive.

        Parameters
        ----------
        zip_writer : zipfile.ZipFile
            A ZipFile object that will store the generated SWC file.
        use_color : bool, optional
            Indication of whether to use the class color. Default is True.
        """
        for cnt, nodes in enumerate(map(list, nx.connected_components(self))):
            filename = f"{self.name}.{cnt}.swc"
            zip_writer.writestr(filename, self._generate_swc_text(nodes[0]))

    def to_swcs(self, output_dir, use_color=True):
        """
        Writes the graph to an SWC file format, which is then stored in the
        given local directory.
        archive.

        Parameters
        ----------
        output_dir : str
            Path to directory that SWC files will be written to.
        use_color : bool, optional
            Indication of whether to use the class color. Default is True.
        """
        for cnt, nodes in enumerate(map(list, nx.connected_components(self))):
            path = os.path.join(output_dir, f"{self.name}.{cnt}.swc")
            with open(path, "w") as file:
                file.write(self._generate_swc_text(nodes[0], use_color))

    def _generate_swc_text(self, root, use_color=True):
        """
        Generates the text to store that graph as an SWC file.

        Parameters
        ----------
        root : int
            Node ID used as root of SWC file.
        use_color : bool, optional
            Indication of whether to use the class color. Default is True.
        """

        # Subroutines
        def write_entry(node, parent):
            """
            Writes a line in an SWC file

            Parameters
            ----------
            node : int
                Node ID.
            parent : int
                Node ID of the parent.
            """
            x, y, z = self.node_xyz(node)
            r = 7 if node in self.highlighted_nodes else self.radius()
            node_id = cnt
            parent_id = node_to_idx[parent]
            node_to_idx[node] = node_id
            text_buffer.write(f"\n{node_id} 2 {x} {y} {z} {r} {parent_id}")

        # Create writer
        text_buffer = StringIO()
        text_buffer.write(self.color()) if use_color else None
        text_buffer.write("\n# id, type, z, y, x, r, pid")

        # Special case: root
        cnt = 1
        node_to_idx = defaultdict(lambda: -1)
        write_entry(root, -1)

        # General case: non-root
        for i, j in nx.dfs_edges(self, source=root):
            cnt += 1
            write_entry(j, i)
        return text_buffer.getvalue()


class LabeledGraph(SkeletonGraph):
    """
    Subclass of SkeletonGraph with the provides support for node-level
    labeling and tracking label assignments.
    """

    def __init__(self, anisotropy=(1.0, 1.0, 1.0), name=None):
        """
        Instantiates a LabeledGraph object.

        Parameters
        ----------
        anisotropy : ArrayLike
            Image to physical coordinates scaling factors to account for the
            anisotropy of the microscope.
        name : str or None
            Name of the graph which is derived from the SWC filename. Default
            is None.
        """
        # Call parent class
        super().__init__(anisotropy=anisotropy, name=name)

        # Instance attributes
        self.labels_with_merge = set()
        self.labeled_run_length = 0
        self.node_depth = None
        self.node_parent = None
        self.node_parent_dist = None

    def init_node_labels(self):
        """
        Initializes the "node_label" attribute for the graph.
        """
        error_msg = "Graph must have nodes to initialize node labels!"
        assert self.number_of_nodes() > 0, error_msg
        self.node_label = np.empty((self.number_of_nodes()), dtype=object)

    # --- Core Routines ---
    def node_labels(self):
        """
        Gets the unique non-zero label values in the "labels" attribute.

        Returns
        -------
        node_labels : Set[str]
            Unique non-zero label values assigned to nodes in the graph.
        """
        node_labels = set(np.unique(self.node_label))
        node_labels.discard("0")
        return node_labels

    def nodes_with_label(self, label):
        """
        Gets the IDs of nodes that have the specified label value.

        Parameters
        ----------
        label : str
            Label value to search for in the "node_label" attribute.

        Returns
        -------
        numpy.ndarray
            Node IDs that have the specified label.
        """
        return np.where(self.node_label == label)[0]

    def set_rooted_tree(self):
        """
        Roots each connected component of the graph and caches parent IDs,
        depths, and parent edge lengths for fast geodesic path queries.
        """
        # Root each connected component via DFS
        n = len(self.node_voxel)
        self.node_parent = np.full(n, -1, dtype=int)
        self.node_depth = np.zeros(n, dtype=int)
        for i, j in nx.dfs_edges(self):
            self.node_parent[j] = i
            self.node_depth[j] = self.node_depth[i] + 1

        # Precompute physical edge lengths to parents for O(1) lookup
        self.node_parent_dist = np.zeros(n, dtype=float)
        children = np.where(self.node_parent != -1)[0]
        if len(children) > 0:
            xyz = self.node_xyz_arr()
            self.node_parent_dist[children] = np.linalg.norm(
                xyz[children] - xyz[self.node_parent[children]], axis=1
            )

    def path_length(self, i, j, max_length=np.inf):
        """
        Computes the physical length of the path between two nodes.

        Parameters
        ----------
        i : int
            Node ID.
        j : int
            Node ID.
        max_length : float, optional
            Length at which the search is abandoned. Default is np.inf.

        Returns
        -------
        length : float
            Physical path length between the given nodes, or np.inf if the
            nodes are disconnected or the path is longer than "max_length".
        """
        length = 0.0
        while i != j:
            # Step from the deeper node toward the root
            if self.node_depth[i] < self.node_depth[j]:
                i, j = j, i
            parent = self.node_parent[i]
            if parent == -1:
                return np.inf

            # Accumulate cached edge length and bail early if past max_length
            length += self.node_parent_dist[i]
            if length > max_length:
                return np.inf
            i = parent
        return length

    def relabel_nodes(self, label_handler):
        """
        Relabels graph nodes according to a set of label connections defined
        in the specified file.

        Parameters
        ----------
        label_handler : LabelHander
            Object that retrieves sets node labels.
        """
        vget = np.vectorize(label_handler.get)
        self.node_label = vget(self.node_label)
        self.fix_label_misalignments()

    def remove_nodes_with_label(self, label):
        """
        Removes nodes with the given label

        Parameters
        ----------
        label : str
            Label to be deleted from graph.
        """
        nodes = self.nodes_with_label(label)
        self.remove_nodes_from(nodes)

    def run_length_from(self, root):
        """
        Computes the physical path length of the label-based connected
        component that contains "root".

        Parameters
        ----------
        root : int
            Node contained in connected component to compute run length of.

        Returns
        -------
        run_length : float
            Physical path length.
        """
        # Initializations
        root_label = self.node_label[root]
        run_length = 0

        # Main
        queue = [(root, root)]
        visited = set([root])
        while queue:
            # Visit node
            i, j = queue.pop()
            run_length += self.physical_dist(i, j)

            # Update queue
            for k in self.neighbors(j):
                if k not in visited and self.node_label[k] == root_label:
                    queue.append((j, k))
                    visited.add(k)
        return run_length

    def update_node_labels(self, nodes, new_label):
        """
        Updates the label of the given nodes with a specified label.

        Parameters
        ----------
        nodes : List[int]
            Nodes to be updated.
        new_label : str
            New label of nodes.
        """
        for i in nodes:
            self.node_label[i] = new_label

    def fix_label_misalignments(self):
        """
        Fixes misalignments between the labeled graph and segmentation.
        """
        visited = set()
        for i, j in deque(nx.dfs_edges(self)):
            # Check whether to visit edge
            if frozenset({i, j}) in visited:
                continue

            # Visit edge
            if str(self.node_label[j]) == "0":
                self.check_misalignment(visited, i, j)
            visited.add(frozenset({i, j}))

    def check_misalignment(self, visited_edges, nb, root):
        """
        Determines whether zero-valued label corresponds to a misalignment
        between the graph and segmentation mask.

        Parameters
        ----------
        visited_edges : List[Frozenset[int]]
            List of edges in "graph" that have been visited.
        nb : int
            Neighbor of "root".
        root : int
            Node where possible misalignment starts (i.e. zero-valued label).
        """
        # Search graph
        label_collisions = set()
        queue = deque([root])
        visited = set()
        while queue:
            # Visit node
            j = queue.popleft()
            label_j = str(self.node_label[j])
            if label_j != "0":
                label_collisions.add(label_j)
            visited.add(j)

            # Update queue
            if label_j == "0":
                for k in self.neighbors(j):
                    if k not in visited:
                        if frozenset({j, k}) not in visited_edges or k == nb:
                            queue.append(k)
                            visited_edges.add(frozenset({j, k}))

        # Update zero nodes
        if len(label_collisions) == 1:
            label = label_collisions.pop()
            self.update_node_labels(visited, label)

    # --- Helpers ---
    def get_bbox(self, nodes):
        """
        Calculates the minimal bounding box containing the voxel coordinates
        for a given collection of nodes. Useful for labelling the graph by
        reading patches from the segmentation.

        Parameters
        ----------
        nodes : Container
            Node indices for which to compute the bounding box.

        Returns
        -------
        Dict[str, Tuple[int]
            Dictionary containing the bounding box coordinates:
            - "min": minimum voxel coordinates along each axis.
            - "max": maximum voxel coordinates along each axis.
        """
        voxels = self.node_voxel[list(nodes)]
        return {"min": voxels.min(axis=0), "max": voxels.max(axis=0) + 1}

    def color(self):
        """
        Gets the display color of the skeleton to be written to an SWC file.

        Returns
        -------
        str
            String representing the color in the format "# COLOR R G B".
        """
        return self.swc_color or "# COLOR 1.0 1.0 1.0"

    def radius(self):
        """
        Gets the radius of the skeleton to be written to an SWC file.

        Returns
        -------
        float
            Radius of the skeleton.
        """
        return 2


class FragmentGraph(SkeletonGraph):
    """
    Subclass of SkeletonGraph for skeletons obtained from a segmentation.
    """

    def __init__(
        self,
        anisotropy=(1.0, 1.0, 1.0),
        name=None,
        label=None,
        segment_id=None,
        swc_color="",
    ):
        """
        Instantiates a FragmentGraph object.

        Parameters
        ----------
        anisotropy : ArrayLike, optional
            Image to physical coordinates scaling factors to account for the
            anisotropy of the microscope. Default is (1.0, 1.0, 1.0).
        name : str or None, optional
            Name of the graph which is derived from the SWC filename. Default
            is None.
        label : int, optional
            Graph-level label that corresponds to a node-level label given to
            a ground truth graph. Default is None.
        segment_id : str, optional
            Segment ID of the segment the given skeleton was obtained from.
            Default is None.
        swc_color : str, optional
            Color used in SWC file of the graph. Default is an empty string.
        """
        # Call parent class
        super().__init__(anisotropy=anisotropy, name=name, swc_color=swc_color)

        # Instance attributes
        self.label = label
        self.segment_id = segment_id

    def add_highlighted_edge(self, i, j):
        """
        Adds an edge between two nodes and mark both endpoints as highlighted.

        Parameters
        ----------
        i : int
            First node.
        j : int
            Second node.
        """
        self.highlighted_nodes = self.highlighted_nodes.union({i, j})
        self.add_edge(i, j)

    def run_length_from(self, root):
        """
        Computes the physical path length of the connected component that
        contains "root".

        Parameters
        ----------
        root : int
            Node contained in connected component to compute run length of.

        Returns
        -------
        run_length : float
            Physical path length.
        """
        run_length = 0
        queue = [(root, root)]
        visited = set([root])
        while queue:
            # Visit node
            i, j = queue.pop()
            run_length += self.physical_dist(i, j)

            # Update queue
            for k in self.neighbors(j):
                if k not in visited:
                    queue.append((j, k))
                    visited.add(k)
        return run_length

    def set_color(self, swc_color):
        """
        Sets the graph's color color which is written to an SWC file.

        Parameters
        ----------
        swc_color : str, optional
            Color used in SWC file of the graph. Default is an empty string.
        """
        self.swc_color = swc_color

    def update_label(self, label_handler):
        """
        Updates the segment label using an external label handler.

        Parameters
        ----------
        label_handler : LabelHandler
            Object used to map a segment ID to a label.
        """
        self.label = label_handler.get(self.label)
