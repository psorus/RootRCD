"""Visualisation utilities — wraps causaldynamics.plot functions."""
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from causaldynamics.plot import plot_scm, plot_trajectories
from causaldynamics.scm import create_scm_graph

from flex_gen.types import GeneratedDataset


def plot_dataset(
    ds: GeneratedDataset,
    max_nodes: int = 12,
    figsize_ts: tuple = (14, 6),
    figsize_dag: tuple = (6, 5),
) -> plt.Figure:
    """Plot a GeneratedDataset in three panels.

    Panel 1 — time series grid (root nodes dimgrey, others orange)
    Panel 2 — causal DAG
    Panel 3 — adjacency matrix heatmap

    Parameters
    ----------
    ds        : GeneratedDataset
    max_nodes : int
        Truncate display to this many nodes.
    figsize_ts  : tuple  figure size for the time-series panel
    figsize_dag : tuple  figure size for the DAG + heatmap row

    Returns
    -------
    fig_dag : matplotlib.Figure  (DAG + heatmap figure)
    """
    N = ds.full_series.shape[1]
    display_n = min(N, max_nodes)

    # --- Panel 1: time series (causaldynamics plot_trajectories) ---
    da = xr.DataArray(
        ds.full_series[:, :display_n, np.newaxis].astype(np.float32),
        dims=["time", "node", "dim"],
    )
    root_nodes = ds.root_node_mask[:display_n]
    plot_trajectories(da, root_nodes=root_nodes)
    plt.suptitle("Synthetic Time Series (root=dimgrey, child=orange)", y=1.01)
    plt.tight_layout()

    # --- Panel 2 + 3: DAG and adjacency matrix ---
    fig_dag, axes = plt.subplots(1, 2, figsize=figsize_dag)

    # DAG via causaldynamics
    import torch
    A_tensor = torch.tensor(ds.adjacency_matrix[:display_n, :display_n])
    G = create_scm_graph(A_tensor, add_root_nodes_self_edges=True)
    plot_scm(
        G,
        root_nodes=torch.tensor(root_nodes),
        ax=axes[0],
        title="Causal DAG",
        figsize=figsize_dag,
    )

    # Adjacency matrix heatmap
    axes[1].imshow(ds.adjacency_matrix[:display_n, :display_n], cmap='Blues', aspect='auto')
    axes[1].set_title("Adjacency Matrix  A[i,j]=1 → i→j")
    axes[1].set_xlabel("child node j")
    axes[1].set_ylabel("parent node i")

    plt.tight_layout()
    return fig_dag
