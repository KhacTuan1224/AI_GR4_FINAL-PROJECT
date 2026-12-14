"""Hàm vẽ mạng bằng matplotlib, dùng chung cho GUI và notebook. Mọi hàm vẽ lên một Axes có sẵn."""
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from domain.metrics import flow_vector

BASE_COLOR = "#C2CDD5"
NODE_COLOR = "#526472"
PATH_COLOR = "#E9A817"
FLOW_CMAP = LinearSegmentedColormap.from_list("cyan_amber", ["#16C7D9", "#72D9CF", "#FFC857", "#F07B36"])


def _segments(network):
    return [(network.nodes[e.u], network.nodes[e.v]) for e in network.edges]


def _clean(ax, title):
    ax.set_title(title, fontsize=9)
    ax.title.set_color("#17212B")
    for spine in ax.spines.values():
        spine.set_color("#C2CDD5")
    ax.tick_params(colors="#536472")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])


def draw_network(ax, network, title="", labels=False):
    ax.add_collection(LineCollection(_segments(network), colors=BASE_COLOR, linewidths=0.8, zorder=1))
    xy = np.array(list(network.nodes.values()))
    ax.scatter(xy[:, 0], xy[:, 1], s=13, c=NODE_COLOR, edgecolors="#FFFFFF", linewidths=0.5, zorder=2)
    if labels:
        for n, (x, y) in network.nodes.items():
            ax.annotate(str(n), (x, y), fontsize=7, color="#263541", xytext=(3, 3), textcoords="offset points")
    ax.autoscale()
    _clean(ax, title)


def draw_flows(ax, network, edge_flows, title="", vmax=1.5, labels=False):
    """Màu cạnh theo x_e / c_e (xanh: vắng, đỏ: quá tải); độ dày theo lưu lượng."""
    x = flow_vector(network, edge_flows)
    ratio = x / network.capacity
    widths = 0.6 + 4.0 * x / x.max() if x.max() > 0 else np.full(len(x), 0.6)
    lines = LineCollection(_segments(network), array=ratio, cmap=FLOW_CMAP, linewidths=widths, zorder=1)
    lines.set_clim(0, vmax)
    ax.add_collection(lines)
    xy = np.array(list(network.nodes.values()))
    ax.scatter(xy[:, 0], xy[:, 1], s=11, c=NODE_COLOR, edgecolors="#FFFFFF", linewidths=0.5, zorder=2)
    if labels:
        for n, (px, py) in network.nodes.items():
            ax.annotate(str(n), (px, py), fontsize=7, color="#263541", xytext=(3, 3), textcoords="offset points")
    ax.autoscale()
    _clean(ax, title)
    return lines


def draw_search(ax, network, result, upto=None, title=""):
    """Tô các nút A* đã mở rộng theo thứ tự (nhạt: mở trước, đậm: mở sau); vẽ đường đi khi đã xong."""
    draw_network(ax, network)
    order = result.expanded_order if upto is None else result.expanded_order[:upto]
    if order:
        xy = np.array([network.nodes[n] for n in order])
        ax.scatter(xy[:, 0], xy[:, 1], s=28, c=np.arange(len(order)), cmap=FLOW_CMAP,
                   vmin=-0.3 * len(result.expanded_order), vmax=len(result.expanded_order), zorder=3)
    done = upto is None or upto >= len(result.expanded_order)
    if done and result.path:
        xy = np.array([network.nodes[n] for n in result.path])
        ax.plot(xy[:, 0], xy[:, 1], color=PATH_COLOR, linewidth=2.5, zorder=4)
    for node, marker in ((result.expanded_order[:1], "o"), (result.path[-1:] if result.path else [], "*")):
        if node:
            x, y = network.nodes[node[0]]
            ax.scatter([x], [y], s=120, marker=marker, c=PATH_COLOR, edgecolors="#FFFFFF", zorder=5)
    ax.autoscale()
    _clean(ax, f"{title}\n{len(order)} nút mở rộng")
