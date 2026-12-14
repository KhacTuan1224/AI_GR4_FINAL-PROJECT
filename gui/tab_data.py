"""Tab Dữ liệu: chọn mạng có sẵn hoặc sinh mạng mới, chọn kịch bản K1-K6, vẽ bản đồ tô màu theo x_e / c_e."""
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QRadioButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from PySide6.QtCore import Qt

from data.generators import grid, random_geometric
from data.loader import list_networks, read_network, write_network
from data.scenarios import SCENARIOS, make_scenario
from gui.plotting import draw_flows, draw_network

SCENARIO_LABELS = {"K1": "K1 - 1 cặp OD, nhu cầu thấp", "K2": "K2 - 1 cặp OD, nhu cầu cao",
                   "K3": "K3 - nhiều cặp OD", "K4": "K4 - sự cố đóng cạnh",
                   "K5": "K5 - giờ cao điểm", "K6": "K6 - sức chứa cứng"}
NO_FLOW = "Không (chỉ vẽ mạng)"


class DataTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        layout = QHBoxLayout(self)
        layout.addWidget(self._build_controls(), 0)
        layout.addWidget(self._build_views(), 1)
        state.result_changed.connect(self._refresh_flow_choices)

    def _build_controls(self):
        panel = QWidget()
        panel.setFixedWidth(310)
        column = QVBoxLayout(panel)

        source = QGroupBox("Nguồn dữ liệu")
        form = QFormLayout(source)
        self.use_file = QRadioButton("Mạng có sẵn", checked=True)
        self.use_generator = QRadioButton("Sinh mạng mới")
        self.network_box = QComboBox()
        self.network_box.addItems(list_networks())
        self.network_box.setCurrentText("siouxfalls")
        self.kind_box = QComboBox()
        self.kind_box.addItems(["Lưới ô vuông", "Đồ thị ngẫu nhiên"])
        self.size = QSpinBox(minimum=3, maximum=400, value=8, toolTip="Lưới: số hàng = số cột; ngẫu nhiên: số nút")
        self.n_od = QSpinBox(minimum=1, maximum=100, value=5)
        self.seed = QSpinBox(minimum=0, maximum=10_000, value=2026)
        form.addRow(self.use_file)
        form.addRow("Mạng", self.network_box)
        form.addRow(self.use_generator)
        form.addRow("Loại", self.kind_box)
        form.addRow("Kích thước", self.size)
        form.addRow("Số cặp OD", self.n_od)
        form.addRow("Seed", self.seed)

        scenario = QGroupBox("Kịch bản")
        form = QFormLayout(scenario)
        self.scenario_box = QComboBox()
        for code in SCENARIOS:
            self.scenario_box.addItem(SCENARIO_LABELS[code], code)
        self.scenario_box.setCurrentIndex(2)
        self.top_k = QSpinBox(minimum=0, maximum=600, value=30, specialValueText="tất cả")
        self.n_closed = QSpinBox(minimum=1, maximum=10, value=2)
        self.load = QDoubleSpinBox(minimum=0.1, maximum=5.0, singleStep=0.25, value=1.5)
        self.limit_ratio = QDoubleSpinBox(minimum=0.1, maximum=5.0, singleStep=0.1, value=1.0)
        form.addRow("Kịch bản", self.scenario_box)
        form.addRow("Số cặp OD lớn nhất", self.top_k)
        form.addRow("K4: số cạnh đóng", self.n_closed)
        form.addRow("K5: hệ số nhu cầu", self.load)
        form.addRow("K6: u = tỉ lệ × c", self.limit_ratio)

        show = QGroupBox("Tô màu cạnh theo x / c")
        form = QFormLayout(show)
        self.flow_box = QComboBox()
        self.flow_box.addItem(NO_FLOW)
        self.flow_box.currentIndexChanged.connect(self.redraw)
        form.addRow("Kết quả", self.flow_box)

        apply_button = QPushButton("Áp dụng", clicked=self.apply)
        save_button = QPushButton("Lưu mạng ra data/networks", clicked=self.save)
        self.info = QLabel(wordWrap=True)
        for widget in (source, scenario, apply_button, save_button, show, self.info):
            column.addWidget(widget)
        column.addStretch()
        return panel

    def _build_views(self):
        splitter = QSplitter(Qt.Vertical)
        self.figure = Figure(figsize=(8, 6), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.od_table = QTableWidget(0, 3)
        self.od_table.setHorizontalHeaderLabels(["Điểm đi", "Điểm đến", "Nhu cầu (xe/giờ)"])
        self.od_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        splitter.addWidget(self.canvas)
        splitter.addWidget(self.od_table)
        splitter.setSizes([600, 160])
        return splitter

    def load_base(self):
        if self.use_file.isChecked():
            return read_network(self.network_box.currentText())
        n, n_od, seed = self.size.value(), self.n_od.value(), self.seed.value()
        if self.kind_box.currentIndex() == 0:
            return grid(n, n, n_od=n_od, seed=seed)
        return random_geometric(n, n_od=n_od, seed=seed)

    def apply(self):
        base, demand = self.load_base()
        code = self.scenario_box.currentData()
        network, demand = make_scenario(code, base, demand, top_k=self.top_k.value() or None,
                                        n_closed=self.n_closed.value(), load=self.load.value(),
                                        limit_ratio=self.limit_ratio.value(), seed=self.seed.value())
        self.state.set_case(base, network, demand, code, f"{base.name} | {SCENARIO_LABELS[code]}")
        self._refresh_flow_choices()
        self._fill_od_table()
        self.info.setText(f"{network.n_nodes} nút, {network.n_edges} cạnh, {len(demand)} cặp OD, "
                          f"tổng nhu cầu {demand.total:,.0f} xe/giờ")

    def save(self):
        base, demand = self.load_base()
        folder = write_network(base.name, base, demand)
        self.network_box.clear()
        self.network_box.addItems(list_networks())
        self.network_box.setCurrentText(base.name)
        self.info.setText(f"Đã lưu: {folder}")

    def _refresh_flow_choices(self, *_):
        current = self.flow_box.currentText()
        self.flow_box.blockSignals(True)
        self.flow_box.clear()
        self.flow_box.addItems([NO_FLOW, *self.state.results])
        self.flow_box.setCurrentText(current if current in self.state.results else NO_FLOW)
        self.flow_box.blockSignals(False)
        self.redraw()

    def _fill_od_table(self):
        self.od_table.setRowCount(0)
        for (o, d), q in self.state.demand:
            row = self.od_table.rowCount()
            self.od_table.insertRow(row)
            for col, value in enumerate((o, d, f"{q:,.1f}")):
                self.od_table.setItem(row, col, QTableWidgetItem(str(value)))

    def redraw(self):
        network = self.state.network
        if network is None:
            return
        self.figure.clear()
        ax = self.figure.add_subplot()
        result = self.state.results.get(self.flow_box.currentText())
        title = self.state.label if result is None else f"{self.flow_box.currentText()}: TSTT = {result.metrics.tstt:,.1f}"
        labels = network.n_nodes <= 40
        if result is None:
            draw_network(ax, network, title=title, labels=labels)
        else:
            lines = draw_flows(ax, network, result.edge_flows, title=title, labels=labels)
            self.figure.colorbar(lines, ax=ax, label="mức tải x / c", shrink=0.7)
        closed = set(self.state.base_network.edge_keys) - set(network.edge_keys)
        if closed:
            segments = [(network.nodes[u], network.nodes[v]) for u, v in closed]
            ax.add_collection(LineCollection(segments, colors="#FFC857", linewidths=2, linestyles="--", zorder=3))
        self.canvas.draw_idle()
