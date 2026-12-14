"""Tab A*: chọn mạng, kịch bản, heuristic, w, N; chạy phân luồng; hoạt hình nút mở rộng h = 0 so với heuristic.

Chạy riêng: python -m gui.tab_astar   (TV4 nhúng AStarTab vào cửa sổ chính).
"""
import sys

import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QMainWindow, QPushButton, QSlider, QSpinBox, QTableWidget, QTableWidgetItem,
    QTabWidget, QVBoxLayout, QWidget,
)

from algorithms.astar import astar, incremental_assignment, make_heuristic
from data.loader import list_networks, read_network
from data.scenarios import SCENARIOS, main_od, make_scenario
from gui.plotting import draw_flows, draw_search

HEURISTIC_LABELS = {"zero": "h = 0 (Dijkstra)", "euclid": "Euclid × ρ",
                    "manhattan": "Manhattan × ρ", "alt": "ALT (landmark)"}
SCENARIO_LABELS = {"K1": "K1 - 1 cặp OD, nhu cầu thấp", "K2": "K2 - 1 cặp OD, nhu cầu cao",
                   "K3": "K3 - nhiều cặp OD", "K4": "K4 - sự cố đóng 2 cạnh",
                   "K5": "K5 - giờ cao điểm (× 1,5)", "K6": "K6 - sức chứa cứng"}
TABLE_COLUMNS = ["Mạng", "Cấu hình", "TSTT", "Unmet", "max x/c", "Lần gọi A*", "Nút mở rộng", "Thời gian (s)"]


matplotlib.rcParams.update({"font.size": 8})


class AStarTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.network = self.demand = None
        self.searches = []
        self.frame = 0
        self.timer = QTimer(self, interval=60, timeout=self._next_frame)

        layout = QHBoxLayout(self)
        layout.addWidget(self._build_controls(), 0)
        layout.addWidget(self._build_views(), 1)
        self._load_case()

    # ---------- giao diện ----------

    def _build_controls(self):
        panel = QWidget()
        panel.setFixedWidth(300)
        column = QVBoxLayout(panel)

        data_box = QGroupBox("Dữ liệu")
        form = QFormLayout(data_box)
        self.network_box = QComboBox()
        self.network_box.addItems(list_networks())
        self.scenario_box = QComboBox()
        for code in SCENARIOS:
            self.scenario_box.addItem(SCENARIO_LABELS[code], code)
        self.scenario_box.setCurrentIndex(2)
        self.top_k = QSpinBox(minimum=0, maximum=600, specialValueText="tất cả")
        form.addRow("Mạng", self.network_box)
        form.addRow("Kịch bản", self.scenario_box)
        form.addRow("Số cặp OD lớn nhất", self.top_k)
        for widget in (self.network_box, self.scenario_box):
            widget.currentIndexChanged.connect(self._load_case)
        self.top_k.valueChanged.connect(self._load_case)

        param_box = QGroupBox("Tham số A*")
        form = QFormLayout(param_box)
        self.heuristic_box = QComboBox()
        for code, label in HEURISTIC_LABELS.items():
            self.heuristic_box.addItem(label, code)
        self.heuristic_box.setCurrentIndex(1)
        self.weight = QDoubleSpinBox(minimum=1.0, maximum=5.0, singleStep=0.1, value=1.0)
        self.packets = QSpinBox(minimum=1, maximum=200, value=20)
        self.cost_box = QComboBox()
        self.cost_box.addItem("SO - chi phí biên", "SO")
        self.cost_box.addItem("UE - thời gian đi", "UE")
        form.addRow("Heuristic", self.heuristic_box)
        form.addRow("Trọng số w", self.weight)
        form.addRow("Số gói N", self.packets)
        form.addRow("Chi phí", self.cost_box)
        run_button = QPushButton("Chạy phân luồng", clicked=self.run_assignment)
        compare_button = QPushButton("So sánh 4 heuristic", clicked=self.compare_heuristics)

        anim_box = QGroupBox("Hoạt hình A* (h = 0 so với heuristic đã chọn)")
        form = QFormLayout(anim_box)
        self.origin_box, self.target_box = QComboBox(), QComboBox()
        self.speed = QSlider(Qt.Horizontal, minimum=1, maximum=20, value=3)
        form.addRow("Điểm đi", self.origin_box)
        form.addRow("Điểm đến", self.target_box)
        form.addRow("Tốc độ", self.speed)
        anim_button = QPushButton("Phát hoạt hình", clicked=self.start_animation)

        self.status = QLabel(wordWrap=True)
        for widget in (data_box, param_box, run_button, compare_button, anim_box, anim_button, self.status):
            column.addWidget(widget)
        column.addStretch()
        return panel

    def _build_views(self):
        self.views = QTabWidget()
        self.flow_figure = Figure(figsize=(9, 6), layout="constrained")
        self.anim_figure = Figure(figsize=(9, 6), layout="constrained")
        self.flow_canvas = FigureCanvasQTAgg(self.flow_figure)
        self.anim_canvas = FigureCanvasQTAgg(self.anim_figure)
        self.table = QTableWidget(0, len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels(TABLE_COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.views.addTab(self.flow_canvas, "Bản đồ luồng")
        self.views.addTab(self.anim_canvas, "Hoạt hình A*")
        self.views.addTab(self.table, "Bảng kết quả")
        return self.views

    # ---------- xử lý ----------

    def _load_case(self):
        network, demand = read_network(self.network_box.currentText())
        self.network, self.demand = make_scenario(self.scenario_box.currentData(), network, demand,
                                                  top_k=self.top_k.value() or None)
        nodes = [str(n) for n in sorted(self.network.nodes)]
        origin, target = main_od(self.demand)
        for box, value in ((self.origin_box, origin), (self.target_box, target)):
            box.clear()
            box.addItems(nodes)
            box.setCurrentText(str(value))
        self.flow_figure.clear()
        draw_flows(self.flow_figure.add_subplot(), self.network, {}, title=str(self.network),
                   labels=self.network.n_nodes <= 30)
        self.flow_canvas.draw_idle()
        self.status.setText(f"{self.network.n_nodes} nút, {self.network.n_edges} cạnh, "
                            f"{len(self.demand)} cặp OD, tổng nhu cầu {self.demand.total:,.0f} xe/giờ")

    def _solve(self, heuristic):
        return incremental_assignment(self.network, self.demand, self.packets.value(),
                                      self.cost_box.currentData(), heuristic, self.weight.value(),
                                      hard_capacity=self.scenario_box.currentData() == "K6")

    def _busy(self, job):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            return job()
        finally:
            QApplication.restoreOverrideCursor()

    def run_assignment(self):
        heuristic = self.heuristic_box.currentData()
        result = self._busy(lambda: self._solve(heuristic))
        self._draw_result(result)
        self._add_rows([(self._label(heuristic), result)])
        self.views.setCurrentWidget(self.flow_canvas)

    def compare_heuristics(self):
        results = self._busy(lambda: [(self._label(h), self._solve(h)) for h in HEURISTIC_LABELS])
        self._add_rows(results)
        self.views.setCurrentWidget(self.table)

    def start_animation(self):
        origin, target = int(self.origin_box.currentText()), int(self.target_box.currentText())
        chosen = self.heuristic_box.currentData()
        self.searches = [
            (HEURISTIC_LABELS["zero"], astar(self.network, origin, target)),
            (f"{HEURISTIC_LABELS[chosen]}, w = {self.weight.value():g}",
             astar(self.network, origin, target, heuristic=make_heuristic(chosen, self.network),
                   weight=self.weight.value())),
        ]
        self.frame = 0
        self.views.setCurrentWidget(self.anim_canvas)
        self.timer.start()

    def _next_frame(self):
        self.frame += self.speed.value()
        longest = max(len(found.expanded_order) for _, found in self.searches)
        self.anim_figure.clear()
        for i, (title, found) in enumerate(self.searches, start=1):
            cost = f"\nchi phí {found.cost:.2f}" if found.found else "\nkhông có đường"
            draw_search(self.anim_figure.add_subplot(1, 2, i), self.network, found,
                        upto=self.frame, title=title + cost)
        self.anim_canvas.draw_idle()
        if self.frame >= longest:
            self.timer.stop()

    def _draw_result(self, result):
        self.flow_figure.clear()
        grid = self.flow_figure.add_gridspec(1, 3)
        flow_ax = self.flow_figure.add_subplot(grid[0, :2])
        lines = draw_flows(flow_ax, self.network, result.edge_flows,
                           title=f"TSTT = {result.metrics.tstt:,.1f}", labels=self.network.n_nodes <= 30)
        self.flow_figure.colorbar(lines, ax=flow_ax, label="mức tải x / c", shrink=0.6)
        history = self.flow_figure.add_subplot(grid[0, 2])
        history.plot(range(1, len(result.history) + 1), result.history, marker=".")
        history.set(title="TSTT tích lũy khi thêm từng vòng gói", xlabel="vòng")
        history.grid(alpha=0.3)
        self.flow_canvas.draw_idle()
        m = result.metrics
        self.status.setText(f"TSTT = {m.tstt:,.2f} | unmet = {m.unmet:,.2f} | max x/c = {m.max_ratio:.2f} | "
                            f"{result.stats['expanded']:,} nút mở rộng | {result.runtime:.3f} s")

    def _label(self, heuristic):
        return (f"{HEURISTIC_LABELS[heuristic]} | w = {self.weight.value():g} | "
                f"N = {self.packets.value()} | {self.cost_box.currentData()}")

    def _add_rows(self, labelled_results):
        for label, r in labelled_results:
            values = [r.network, label, f"{r.metrics.tstt:,.2f}", f"{r.metrics.unmet:,.2f}", f"{r.metrics.max_ratio:.3f}",
                      f"{r.stats['searches']:,}", f"{r.stats['expanded']:,}", f"{r.runtime:.3f}"]
            row = self.table.rowCount()
            self.table.insertRow(row)
            for col, text in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(text))


def main():
    app = QApplication(sys.argv)
    window = QMainWindow()
    window.setWindowTitle("A* - Phân luồng giao thông")
    window.setCentralWidget(AStarTab())
    window.resize(1400, 820)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
