"""Tab A*: chọn heuristic, w, N, SO/UE; chạy phân luồng; hoạt hình nút mở rộng h = 0 so với heuristic đã chọn.

Dữ liệu (mạng, kịch bản) lấy từ AppState do tab Dữ liệu cung cấp.
"""
import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QSlider, QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from algorithms.astar import astar, incremental_assignment, make_heuristic
from data.scenarios import main_od
from gui.plotting import draw_flows, draw_search
from gui.workers import start_task

matplotlib.rcParams.update({"font.size": 8})

HEURISTIC_LABELS = {"zero": "h = 0 (Dijkstra)", "euclid": "Euclid × ρ",
                    "manhattan": "Manhattan × ρ", "alt": "ALT (landmark)"}
TABLE_COLUMNS = ["Mạng", "Cấu hình", "TSTT", "Unmet", "max x/c", "Lần gọi A*", "Nút mở rộng", "Thời gian (s)"]


class AStarTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.task = None
        self.searches = []
        self.frame = 0
        self.timer = QTimer(self, interval=60, timeout=self._next_frame)

        layout = QHBoxLayout(self)
        layout.addWidget(self._build_controls(), 0)
        layout.addWidget(self._build_views(), 1)
        state.case_changed.connect(self._on_case_changed)
        if state.network is not None:
            self._on_case_changed()

    # ---------- giao diện ----------

    def _build_controls(self):
        panel = QWidget()
        panel.setFixedWidth(300)
        column = QVBoxLayout(panel)

        param_box = QGroupBox("Tham số A*")
        form = QFormLayout(param_box)
        self.heuristic_box = QComboBox()
        for code, label in HEURISTIC_LABELS.items():
            self.heuristic_box.addItem(label, code)
        self.heuristic_box.setCurrentIndex(1)
        self.weight = QDoubleSpinBox(minimum=1.0, maximum=5.0, singleStep=0.1, value=1.0)
        self.packets = QSpinBox(minimum=1, maximum=200, value=20)
        self.cost_box = QComboBox()
        self.cost_box.addItem("SO – chi phí biên", "SO")
        self.cost_box.addItem("UE – thời gian đi", "UE")
        form.addRow("Heuristic", self.heuristic_box)
        form.addRow("Trọng số w", self.weight)
        form.addRow("Số gói N", self.packets)
        form.addRow("Chi phí", self.cost_box)
        self.run_button = QPushButton("Chạy phân luồng", clicked=self.run_assignment)
        self.compare_button = QPushButton("So sánh 4 heuristic", clicked=self.compare_heuristics)

        anim_box = QGroupBox("Hoạt hình A* (h = 0 so với heuristic đã chọn)")
        form = QFormLayout(anim_box)
        self.origin_box, self.target_box = QComboBox(), QComboBox()
        self.speed = QSlider(Qt.Horizontal, minimum=1, maximum=20, value=3)
        form.addRow("Điểm đi", self.origin_box)
        form.addRow("Điểm đến", self.target_box)
        form.addRow("Tốc độ", self.speed)
        anim_button = QPushButton("Phát hoạt hình", clicked=self.start_animation)

        self.status = QLabel(wordWrap=True)
        for widget in (param_box, self.run_button, self.compare_button, anim_box, anim_button, self.status):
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

    def _on_case_changed(self):
        nodes = [str(n) for n in sorted(self.state.network.nodes)]
        origin, target = main_od(self.state.demand)
        for box, value in ((self.origin_box, origin), (self.target_box, target)):
            box.clear()
            box.addItems(nodes)
            box.setCurrentText(str(value))
        self.flow_figure.clear()
        self.flow_canvas.draw_idle()
        self.status.setText(self.state.label)

    def _solve(self, heuristic):
        s = self.state
        return incremental_assignment(s.network, s.demand, self.packets.value(), self.cost_box.currentData(),
                                      heuristic, self.weight.value(), hard_capacity=s.hard_capacity)

    def _set_busy(self, busy):
        self.run_button.setEnabled(not busy)
        self.compare_button.setEnabled(not busy)
        if busy:
            self.status.setText("Đang chạy…")

    def run_assignment(self):
        heuristic = self.heuristic_box.currentData()
        self._set_busy(True)
        start_task(self, lambda report: self._solve(heuristic), self._assignment_done, on_failed=self._failed)

    def compare_heuristics(self):
        self._set_busy(True)
        job = lambda report: [(self._label(h), self._solve(h)) for h in HEURISTIC_LABELS]
        start_task(self, job, self._comparison_done, on_failed=self._failed)

    def _assignment_done(self, result):
        self._set_busy(False)
        self.state.set_result("A*", result)
        self._draw_result(result)
        self._add_rows([(self._label(self.heuristic_box.currentData()), result)])
        self.views.setCurrentWidget(self.flow_canvas)

    def _comparison_done(self, results):
        self._set_busy(False)
        self._add_rows(results)
        self.status.setText("Đã so sánh 4 heuristic: xem Bảng kết quả.")
        self.views.setCurrentWidget(self.table)

    def _failed(self, message):
        self._set_busy(False)
        self.status.setText(f"Lỗi: {message}")

    def start_animation(self):
        network = self.state.network
        origin, target = int(self.origin_box.currentText()), int(self.target_box.currentText())
        chosen = self.heuristic_box.currentData()
        self.searches = [
            (HEURISTIC_LABELS["zero"], astar(network, origin, target)),
            (f"{HEURISTIC_LABELS[chosen]}, w = {self.weight.value():g}",
             astar(network, origin, target, heuristic=make_heuristic(chosen, network), weight=self.weight.value())),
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
            draw_search(self.anim_figure.add_subplot(1, 2, i), self.state.network, found,
                        upto=self.frame, title=title + cost)
        self.anim_canvas.draw_idle()
        if self.frame >= longest:
            self.timer.stop()

    def _draw_result(self, result):
        network = self.state.network
        self.flow_figure.clear()
        grid = self.flow_figure.add_gridspec(1, 3)
        flow_ax = self.flow_figure.add_subplot(grid[0, :2])
        lines = draw_flows(flow_ax, network, result.edge_flows, title=f"TSTT = {result.metrics.tstt:,.1f}",
                           labels=network.n_nodes <= 40)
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
