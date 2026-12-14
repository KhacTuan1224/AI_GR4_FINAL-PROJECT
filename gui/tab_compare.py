"""Tab So sánh: chạy A* và EHO trên cùng kịch bản, bảng chỉ số, xuất CSV / JSON / PNG."""
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from algorithms.astar import incremental_assignment
from algorithms.eho.defaults import DEFAULT_CONFIG, DEFAULT_K, DEFAULT_VARIANT
from gui.plotting import draw_flows
from gui.tab_astar import HEURISTIC_LABELS
from gui.tab_eho import VARIANT_LABELS, solve_eho
from gui.workers import start_task

COLUMNS = ["Thuật toán", "TSTT", "So với A* (%)", "Mục tiêu (có phạt)", "Unmet", "Vượt sức chứa",
           "max x/c", "Thời gian (s)", "Khối lượng tính"]


def summary_rows(results):
    """Một dòng chỉ số cho mỗi kết quả; mọi TSTT đều chấm bằng evaluate() dùng chung."""
    reference = results["A*"].metrics.tstt
    rows = []
    for name, r in results.items():
        m = r.metrics
        work = (f"{r.stats['searches']:,} lần gọi A*" if "searches" in r.stats
                else f"{r.stats['evaluations']:,} lần đánh giá")
        rows.append({"Thuật toán": name, "TSTT": m.tstt, "So với A* (%)": 100 * (m.tstt / reference - 1),
                     "Mục tiêu (có phạt)": m.objective, "Unmet": m.unmet, "Vượt sức chứa": m.violation,
                     "max x/c": m.max_ratio, "Thời gian (s)": r.runtime, "Khối lượng tính": work})
    return rows


def export_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def result_to_dict(result):
    stats = {k: v for k, v in result.stats.items() if k != "expansions"}
    return {"algorithm": result.algorithm, "network": result.network, "params": result.params,
            "metrics": asdict(result.metrics), "runtime_s": result.runtime, "stats": stats,
            "edge_flows": [[u, v, x] for (u, v), x in result.edge_flows.items()],
            "path_flows": [[{"path": list(p), "flow": f} for p, f in used.items()] for used in result.path_flows],
            "history": result.history}


def export_json(path, case_label, results):
    payload = {"case": case_label, "results": {name: result_to_dict(r) for name, r in results.items()}}
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class CompareTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.task = None
        self.results = {}
        layout = QHBoxLayout(self)
        layout.addWidget(self._build_controls(), 0)
        layout.addWidget(self._build_views(), 1)
        state.case_changed.connect(self._on_case_changed)

    def _build_controls(self):
        panel = QWidget()
        panel.setFixedWidth(300)
        column = QVBoxLayout(panel)

        astar_box = QGroupBox("A* (phân luồng tăng dần, SO)")
        form = QFormLayout(astar_box)
        self.heuristic_box = QComboBox()
        for code, label in HEURISTIC_LABELS.items():
            self.heuristic_box.addItem(label, code)
        self.heuristic_box.setCurrentIndex(1)
        self.packets = QSpinBox(minimum=1, maximum=200, value=20)
        form.addRow("Heuristic", self.heuristic_box)
        form.addRow("Số gói N", self.packets)

        eho_box = QGroupBox("EHO (tham số mặc định C08)")
        form = QFormLayout(eho_box)
        self.variant_box = QComboBox()
        for code, label in VARIANT_LABELS.items():
            self.variant_box.addItem(label, code)
        self.variant_box.setCurrentText(VARIANT_LABELS[DEFAULT_VARIANT])
        self.budget = QSpinBox(minimum=100, maximum=1_000_000, singleStep=1000, value=DEFAULT_CONFIG.max_evaluations)
        self.seed = QSpinBox(minimum=0, maximum=10_000, value=DEFAULT_CONFIG.seed)
        form.addRow("Biến thể", self.variant_box)
        form.addRow("Ngân sách đánh giá", self.budget)
        form.addRow("Seed", self.seed)

        self.run_button = QPushButton("Chạy cả hai", clicked=self.run)
        export_box = QGroupBox("Xuất kết quả")
        row = QHBoxLayout(export_box)
        self.export_buttons = [QPushButton(text, clicked=handler, enabled=False) for text, handler in
                               (("CSV", self.save_csv), ("JSON", self.save_json), ("PNG", self.save_png))]
        for button in self.export_buttons:
            row.addWidget(button)
        self.status = QLabel(wordWrap=True)
        for widget in (astar_box, eho_box, self.run_button, export_box, self.status):
            column.addWidget(widget)
        column.addStretch()
        return panel

    def _build_views(self):
        splitter = QSplitter(Qt.Vertical)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.figure = Figure(figsize=(12, 5), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        splitter.addWidget(self.table)
        splitter.addWidget(self.canvas)
        splitter.setSizes([140, 620])
        return splitter

    def _on_case_changed(self):
        self.results = {}
        self.table.setRowCount(0)
        self.figure.clear()
        self.canvas.draw_idle()
        for button in self.export_buttons:
            button.setEnabled(False)
        self.status.setText(self.state.label)

    def run(self):
        s = self.state
        heuristic, packets = self.heuristic_box.currentData(), self.packets.value()
        variant = self.variant_box.currentData()
        config = replace(DEFAULT_CONFIG, max_generations=1_000_000, max_evaluations=self.budget.value(),
                         seed=self.seed.value())

        def job(report):
            astar_result = incremental_assignment(s.network, s.demand, packets, "SO", heuristic,
                                                  hard_capacity=s.hard_capacity)
            eho_result, _, history = solve_eho(s.network, s.demand, config, variant, DEFAULT_K, astar_result)
            return {"A*": astar_result, f"EHO {variant}": eho_result}, history

        self.run_button.setEnabled(False)
        self.status.setText("Đang chạy A* rồi EHO…")
        start_task(self, job, self._done, on_failed=self._failed)

    def _done(self, output):
        self.results, history = output
        self.run_button.setEnabled(True)
        for button in self.export_buttons:
            button.setEnabled(True)
        for name, result in self.results.items():
            self.state.set_result("EHO" if name.startswith("EHO") else name, result)
        self._fill_table(summary_rows(self.results))
        self._draw(history)
        self.status.setText(f"Xong: {self.state.label}")

    def _failed(self, message):
        self.run_button.setEnabled(True)
        self.status.setText(f"Lỗi: {message}")

    def _fill_table(self, rows):
        self.table.setRowCount(0)
        for values in rows:
            row = self.table.rowCount()
            self.table.insertRow(row)
            for col, key in enumerate(COLUMNS):
                value = values[key]
                text = f"{value:+.2f}" if key == "So với A* (%)" else f"{value:,.3f}" if isinstance(value, float) else str(value)
                self.table.setItem(row, col, QTableWidgetItem(text))

    def _draw(self, history):
        network = self.state.network
        self.figure.clear()
        axes = self.figure.subplots(1, 3)
        lines = None
        for ax, (name, r) in zip(axes, self.results.items()):
            lines = draw_flows(ax, network, r.edge_flows, title=f"{name}\nTSTT = {r.metrics.tstt:,.1f}",
                               labels=network.n_nodes <= 40)
        self.figure.colorbar(lines, ax=list(axes[:2]), label="mức tải x / c", shrink=0.6)
        axes[2].plot([h.evaluations for h in history], [h.best for h in history], label="EHO: tốt nhất")
        axes[2].axhline(self.results["A*"].metrics.tstt, color="#FFC857", linestyle="--", label="A*")
        axes[2].set(title="Hội tụ của EHO so với A*", xlabel="số lần đánh giá", ylabel="TSTT")
        axes[2].set_ylim(min(h.best for h in history) * 0.98, self.results["A*"].metrics.tstt * 1.15)
        axes[2].grid(alpha=0.3)
        axes[2].legend()
        self.canvas.draw_idle()

    def _ask_path(self, suffix, pattern):
        path, _ = QFileDialog.getSaveFileName(self, "Lưu kết quả", f"so_sanh{suffix}", pattern)
        return path

    def save_csv(self, path=None):
        path = path or self._ask_path(".csv", "CSV (*.csv)")
        if path:
            export_csv(path, summary_rows(self.results))

    def save_json(self, path=None):
        path = path or self._ask_path(".json", "JSON (*.json)")
        if path:
            export_json(path, self.state.label, self.results)

    def save_png(self, path=None):
        path = path or self._ask_path(".png", "PNG (*.png)")
        if path:
            self.figure.savefig(path, dpi=150)
