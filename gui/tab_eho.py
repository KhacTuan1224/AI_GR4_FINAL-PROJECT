"""Tab EHO: nhập tham số, chạy trong QThread, đường hội tụ cập nhật trực tiếp, bản đồ luồng khi xong."""
from time import perf_counter

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QSpinBox,
    QVBoxLayout, QWidget,
)

from algorithms.astar import incremental_assignment
from algorithms.eho.config import EHOConfig
from algorithms.eho.defaults import DEFAULT_CONFIG, DEFAULT_K, DEFAULT_VARIANT
from algorithms.eho.problem import build_problem, to_run_result
from algorithms.eho.variants import run_variant
from gui.plotting import draw_flows
from gui.workers import start_task

VARIANT_LABELS = {"V0": "V0 - đúng sách", "V1": "V1 - + elitism", "V2": "V2 - + opposition",
                  "V3": "V3 - + matriarch có hướng", "V4": "V4 - + khởi tạo từ A*"}
REDRAW_SECONDS = 0.2


def solve_eho(network, demand, config, variant, k, astar_result=None, report=None):
    """Dựng bài toán (K đường Yen ∪ đường A*) rồi chạy EHO. Trả về (RunResult EHO, RunResult A*, lịch sử)."""
    astar_result = astar_result or incremental_assignment(network, demand, 20, "SO")
    problem = build_problem(network, demand, k, astar_result)
    result, _ = run_variant(problem.objective, problem.codec, config, variant, astar_result.path_flows, report)
    run = to_run_result(problem, result, variant, {"K": k, "alpha": config.alpha, "beta": config.beta,
                                                   "n_clans": config.n_clans, "seed": config.seed})
    return run, astar_result, result.history


class EHOTab(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.task = None
        self.records = []
        self.last_draw = 0.0
        layout = QHBoxLayout(self)
        layout.addWidget(self._build_controls(), 0)
        self.figure = Figure(figsize=(10, 6), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(self.canvas, 1)
        state.case_changed.connect(self._on_case_changed)

    def _build_controls(self):
        panel = QWidget()
        panel.setFixedWidth(300)
        column = QVBoxLayout(panel)
        d = DEFAULT_CONFIG

        box = QGroupBox("Tham số EHO (mặc định theo E4-E5)")
        form = QFormLayout(box)
        self.variant_box = QComboBox()
        for code, label in VARIANT_LABELS.items():
            self.variant_box.addItem(label, code)
        self.variant_box.setCurrentText(VARIANT_LABELS[DEFAULT_VARIANT])
        self.alpha = QDoubleSpinBox(minimum=0.0, maximum=1.0, singleStep=0.05, value=d.alpha)
        self.beta = QDoubleSpinBox(minimum=0.0, maximum=1.0, singleStep=0.05, value=d.beta)
        self.n_clans = QSpinBox(minimum=1, maximum=50, value=d.n_clans)
        self.per_clan = QSpinBox(minimum=2, maximum=100, value=d.elephants_per_clan)
        self.n_separated = QSpinBox(minimum=1, maximum=50, value=d.n_separated)
        self.n_kel = QSpinBox(minimum=0, maximum=50, value=d.n_kel)
        self.k_paths = QSpinBox(minimum=1, maximum=20, value=DEFAULT_K)
        self.budget = QSpinBox(minimum=100, maximum=1_000_000, singleStep=1000, value=d.max_evaluations)
        self.seed = QSpinBox(minimum=0, maximum=10_000, value=d.seed)
        for label, widget in (("Biến thể", self.variant_box), ("α", self.alpha), ("β", self.beta),
                              ("Số clan", self.n_clans), ("Voi mỗi clan", self.per_clan),
                              ("Voi tách mỗi clan", self.n_separated), ("nKEL (elitism)", self.n_kel),
                              ("K đường Yen", self.k_paths), ("Ngân sách đánh giá", self.budget),
                              ("Seed", self.seed)):
            form.addRow(label, widget)

        self.run_button = QPushButton("Chạy EHO", clicked=self.run)
        self.stop_button = QPushButton("Dừng", clicked=self.stop, enabled=False)
        self.status = QLabel(wordWrap=True)
        for widget in (box, self.run_button, self.stop_button, self.status):
            column.addWidget(widget)
        column.addStretch()
        return panel

    def config(self):
        return EHOConfig(alpha=self.alpha.value(), beta=self.beta.value(), n_clans=self.n_clans.value(),
                         elephants_per_clan=self.per_clan.value(), n_separated=self.n_separated.value(),
                         n_kel=self.n_kel.value(), seed=self.seed.value(), max_generations=1_000_000,
                         max_evaluations=self.budget.value())

    def _on_case_changed(self):
        self.figure.clear()
        self.canvas.draw_idle()
        self.status.setText(self.state.label)

    def run(self):
        try:
            config = self.config()
        except ValueError as error:
            self.status.setText(f"Tham số không hợp lệ: {error}")
            return
        s = self.state
        variant, k, astar_result = self.variant_box.currentData(), self.k_paths.value(), s.results.get("A*")
        self.records = []
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status.setText("Đang chạy…")
        job = lambda report: solve_eho(s.network, s.demand, config, variant, k, astar_result, report)
        start_task(self, job, self._done, self._progress, self._failed)

    def stop(self):
        if self.task is not None:
            self.task.stop()

    def _progress(self, record):
        self.records.append(record)
        if perf_counter() - self.last_draw >= REDRAW_SECONDS:
            self.last_draw = perf_counter()
            self._draw(None)

    def _done(self, output):
        run, astar_result, history = output
        self.records = history
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        if "A*" not in self.state.results:
            self.state.set_result("A*", astar_result)
        self.state.set_result("EHO", run)
        self._draw(run)
        gap = 100 * (run.metrics.tstt / astar_result.metrics.tstt - 1)
        self.status.setText(f"{run.algorithm}: TSTT = {run.metrics.tstt:,.2f} ({gap:+.2f} % so với A*) | "
                            f"{run.stats['evaluations']:,} lần đánh giá | {run.runtime:.2f} s | "
                            f"dừng vì {run.stats['stop_reason']}")

    def _failed(self, message):
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status.setText(f"Lỗi: {message}")

    def _draw(self, run):
        self.figure.clear()
        grid = self.figure.add_gridspec(1, 2)
        curve = self.figure.add_subplot(grid[0, 0])
        if self.records:
            evaluations = [r.evaluations for r in self.records]
            curve.plot(evaluations, [r.best for r in self.records], label="tốt nhất đến lúc đó")
            curve.plot(evaluations, [r.mean for r in self.records], alpha=0.5, label="trung bình quần thể")
        astar_result = self.state.results.get("A*")
        if astar_result is not None:
            curve.axhline(astar_result.metrics.tstt, color="#FFC857", linestyle="--", label="A*")
        curve.set(title="Đường hội tụ", xlabel="số lần đánh giá", ylabel="TSTT")
        if self.records:
            best = self.records[-1].best
            top = max(astar_result.metrics.tstt, best) * 1.15 if astar_result else best * 1.5
            curve.set_ylim(best * 0.98, top)
        curve.grid(alpha=0.3)
        curve.legend(loc="upper right")
        if run is not None:
            flow_ax = self.figure.add_subplot(grid[0, 1])
            lines = draw_flows(flow_ax, self.state.network, run.edge_flows, title=f"{run.algorithm}\nTSTT = {run.metrics.tstt:,.1f}",
                               labels=self.state.network.n_nodes <= 40)
            self.figure.colorbar(lines, ax=flow_ax, label="mức tải x / c", shrink=0.6)
        self.canvas.draw_idle()
