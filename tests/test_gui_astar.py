"""Kiểm thử giao diện (D01–D04, A10) ở chế độ không màn hình. Bỏ qua nếu chưa cài PySide6."""
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def finish(app, tab):
    tab.task.wait()
    app.processEvents()


@unittest.skipUnless(find_spec("PySide6"), "chưa cài PySide6")
class TestMainWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        from gui.app import MainWindow
        cls.app = QApplication.instance() or QApplication([])
        cls.window = MainWindow()

    def use(self, network, scenario=2, top_k=0):
        data = self.window.data_tab
        data.use_file.setChecked(True)
        data.network_box.setCurrentText(network)
        data.scenario_box.setCurrentIndex(scenario)
        data.top_k.setValue(top_k)
        data.apply()

    def test_window_has_four_tabs_and_default_case(self):
        titles = [self.window.tabs.tabText(i) for i in range(self.window.tabs.count())]
        self.assertEqual(titles, ["Dữ liệu", "A*", "EHO", "So sánh"])
        self.assertIsNotNone(self.window.state.network)

    def test_data_tab_generates_network_and_closes_edges(self):
        data = self.window.data_tab
        data.use_generator.setChecked(True)
        data.kind_box.setCurrentIndex(1)
        data.size.setValue(40)
        data.scenario_box.setCurrentIndex(3)
        data.apply()
        state = self.window.state
        self.assertEqual(state.network.n_nodes, 40)
        self.assertEqual(state.base_network.n_edges - state.network.n_edges, data.n_closed.value())
        self.assertEqual(data.od_table.rowCount(), len(state.demand))

    def test_astar_tab_runs_in_thread_and_shares_result(self):
        self.use("braess")
        tab = self.window.astar_tab
        tab.run_assignment()
        finish(self.app, tab)
        self.assertIn("A*", self.window.state.results)
        self.assertEqual(tab.table.rowCount() > 0, True)
        tab.compare_heuristics()
        finish(self.app, tab)
        tab.start_animation()
        tab.timer.stop()
        for _ in range(50):
            tab._next_frame()
        self.assertTrue(all(found.found for _, found in tab.searches))

    def test_eho_tab_reports_progress_and_can_stop(self):
        self.use("grid_5x5")
        tab = self.window.eho_tab
        tab.budget.setValue(2000)
        tab.run()
        finish(self.app, tab)
        self.assertIn("EHO", self.window.state.results)
        self.assertGreater(len(tab.records), 1)
        tab.budget.setValue(1_000_000)
        tab.run()
        tab.stop()
        finish(self.app, tab)
        self.assertIn("callback", tab.status.text())

    def test_compare_tab_exports(self):
        self.use("braess")
        tab = self.window.compare_tab
        tab.budget.setValue(1000)
        tab.run()
        finish(self.app, tab)
        self.assertEqual(tab.table.rowCount(), 2)
        with tempfile.TemporaryDirectory() as folder:
            tab.save_csv(f"{folder}/r.csv")
            tab.save_json(f"{folder}/r.json")
            tab.save_png(f"{folder}/r.png")
            payload = json.loads(Path(f"{folder}/r.json").read_text(encoding="utf-8"))
            self.assertEqual(set(payload["results"]), {"A*", "EHO V4"})
            self.assertIn("TSTT", Path(f"{folder}/r.csv").read_text(encoding="utf-8-sig"))
            self.assertGreater(Path(f"{folder}/r.png").stat().st_size, 10_000)

    def test_hard_capacity_scenario(self):
        self.use("grid_5x5", scenario=5)
        self.assertTrue(self.window.state.hard_capacity)
        tab = self.window.compare_tab
        tab.budget.setValue(1000)
        tab.run()
        finish(self.app, tab)
        self.assertEqual(self.window.state.results["A*"].metrics.violation, 0.0)


if __name__ == "__main__":
    unittest.main()
