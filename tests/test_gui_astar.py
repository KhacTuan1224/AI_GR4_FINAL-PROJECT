"""Kiểm thử tab A* ở chế độ không màn hình. Bỏ qua nếu chưa cài PySide6."""
import os
import unittest
from importlib.util import find_spec

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@unittest.skipUnless(find_spec("PySide6"), "chưa cài PySide6")
class TestAStarTab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        from gui.tab_astar import AStarTab
        cls.app = QApplication.instance() or QApplication([])
        cls.tab = AStarTab()

    def test_run_and_compare_fill_table(self):
        self.tab.network_box.setCurrentText("braess")
        rows = self.tab.table.rowCount()
        self.tab.run_assignment()
        self.tab.compare_heuristics()
        self.assertEqual(self.tab.table.rowCount(), rows + 5)
        self.assertIn("TSTT", self.tab.status.text())

    def test_animation_runs_to_the_end(self):
        self.tab.network_box.setCurrentText("grid_5x5")
        self.tab.start_animation()
        self.tab.timer.stop()
        longest = max(len(found.expanded_order) for _, found in self.tab.searches)
        for _ in range(longest):
            self.tab._next_frame()
        self.assertFalse(self.tab.timer.isActive())
        self.assertTrue(all(found.found for _, found in self.tab.searches))

    def test_hard_capacity_scenario(self):
        self.tab.network_box.setCurrentText("grid_5x5")
        self.tab.scenario_box.setCurrentIndex(5)
        self.tab.run_assignment()
        self.assertIn("unmet", self.tab.status.text())
        self.tab.scenario_box.setCurrentIndex(2)


if __name__ == "__main__":
    unittest.main()
