"""Cửa sổ chính: 4 tab Dữ liệu, A*, EHO, So sánh dùng chung một AppState."""
import sys

from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget

from gui.state import AppState
from gui.tab_astar import AStarTab
from gui.tab_compare import CompareTab
from gui.tab_data import DataTab
from gui.tab_eho import EHOTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Phân luồng giao thông bằng A* và EHO")
        self.state = AppState()
        self.data_tab = DataTab(self.state)
        self.astar_tab = AStarTab(self.state)
        self.eho_tab = EHOTab(self.state)
        self.compare_tab = CompareTab(self.state)

        self.tabs = QTabWidget()
        for widget, title in ((self.data_tab, "Dữ liệu"), (self.astar_tab, "A*"),
                              (self.eho_tab, "EHO"), (self.compare_tab, "So sánh")):
            self.tabs.addTab(widget, title)
        self.setCentralWidget(self.tabs)
        self.state.case_changed.connect(lambda: self.statusBar().showMessage(self.state.label))
        self.data_tab.apply()

    def closeEvent(self, event):
        for tab in (self.astar_tab, self.eho_tab, self.compare_tab):
            if tab.task is not None and tab.task.isRunning():
                tab.task.stop()
                tab.task.wait()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.resize(1450, 860)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
