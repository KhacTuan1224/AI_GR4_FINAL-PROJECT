"""Cửa sổ chính: 4 tab Dữ liệu, A*, EHO, So sánh dùng chung một AppState."""
import sys

from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget
import matplotlib

from gui.state import AppState
from gui.tab_astar import AStarTab
from gui.tab_compare import CompareTab
from gui.tab_data import DataTab
from gui.tab_eho import EHOTab


APP_STYLE = """
QWidget { background: #FFFFFF; color: #17212B; font-size: 10pt; }
QMainWindow { background: #FFFFFF; }
QTabWidget::pane { border: 1px solid #D6E0E7; background: #FFFFFF; }
QTabBar::tab { background: #F2F6F8; color: #536472; padding: 9px 18px; border: 1px solid #D6E0E7; border-bottom: 0; }
QTabBar::tab:selected { background: #FFFFFF; color: #07899A; border-top: 2px solid #13BFD0; }
QTabBar::tab:hover { color: #07899A; }
QGroupBox { background: #FFFFFF; border: 1px solid #D4DEE5; border-radius: 7px; margin-top: 13px; padding: 12px 8px 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: #07899A; }
QLabel { background: transparent; color: #263541; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { background: #FFFFFF; color: #17212B; border: 1px solid #C8D4DC; border-radius: 5px; padding: 5px 7px; selection-background-color: #13BFD0; }
QComboBox QAbstractItemView { background: #FFFFFF; color: #17212B; selection-background-color: #C9F3F6; }
QPushButton { background: #F4F8FA; color: #17212B; border: 1px solid #C8D4DC; border-radius: 5px; padding: 7px 10px; }
QPushButton:hover { background: #E5F8FA; border-color: #13BFD0; }
QPushButton:pressed { background: #BDEFF3; }
QPushButton:disabled { color: #91A0AA; background: #F3F6F8; }
QRadioButton { background: transparent; spacing: 7px; }
QRadioButton::indicator { width: 14px; height: 14px; }
QRadioButton::indicator:checked { background: #52D6E8; border: 2px solid #52D6E8; border-radius: 7px; }
QTableWidget { background: #FFFFFF; alternate-background-color: #F5F8FA; color: #17212B; gridline-color: #DCE4E9; border: 1px solid #D6E0E7; }
QHeaderView::section { background: #F1F5F7; color: #A76D00; padding: 7px; border: 1px solid #D6E0E7; }
QTableWidget QTableCornerButton::section { background: #F1F5F7; }
QScrollBar:vertical { background: #F4F7F9; width: 12px; }
QScrollBar::handle:vertical { background: #C1D0D8; min-height: 24px; border-radius: 5px; }
QStatusBar { background: #F4F7F9; color: #536472; border-top: 1px solid #D6E0E7; }
QSlider::groove:horizontal { height: 4px; background: #D6E0E7; }
QSlider::handle:horizontal { background: #13BFD0; width: 14px; margin: -5px 0; border-radius: 7px; }
"""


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
    matplotlib.rcParams.update({
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#B9C7D0", "axes.labelcolor": "#263541",
        "text.color": "#17212B", "xtick.color": "#536472", "ytick.color": "#536472",
        "grid.color": "#E1E8ED", "savefig.facecolor": "#FFFFFF",
    })
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLE)
    window = MainWindow()
    window.resize(1450, 860)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
