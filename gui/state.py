"""Trạng thái dùng chung giữa các tab: mạng, nhu cầu, kịch bản đang chọn và kết quả mới nhất."""
from PySide6.QtCore import QObject, Signal


class AppState(QObject):
    case_changed = Signal()
    result_changed = Signal(str)

    def __init__(self):
        super().__init__()
        self.base_network = self.network = self.demand = None
        self.label = ""
        self.scenario = "K3"
        self.results = {}

    @property
    def hard_capacity(self):
        return self.scenario == "K6"

    def set_case(self, base_network, network, demand, scenario, label):
        self.base_network, self.network, self.demand = base_network, network, demand
        self.scenario, self.label = scenario, label
        self.results.clear()
        self.case_changed.emit()

    def set_result(self, name, result):
        self.results[name] = result
        self.result_changed.emit(name)
