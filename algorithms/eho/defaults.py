"""Bộ tham số EHO mặc định (C08), chốt từ thí nghiệm E4-E5 (experiments/eho_E4_E5.ipynb).

Dùng cho tab EHO trên GUI và thí nghiệm E6 của TV4.
- DEFAULT_VARIANT: V4 (khởi tạo một con voi từ nghiệm A*) khi đã có kết quả A*.
- INDEPENDENT_VARIANT: V1, dùng khi cần EHO chạy độc lập, không dựa vào A*.
"""
from algorithms.eho.config import EHOConfig

DEFAULT_CONFIG = EHOConfig(
    alpha=1.0,
    beta=0.0,
    n_clans=5,
    elephants_per_clan=10,
    n_separated=1,
    n_kel=2,
    max_generations=1_000,
    max_evaluations=10_000,
)
DEFAULT_K = 2
DEFAULT_VARIANT = "V4"
INDEPENDENT_VARIANT = "V1"
