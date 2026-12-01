"""沪深主板五因子组合。验证期与样本外分别从现金建仓。"""
import study
from local_candidates import extra_scores

def momentum_turnover(panel, active, ret, days):
    scores = extra_scores(panel, active, ret, days)
    return {key: scores[key] for key in ("M", "L")}

if __name__ == "__main__":
    study.OUT = study.OUT / "five_factor_final"
    study.OUT.mkdir(exist_ok=True)
    study.PERIODS = {"验证": ("2019-01-01", "2024-09-30"),
                     "样本外": ("2024-10-01", "2026-07-31")}
    study.NAMES = ["VQPML"]
    study.run(extra_scores=momentum_turnover)
