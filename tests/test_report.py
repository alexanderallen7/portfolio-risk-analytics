"""Unit tests for the wording of the tear sheet's interpretation paragraph."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pandas as pd

from src.report import build_summary_paragraph


def _results(
    beta: float = 0.64, capm_p: float = 0.25, ff3_p: float = 0.91, ff3_n: int = 1222
) -> NS:
    leg = {"annualized_return": 0.134, "annualized_vol": 0.136}
    return NS(
        start_date=pd.Timestamp("2021-11-16"),
        end_date=pd.Timestamp("2026-11-13"),
        stats={"portfolio": leg, "benchmark": {**leg, "annualized_return": 0.116}},
        port_dd=NS(
            max_drawdown=-0.153,
            peak_date=pd.Timestamp("2022-04-20"),
            trough_date=pd.Timestamp("2022-10-12"),
            recovery_date=None,
        ),
        capm=NS(
            beta=NS(estimate=beta), alpha_annualized=0.0407, r_squared=0.67,
            alpha_daily=NS(p_value=capm_p), n_obs=1254,
        ),
        ff3=NS(
            alpha_daily=NS(p_value=ff3_p), smb=NS(estimate=-0.1), hml=NS(estimate=0.2),
            n_obs=ff3_n,
        ),
    )


def test_slightly_is_kept_for_betas_just_under_one() -> None:
    for beta in (0.64, 0.89):
        text = build_summary_paragraph(_results(beta=beta))
        assert "makes it less market-sensitive than the index" in text
    for beta in (0.90, 0.96):
        text = build_summary_paragraph(_results(beta=beta))
        assert "makes it slightly less market-sensitive than the index" in text


def test_uncertain_alpha_is_not_called_close_to_zero() -> None:
    text = build_summary_paragraph(_results())
    assert "close to zero" not in text
    assert "Neither alpha can be told apart from zero" in text
    # With a significant alpha the sentence would be false, so it must not appear.
    assert "Neither alpha" not in build_summary_paragraph(_results(capm_p=0.01))
    # The two alphas can cover different dates, and the paragraph has to say so.
    assert "covers 32 fewer trading days" in text
    assert "fewer trading days" not in build_summary_paragraph(_results(ff3_n=1254))
