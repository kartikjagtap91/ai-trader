"""Balance sheet, cash-flow, and fundamental health analyzer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd


@dataclass
class FundamentalReport:
    symbol: str
    company_name: str
    sector: str
    market_cap_cr: Optional[float]
    pe_ratio: Optional[float]
    pb_ratio: Optional[float]
    roe_pct: Optional[float]
    debt_to_equity: Optional[float]
    current_ratio: Optional[float]
    profit_margin_pct: Optional[float]
    operating_cashflow_cr: Optional[float]
    free_cashflow_cr: Optional[float]
    revenue_growth_pct: Optional[float]
    health_score: float  # 0 to 100
    grade: str  # A, B, C, D
    strengths: List[str] = field(default_factory=list)
    red_flags: List[str] = field(default_factory=list)
    balance_sheet_df: Optional[pd.DataFrame] = None
    income_stmt_df: Optional[pd.DataFrame] = None
    source: str = "yfinance"


def _safe_float(val: object, scale: float = 1.0) -> Optional[float]:
    try:
        if val is None or pd.isna(val):
            return None
        return float(val) * scale
    except Exception:
        return None


def _score_fundamentals(
    roe_pct: Optional[float],
    debt_to_equity: Optional[float],
    current_ratio: Optional[float],
    profit_margin_pct: Optional[float],
    operating_cashflow_cr: Optional[float],
    free_cashflow_cr: Optional[float],
    pe_ratio: Optional[float],
    revenue_growth_pct: Optional[float],
) -> tuple[float, str, List[str], List[str]]:
    """Compute a transparent 0-100 fundamental health score with strengths & red flags."""
    score = 50.0
    strengths: List[str] = []
    red_flags: List[str] = []

    if roe_pct is not None:
        if roe_pct >= 18:
            score += 12
            strengths.append(f"Strong ROE ({roe_pct:.1f}%)")
        elif roe_pct >= 12:
            score += 6
        elif roe_pct < 6:
            score -= 10
            red_flags.append(f"Low ROE ({roe_pct:.1f}%)")

    if debt_to_equity is not None:
        # yfinance sometimes reports D/E as percentage (e.g. 45.0 meaning 0.45)
        de = debt_to_equity / 100.0 if debt_to_equity > 10 else debt_to_equity
        if de <= 0.5:
            score += 12
            strengths.append(f"Conservative leverage (D/E {de:.2f})")
        elif de <= 1.0:
            score += 4
        elif de > 2.0:
            score -= 14
            red_flags.append(f"High debt load (D/E {de:.2f})")

    if current_ratio is not None:
        if current_ratio >= 1.5:
            score += 6
            strengths.append(f"Healthy liquidity (Current Ratio {current_ratio:.2f})")
        elif current_ratio < 1.0:
            score -= 8
            red_flags.append(f"Tight short-term liquidity (Current Ratio {current_ratio:.2f})")

    if profit_margin_pct is not None:
        if profit_margin_pct >= 15:
            score += 8
            strengths.append(f"High net margin ({profit_margin_pct:.1f}%)")
        elif profit_margin_pct < 3:
            score -= 8
            red_flags.append(f"Thin/negative net margin ({profit_margin_pct:.1f}%)")

    if operating_cashflow_cr is not None:
        if operating_cashflow_cr > 0:
            score += 6
            strengths.append(f"Positive operating cash flow (₹{operating_cashflow_cr:,.0f} Cr)")
        else:
            score -= 12
            red_flags.append(f"Negative operating cash flow (₹{operating_cashflow_cr:,.0f} Cr)")

    if free_cashflow_cr is not None:
        if free_cashflow_cr > 0:
            score += 6
            strengths.append(f"Positive free cash flow (₹{free_cashflow_cr:,.0f} Cr)")
        else:
            score -= 6

    if revenue_growth_pct is not None:
        if revenue_growth_pct >= 12:
            score += 6
            strengths.append(f"Solid revenue growth ({revenue_growth_pct:.1f}%)")
        elif revenue_growth_pct < 0:
            score -= 6
            red_flags.append(f"Contracting revenue ({revenue_growth_pct:.1f}%)")

    if pe_ratio is not None:
        if 8 <= pe_ratio <= 30:
            score += 4
        elif pe_ratio > 65 or pe_ratio < 0:
            score -= 6
            red_flags.append(f"Stretched/negative valuation (P/E {pe_ratio:.1f})")

    score = max(0.0, min(100.0, round(score, 1)))
    if score >= 75:
        grade = "A"
    elif score >= 60:
        grade = "B"
    elif score >= 45:
        grade = "C"
    else:
        grade = "D"

    return score, grade, strengths, red_flags


def analyze_fundamentals(symbol: str) -> FundamentalReport:
    """Fetch and score balance sheet, income statement, and cash flow for an NSE equity."""
    if symbol.startswith("^"):
        return FundamentalReport(
            symbol=symbol,
            company_name=symbol,
            sector="Index",
            market_cap_cr=None,
            pe_ratio=None,
            pb_ratio=None,
            roe_pct=None,
            debt_to_equity=None,
            current_ratio=None,
            profit_margin_pct=None,
            operating_cashflow_cr=None,
            free_cashflow_cr=None,
            revenue_growth_pct=None,
            health_score=65.0,
            grade="B",
            strengths=["Benchmark market index (diversified basket)"],
            red_flags=[],
            source="index-default",
        )

    try:
        import yfinance as yf

        ticker = yf.Ticker(symbol)
        info: Dict = ticker.info or {}

        # Convert INR values to Crores (1 Cr = 1e7)
        cr = 1e-7
        market_cap_cr = _safe_float(info.get("marketCap"), cr)
        pe_ratio = _safe_float(info.get("trailingPE"))
        pb_ratio = _safe_float(info.get("priceToBook"))
        roe_pct = _safe_float(info.get("returnOnEquity"), 100.0)
        debt_to_equity = _safe_float(info.get("debtToEquity"))
        current_ratio = _safe_float(info.get("currentRatio"))
        profit_margin_pct = _safe_float(info.get("profitMargins"), 100.0)
        operating_cashflow_cr = _safe_float(info.get("operatingCashflow"), cr)
        free_cashflow_cr = _safe_float(info.get("freeCashflow"), cr)
        revenue_growth_pct = _safe_float(info.get("revenueGrowth"), 100.0)

        bs = ticker.balance_sheet
        inc = ticker.financials
        bs_df = (bs / 1e7).round(2) if bs is not None and not bs.empty else None
        inc_df = (inc / 1e7).round(2) if inc is not None and not inc.empty else None

        score, grade, strengths, red_flags = _score_fundamentals(
            roe_pct=roe_pct,
            debt_to_equity=debt_to_equity,
            current_ratio=current_ratio,
            profit_margin_pct=profit_margin_pct,
            operating_cashflow_cr=operating_cashflow_cr,
            free_cashflow_cr=free_cashflow_cr,
            pe_ratio=pe_ratio,
            revenue_growth_pct=revenue_growth_pct,
        )

        return FundamentalReport(
            symbol=symbol,
            company_name=info.get("longName") or info.get("shortName") or symbol,
            sector=info.get("sector") or "Unknown",
            market_cap_cr=market_cap_cr,
            pe_ratio=pe_ratio,
            pb_ratio=pb_ratio,
            roe_pct=roe_pct,
            debt_to_equity=debt_to_equity,
            current_ratio=current_ratio,
            profit_margin_pct=profit_margin_pct,
            operating_cashflow_cr=operating_cashflow_cr,
            free_cashflow_cr=free_cashflow_cr,
            revenue_growth_pct=revenue_growth_pct,
            health_score=score,
            grade=grade,
            strengths=strengths,
            red_flags=red_flags,
            balance_sheet_df=bs_df,
            income_stmt_df=inc_df,
            source="yfinance",
        )
    except Exception:
        return FundamentalReport(
            symbol=symbol,
            company_name=symbol,
            sector="Unknown",
            market_cap_cr=None,
            pe_ratio=None,
            pb_ratio=None,
            roe_pct=None,
            debt_to_equity=None,
            current_ratio=None,
            profit_margin_pct=None,
            operating_cashflow_cr=None,
            free_cashflow_cr=None,
            revenue_growth_pct=None,
            health_score=50.0,
            grade="C",
            strengths=[],
            red_flags=["Fundamental data unavailable offline; using neutral baseline"],
            source="unavailable",
        )


def get_point_in_time_fundamental_score(
    symbol: str,
    as_of_date: object,
    pit_records: Optional[List[Dict]] = None,
) -> Optional[float]:
    """Return a point-in-time fundamental score strictly on or before `as_of_date`.

    If no dated historical fundamental records are available, returns None so backtests
    never leak today's financial ratios into the past.
    """
    if not pit_records:
        return None

    as_of_ts = pd.to_datetime(as_of_date)
    eligible = []
    for rec in pit_records:
        if rec.get("symbol", symbol) != symbol:
            continue
        pub_raw = rec.get("published_date")
        if pub_raw is None:
            continue
        pub_ts = pd.to_datetime(pub_raw)
        if pub_ts <= as_of_ts:
            eligible.append((pub_ts, rec))

    if not eligible:
        return None

    eligible.sort(key=lambda x: x[0])
    latest_rec = eligible[-1][1]
    if "health_score" in latest_rec and latest_rec["health_score"] is not None:
        return float(latest_rec["health_score"])

    score, _, _, _ = _score_fundamentals(
        roe_pct=latest_rec.get("roe_pct"),
        debt_to_equity=latest_rec.get("debt_to_equity"),
        current_ratio=latest_rec.get("current_ratio"),
        profit_margin_pct=latest_rec.get("profit_margin_pct"),
        operating_cashflow_cr=latest_rec.get("operating_cashflow_cr"),
        free_cashflow_cr=latest_rec.get("free_cashflow_cr"),
        pe_ratio=latest_rec.get("pe_ratio"),
        revenue_growth_pct=latest_rec.get("revenue_growth_pct"),
    )
    return score
