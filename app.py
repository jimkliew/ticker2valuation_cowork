"""
DCF Valuation Web App
Ticker -> 5-year FCF forecast -> WACC discount -> Terminal Value -> Per-share valuation
Plus Beneish M-Score, Bull/Base/Bear scenarios, and WACC x g sensitivity table.

Run:
    pip install -r requirements.txt
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""
from __future__ import annotations

import math
import traceback
from pathlib import Path

import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, request, send_from_directory

APP_DIR = Path(__file__).parent
app = Flask(__name__, static_folder=None)


# ---------------------------------------------------------------------------
# Helpers for pulling values out of the messy yfinance DataFrames.
# yfinance returns statements as DataFrames with row labels like
# "Total Revenue", "Operating Income", etc. The exact labels vary by ticker,
# so we try a list of candidates.
# ---------------------------------------------------------------------------
def _row(df: pd.DataFrame, *candidates: str):
    if df is None or df.empty:
        return None
    for c in candidates:
        if c in df.index:
            return df.loc[c]
    # fall back to case-insensitive contains
    lower_index = {str(i).lower(): i for i in df.index}
    for c in candidates:
        for li, orig in lower_index.items():
            if c.lower() in li:
                return df.loc[orig]
    return None


def _safe(v):
    try:
        if v is None:
            return None
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except Exception:
        return None


def _cols_newest_first(df: pd.DataFrame) -> list:
    # yfinance usually returns columns in descending date order; enforce it.
    if df is None or df.empty:
        return []
    return sorted(df.columns, reverse=True)


# ---------------------------------------------------------------------------
# Extract the historical series we need from yfinance statements.
# Returns a dict keyed by "year" (newest-first index 0..N-1) with cash-flow,
# income-statement, and balance-sheet items pulled by label.
# ---------------------------------------------------------------------------
def extract_history(ticker: yf.Ticker) -> dict:
    inc = ticker.financials           # income statement (annual)
    bs = ticker.balance_sheet         # balance sheet (annual)
    cf = ticker.cashflow              # cash flow (annual)

    cols = _cols_newest_first(inc)
    if not cols:
        raise ValueError("No annual income statement available for this ticker.")

    revenue = _row(inc, "Total Revenue", "TotalRevenue", "Revenue")
    ebit = _row(inc, "EBIT", "Operating Income", "Operating Income Loss")
    net_income = _row(inc, "Net Income", "Net Income Common Stockholders")
    tax = _row(inc, "Tax Provision", "Income Tax Expense")
    pretax = _row(inc, "Pretax Income", "Income Before Tax")
    interest_exp = _row(inc, "Interest Expense")
    sga = _row(inc, "Selling General And Administration", "Selling General Administrative")
    gross_profit = _row(inc, "Gross Profit")
    cogs = _row(inc, "Cost Of Revenue", "Reconciled Cost Of Revenue")
    depreciation = _row(inc, "Reconciliation Depreciation", "Depreciation And Amortization")
    if depreciation is None:
        depreciation = _row(cf, "Depreciation And Amortization",
                            "Depreciation Amortization Depletion",
                            "Depreciation")

    capex = _row(cf, "Capital Expenditure", "Capital Expenditures")
    ocf = _row(cf, "Operating Cash Flow", "Cash Flow From Continuing Operating Activities",
               "Total Cash From Operating Activities")

    current_assets = _row(bs, "Current Assets", "Total Current Assets")
    current_liab = _row(bs, "Current Liabilities", "Total Current Liabilities")
    total_assets = _row(bs, "Total Assets")
    ppe = _row(bs, "Net PPE", "Property Plant And Equipment Net", "Net Property Plant And Equipment")
    receivables = _row(bs, "Accounts Receivable", "Receivables", "Net Receivables")
    long_term_debt = _row(bs, "Long Term Debt")
    total_debt_bs = _row(bs, "Total Debt")

    # Build a per-year list newest-first
    years = []
    for col in cols:
        rec = {
            "date": str(pd.Timestamp(col).date()) if not isinstance(col, str) else str(col),
            "revenue": _safe(revenue.get(col)) if revenue is not None else None,
            "ebit": _safe(ebit.get(col)) if ebit is not None else None,
            "net_income": _safe(net_income.get(col)) if net_income is not None else None,
            "tax": _safe(tax.get(col)) if tax is not None else None,
            "pretax": _safe(pretax.get(col)) if pretax is not None else None,
            "interest_expense": _safe(interest_exp.get(col)) if interest_exp is not None else None,
            "sga": _safe(sga.get(col)) if sga is not None else None,
            "gross_profit": _safe(gross_profit.get(col)) if gross_profit is not None else None,
            "cogs": _safe(cogs.get(col)) if cogs is not None else None,
            "depreciation": _safe(depreciation.get(col)) if depreciation is not None else None,
            "capex": _safe(capex.get(col)) if capex is not None else None,
            "ocf": _safe(ocf.get(col)) if ocf is not None else None,
            "current_assets": _safe(current_assets.get(col)) if current_assets is not None else None,
            "current_liab": _safe(current_liab.get(col)) if current_liab is not None else None,
            "total_assets": _safe(total_assets.get(col)) if total_assets is not None else None,
            "ppe": _safe(ppe.get(col)) if ppe is not None else None,
            "receivables": _safe(receivables.get(col)) if receivables is not None else None,
            "long_term_debt": _safe(long_term_debt.get(col)) if long_term_debt is not None else None,
            "total_debt_bs": _safe(total_debt_bs.get(col)) if total_debt_bs is not None else None,
        }
        # derive working capital
        if rec["current_assets"] is not None and rec["current_liab"] is not None:
            rec["working_capital"] = rec["current_assets"] - rec["current_liab"]
        else:
            rec["working_capital"] = None
        years.append(rec)
    return {"years": years}


# ---------------------------------------------------------------------------
# Historical-average assumptions used as defaults for the DCF.
# ---------------------------------------------------------------------------
def compute_defaults(hist: dict, info: dict) -> dict:
    years = hist["years"]
    revs = [y["revenue"] for y in years if y["revenue"] not in (None, 0)]
    # Revenue CAGR (oldest->newest)
    rev_cagr = None
    if len(revs) >= 2 and revs[-1] > 0 and revs[0] > 0:
        n = len(revs) - 1
        rev_cagr = (revs[0] / revs[-1]) ** (1 / n) - 1

    # Avg EBIT margin
    ebit_margins = [y["ebit"] / y["revenue"] for y in years
                    if y["ebit"] is not None and y["revenue"] not in (None, 0)]
    ebit_margin = sum(ebit_margins) / len(ebit_margins) if ebit_margins else 0.15

    # Avg capex / revenue (capex is negative in yfinance)
    capex_ratios = [abs(y["capex"]) / y["revenue"] for y in years
                    if y["capex"] is not None and y["revenue"] not in (None, 0)]
    capex_pct = sum(capex_ratios) / len(capex_ratios) if capex_ratios else 0.04

    # Avg D&A / revenue
    da_ratios = [y["depreciation"] / y["revenue"] for y in years
                 if y["depreciation"] is not None and y["revenue"] not in (None, 0)]
    da_pct = sum(da_ratios) / len(da_ratios) if da_ratios else 0.03

    # Avg ΔWC / ΔRevenue
    wc_to_rev = None
    wc_samples = []
    for i in range(len(years) - 1):
        newer = years[i]; older = years[i + 1]
        if (newer["working_capital"] is not None and older["working_capital"] is not None
                and newer["revenue"] is not None and older["revenue"] is not None
                and newer["revenue"] != older["revenue"]):
            d_wc = newer["working_capital"] - older["working_capital"]
            d_rev = newer["revenue"] - older["revenue"]
            if abs(d_rev) > 1:
                wc_samples.append(d_wc / d_rev)
    if wc_samples:
        wc_to_rev = sum(wc_samples) / len(wc_samples)
    else:
        wc_to_rev = 0.05

    # Effective tax rate
    taxes = []
    for y in years:
        if y["tax"] is not None and y["pretax"] not in (None, 0):
            t = y["tax"] / y["pretax"]
            if 0 <= t <= 0.5:
                taxes.append(t)
    tax_rate = sum(taxes) / len(taxes) if taxes else 0.21

    # WACC inputs
    beta = info.get("beta") or 1.0
    rf = 0.042          # 10Y treasury ~4.2% (2025 typical)
    erp = 0.05          # equity risk premium
    re_ = rf + beta * erp

    total_debt = info.get("totalDebt") or 0
    cash = info.get("totalCash") or 0
    market_cap = info.get("marketCap") or 0
    shares = info.get("sharesOutstanding") or 0

    # Cost of debt: latest interest expense / avg debt (fallback 5%)
    latest = years[0]
    rd = 0.05
    if latest.get("interest_expense") and total_debt:
        try:
            rd = abs(latest["interest_expense"]) / total_debt
            if rd < 0.01 or rd > 0.15:
                rd = 0.05
        except Exception:
            rd = 0.05

    e_plus_d = market_cap + total_debt
    if e_plus_d > 0:
        we = market_cap / e_plus_d
        wd = total_debt / e_plus_d
    else:
        we, wd = 1.0, 0.0
    wacc = we * re_ + wd * rd * (1 - tax_rate)

    return {
        "rev_cagr": rev_cagr if rev_cagr is not None else 0.06,
        "ebit_margin": ebit_margin,
        "capex_pct": capex_pct,
        "da_pct": da_pct,
        "wc_pct": wc_to_rev,   # fraction of Δrevenue that becomes ΔWC
        "tax_rate": tax_rate,
        "beta": beta,
        "risk_free": rf,
        "erp": erp,
        "cost_of_equity": re_,
        "cost_of_debt": rd,
        "weight_equity": we,
        "weight_debt": wd,
        "wacc": wacc,
        "terminal_growth": 0.025,
        "market_cap": market_cap,
        "total_debt": total_debt,
        "cash": cash,
        "shares_outstanding": shares,
        "latest_revenue": revs[0] if revs else None,
        "price": info.get("currentPrice") or info.get("regularMarketPrice"),
        "currency": info.get("currency", "USD"),
    }


# ---------------------------------------------------------------------------
# Beneish M-Score (8-variable). Returns None if insufficient history.
# ---------------------------------------------------------------------------
def beneish_m_score(hist: dict) -> dict | None:
    years = hist["years"]
    if len(years) < 2:
        return None
    t = years[0]; p = years[1]
    need = ["revenue", "receivables", "gross_profit", "total_assets",
            "current_assets", "ppe", "depreciation", "sga",
            "net_income", "current_liab"]
    for k in need:
        if t.get(k) is None or p.get(k) is None:
            return None

    def safe_div(a, b):
        return a / b if b not in (0, None) else None

    # DSRI
    dsri = safe_div(t["receivables"] / t["revenue"], p["receivables"] / p["revenue"])
    # GMI: (prior gm) / (current gm)
    gm_t = t["gross_profit"] / t["revenue"]
    gm_p = p["gross_profit"] / p["revenue"]
    gmi = safe_div(gm_p, gm_t)
    # AQI
    def aqi_term(y):
        return 1 - (y["current_assets"] + y["ppe"]) / y["total_assets"]
    aqi = safe_div(aqi_term(t), aqi_term(p))
    # SGI
    sgi = safe_div(t["revenue"], p["revenue"])
    # DEPI: dep_p/(dep_p+ppe_p) / (dep_t/(dep_t+ppe_t))
    dep_ratio_t = t["depreciation"] / (t["depreciation"] + t["ppe"]) if (t["depreciation"] + t["ppe"]) else None
    dep_ratio_p = p["depreciation"] / (p["depreciation"] + p["ppe"]) if (p["depreciation"] + p["ppe"]) else None
    depi = safe_div(dep_ratio_p, dep_ratio_t) if dep_ratio_p and dep_ratio_t else None
    # SGAI
    sgai = safe_div(t["sga"] / t["revenue"], p["sga"] / p["revenue"])
    # LVGI: (LTD+CL)/TA  current / prior
    lt = (t.get("long_term_debt") or 0) + t["current_liab"]
    lp = (p.get("long_term_debt") or 0) + p["current_liab"]
    lvgi = safe_div(lt / t["total_assets"], lp / p["total_assets"])
    # TATA: (NI - OCF) / TA
    ocf_t = t.get("ocf")
    tata = (t["net_income"] - ocf_t) / t["total_assets"] if ocf_t is not None else None

    if None in (dsri, gmi, aqi, sgi, depi, sgai, lvgi, tata):
        return None

    m = (-4.84
         + 0.92 * dsri + 0.528 * gmi + 0.404 * aqi + 0.892 * sgi
         + 0.115 * depi - 0.172 * sgai + 4.679 * tata - 0.327 * lvgi)
    return {
        "m_score": m,
        "threshold": -1.78,
        "high_risk": m > -1.78,
        "components": {
            "DSRI": dsri, "GMI": gmi, "AQI": aqi, "SGI": sgi,
            "DEPI": depi, "SGAI": sgai, "LVGI": lvgi, "TATA": tata,
        },
    }


# ---------------------------------------------------------------------------
# DCF engine. Pure math; called by the API with user-edited assumptions too.
# ---------------------------------------------------------------------------
def run_dcf(assumptions: dict) -> dict:
    rev0 = float(assumptions["latest_revenue"])
    g = float(assumptions["rev_cagr"])
    margin = float(assumptions["ebit_margin"])
    tax = float(assumptions["tax_rate"])
    capex_pct = float(assumptions["capex_pct"])
    da_pct = float(assumptions["da_pct"])
    wc_pct = float(assumptions["wc_pct"])
    wacc = float(assumptions["wacc"])
    tg = float(assumptions["terminal_growth"])
    debt = float(assumptions.get("total_debt") or 0)
    cash = float(assumptions.get("cash") or 0)
    shares = float(assumptions.get("shares_outstanding") or 0)

    years = []
    prev_rev = rev0
    pv_sum = 0.0
    for t in range(1, 6):
        rev = prev_rev * (1 + g)
        ebit = rev * margin
        nopat = ebit * (1 - tax)
        da = rev * da_pct
        capex = rev * capex_pct
        d_rev = rev - prev_rev
        d_wc = d_rev * wc_pct
        fcf = nopat + da - capex - d_wc
        discount = (1 + wacc) ** t
        pv = fcf / discount
        pv_sum += pv
        years.append({
            "year": t, "revenue": rev, "ebit": ebit, "nopat": nopat,
            "da": da, "capex": capex, "d_wc": d_wc, "fcf": fcf,
            "discount_factor": 1 / discount, "pv_fcf": pv,
        })
        prev_rev = rev

    # Terminal value via Gordon growth
    fcf5 = years[-1]["fcf"]
    if wacc - tg <= 0:
        tv = float("inf")
        pv_tv = float("inf")
    else:
        tv = fcf5 * (1 + tg) / (wacc - tg)
        pv_tv = tv / ((1 + wacc) ** 5)

    enterprise_value = pv_sum + pv_tv
    equity_value = enterprise_value - debt + cash
    per_share = equity_value / shares if shares else None

    return {
        "years": years,
        "terminal_value": tv,
        "pv_terminal_value": pv_tv,
        "pv_explicit": pv_sum,
        "enterprise_value": enterprise_value,
        "net_debt": debt - cash,
        "equity_value": equity_value,
        "per_share": per_share,
        "tv_share_of_ev": pv_tv / enterprise_value if enterprise_value else None,
    }


def make_scenarios(base: dict) -> dict:
    """Derive Bull / Base / Bear assumption sets from the base case."""
    def tweak(delta_g, delta_margin, delta_wacc, delta_tg):
        a = dict(base)
        a["rev_cagr"] = base["rev_cagr"] + delta_g
        a["ebit_margin"] = base["ebit_margin"] + delta_margin
        a["wacc"] = base["wacc"] + delta_wacc
        a["terminal_growth"] = base["terminal_growth"] + delta_tg
        return a
    return {
        "bull": tweak(+0.03, +0.03, -0.01, +0.01),
        "base": dict(base),
        "bear": tweak(-0.03, -0.03, +0.01, -0.01),
    }


# ---------------------------------------------------------------------------
# Sensitivity: per-share value across a WACC x terminal-growth grid.
# ---------------------------------------------------------------------------
def sensitivity(base: dict) -> dict:
    waccs = [base["wacc"] + d for d in (-0.02, -0.01, 0.0, 0.01, 0.02)]
    gs = [base["terminal_growth"] + d for d in (-0.01, -0.005, 0.0, 0.005, 0.01)]
    rows = []
    for w in waccs:
        row = []
        for g in gs:
            a = dict(base); a["wacc"] = w; a["terminal_growth"] = g
            try:
                r = run_dcf(a)
                row.append(r["per_share"])
            except Exception:
                row.append(None)
        rows.append(row)
    return {"waccs": waccs, "growths": gs, "values": rows}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return send_from_directory(APP_DIR, "index.html")


@app.route("/api/valuation", methods=["POST"])
def api_valuation():
    try:
        body = request.get_json(force=True) or {}
        ticker_sym = (body.get("ticker") or "").strip().upper()
        if not ticker_sym:
            return jsonify({"error": "Ticker required"}), 400

        tk = yf.Ticker(ticker_sym)
        info = tk.info or {}
        if not info or info.get("quoteType") is None and info.get("symbol") is None:
            return jsonify({"error": f"No data found for '{ticker_sym}'."}), 404

        hist = extract_history(tk)
        defaults = compute_defaults(hist, info)
        if not defaults.get("latest_revenue"):
            return jsonify({"error": "No revenue history available for this ticker."}), 422

        # Allow user overrides to flow through
        user_over = body.get("assumptions") or {}
        merged = dict(defaults)
        for k, v in user_over.items():
            if v is not None and v != "":
                try:
                    merged[k] = float(v)
                except (TypeError, ValueError):
                    pass

        scenarios = make_scenarios(merged)
        results = {k: run_dcf(v) for k, v in scenarios.items()}
        sens = sensitivity(merged)
        bm = beneish_m_score(hist)

        return jsonify({
            "ticker": ticker_sym,
            "name": info.get("longName") or info.get("shortName") or ticker_sym,
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "price": defaults["price"],
            "currency": defaults["currency"],
            "history": hist,
            "defaults": defaults,
            "assumptions": merged,
            "scenarios": {k: scenarios[k] for k in scenarios},
            "results": results,
            "sensitivity": sens,
            "beneish": bm,
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


@app.route("/api/recalc", methods=["POST"])
def api_recalc():
    """Re-run DCF with edited assumptions without re-fetching yfinance."""
    try:
        body = request.get_json(force=True) or {}
        base = body.get("assumptions") or {}
        required = ["latest_revenue", "rev_cagr", "ebit_margin", "wacc",
                    "terminal_growth", "capex_pct", "da_pct", "wc_pct",
                    "tax_rate", "shares_outstanding", "total_debt", "cash"]
        for k in required:
            if k not in base:
                return jsonify({"error": f"Missing assumption: {k}"}), 400
            try:
                base[k] = float(base[k])
            except (TypeError, ValueError):
                return jsonify({"error": f"Invalid number for: {k}"}), 400
        scenarios = make_scenarios(base)
        results = {k: run_dcf(v) for k, v in scenarios.items()}
        sens = sensitivity(base)
        return jsonify({
            "assumptions": base,
            "scenarios": scenarios,
            "results": results,
            "sensitivity": sens,
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
