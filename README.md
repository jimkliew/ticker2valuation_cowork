# DCF Valuation Workbench

A single-page web app that takes a stock ticker and produces a 5-year
discounted-cash-flow valuation with WACC, terminal value, Bull/Base/Bear
scenarios, a WACC × terminal-growth sensitivity matrix, and a Beneish
M-Score earnings-quality check.

Built as the technical assignment for **Lecture 4 — AI Financial Forecasting**
(Jim Liew, SoKat, AI Finance course).

## Features

- **Ticker input** → Yahoo Finance data fetch (5 years of income statement,
  balance sheet, cash flow)
- **Historical-average assumptions** auto-filled and fully editable:
  revenue CAGR, EBIT margin, capex/revenue, D&A/revenue, ΔWC/Δrevenue,
  effective tax rate
- **WACC computation** from β (yfinance) + 10Y Treasury + 5% ERP, plus
  cost of debt from interest expense ÷ total debt
- **5-year FCF projection**: `FCF = EBIT·(1 − tax) + D&A − Capex − ΔWC`
- **Gordon-growth terminal value**: `TV = FCF₅·(1 + g) / (WACC − g)`
- **Bull / Base / Bear scenarios** (±3pp growth and margin, ±1pp WACC and g)
- **WACC × g sensitivity heatmap** (5 × 5 grid)
- **Beneish 8-factor M-Score** with component-by-component teaching
  explanations and citations to the original literature

## Quick start

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5000> and type a ticker (AAPL, MSFT, NVDA, etc.).

## Files

| File | Purpose |
|------|---------|
| `app.py` | Flask backend: yfinance pulls, DCF engine, Beneish M-Score |
| `index.html` | Single-page frontend: charts (Chart.js), editable assumptions |
| `requirements.txt` | Python deps: flask, yfinance, pandas |

## Disclaimer

Educational purposes only. Not investment advice. Always verify assumptions
against primary source filings.
