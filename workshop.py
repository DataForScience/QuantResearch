"""Shared data helpers for the four workshop notebooks.

    import workshop as ws
    releases = ws.load_releases()     # earnings press releases, one row per event
    prices = ws.load_prices()         # adjusted daily closes, tickers in columns
    text = ws.mask(row.text, row.ticker, row.company)

Both loaders build their file on the first call and read it from data/ after
that, so the notebooks run the same with or without a network connection.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

import edgar

DATA = Path("data")
START, END = "2021-01-01", "2026-11-30"   # a fixed window, so every rerun sees the same events
PRICE_START = "2019-12-01"                # a year of history before the first event, for momentum
BENCHMARK = "SPY"
MIN_CHARS = 1_500                         # shorter exhibits are cover notes, not results

# Fifty large US companies across sectors. Chosen today, so the list itself looks ahead:
# every name survived to the end of the sample. Notebook 4 comes back to this.
UNIVERSE = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO", "ORCL", "CRM",
            "ADBE", "CSCO", "INTC", "AMD", "QCOM", "TXN", "IBM", "NFLX", "DIS", "CMCSA",
            "WMT", "COST", "HD", "LOW", "TGT", "NKE", "SBUX", "MCD", "PG", "KO",
            "PEP", "JNJ", "PFE", "MRK", "ABBV", "LLY", "UNH", "CAT", "DE", "HON",
            "GE", "BA", "UPS", "FDX", "CVX", "COP", "T", "VZ", "F", "GM"]

# Names a release uses for the company beyond its legal name.
ALIASES = {"GOOGL": ["Google"], "META": ["Facebook"], "IBM": ["International Business Machines"],
           "GE": ["General Electric", "GE Aerospace"], "T": ["AT&T"], "KO": ["Coca-Cola", "Coke"],
           "PG": ["Procter & Gamble", "P&G"], "JNJ": ["Johnson & Johnson", "J&J"], "DE": ["John Deere", "Deere"],
           "HD": ["Home Depot"], "LOW": ["Lowe's", "Lowe’s"], "MCD": ["McDonald's", "McDonald’s"],
           "UPS": ["United Parcel Service"], "FDX": ["FedEx", "Federal Express"], "GM": ["General Motors"],
           "F": ["Ford"], "CRM": ["Salesforce"], "AMD": ["Advanced Micro Devices"], "TXN": ["Texas Instruments"],
           "DIS": ["Walt Disney", "Disney"], "UNH": ["UnitedHealth"], "LLY": ["Eli Lilly", "Lilly"],
           "MRK": ["Merck"], "CVX": ["Chevron"], "COP": ["ConocoPhillips"], "BA": ["Boeing"], "CAT": ["Caterpillar"],
           "HON": ["Honeywell"], "PEP": ["PepsiCo", "Pepsi"], "SBUX": ["Starbucks"], "NKE": ["NIKE", "Nike"],
           "CMCSA": ["Comcast"], "VZ": ["Verizon"], "QCOM": ["Qualcomm"], "AVGO": ["Broadcom"], "CSCO": ["Cisco"]}
SUFFIX_RE = re.compile(r"[,.]?\s+(inc|corp|corporation|co|company|ltd|plc|platforms|com|group|holdings|incorporated)\b\.?", re.I)
SENTENCE_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z"“(])')


def load_releases(refresh: bool = False) -> pd.DataFrame:
    """Every earnings press release of the universe in the window: metadata plus the prose, tables dropped."""
    path = DATA / "earnings_releases.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    from tqdm.auto import tqdm
    events = pd.concat([edgar.earnings_releases(t, START, END) for t in tqdm(UNIVERSE, desc="filing indexes")],
                       ignore_index=True)
    events["text"] = [edgar.html_to_text(edgar.fetch(url), tables="drop") for url in tqdm(events["url"], desc="exhibits")]
    events = events[events["text"].str.len() >= MIN_CHARS].sort_values("accepted").reset_index(drop=True)
    columns = ["ticker", "company", "accession", "filing_date", "accepted", "items", "exhibit", "url", "text"]
    events[columns].to_parquet(path, index=False)
    return events[columns]


def load_prices(refresh: bool = False) -> pd.DataFrame:
    """Adjusted daily closes from Yahoo Finance for the universe and the benchmark, one column per ticker."""
    path = DATA / "prices.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    import yfinance as yf
    end = (pd.Timestamp(END) + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    wanted = UNIVERSE + [BENCHMARK]
    prices = pd.DataFrame()
    for attempt in range(4):  # Yahoo drops requests under load, so ask again for whatever is still missing
        todo = [t for t in wanted if t not in prices or prices[t].isna().all()]
        if not todo:
            break
        raw = yf.download(todo, start=PRICE_START, end=end, auto_adjust=True, progress=False, threads=False)
        got = raw["Close"].dropna(how="all", axis=1)
        prices = got if prices.empty else prices.drop(columns=got.columns, errors="ignore").join(got, how="outer")
    prices = prices.dropna(how="all")[[t for t in wanted if t in prices]]
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "date"
    missing = [t for t in wanted if t not in prices or prices[t].isna().all()]
    assert not missing, f"Yahoo returned no prices for {missing}"
    prices.to_parquet(path)
    return prices


def company_names(ticker: str, company: str) -> list[str]:
    """The strings that give the company away: legal name, short name, aliases, ticker. Longest first."""
    short = SUFFIX_RE.sub("", company).strip(" ,.")
    names = {company, short, short.title(), *ALIASES.get(ticker, [])}
    return sorted((n for n in names if len(n) > 1), key=len, reverse=True)


def mask(text: str, ticker: str, company: str) -> str:
    """Replace the company's names and ticker with neutral tokens.

    A model that recognizes the company can answer from what it remembers of
    the stock, not from the text in front of it. Masking is a mitigation, not
    a guarantee: products and executives still identify most large companies."""
    legal = r"(?:Company|Co\.?|Inc\.?|Incorporated|Corporation|Corp\.?)(?![A-Za-z])"
    suffix = rf"(?:\s*&\s*{legal})?(?:,?\s+{legal})?(?:['’]s)?"
    for name in company_names(ticker, company):
        pattern = rf"(?<![A-Za-z])(?:The\s+)?{re.escape(name)}(?![A-Za-z]){suffix}"
        text = re.sub(pattern, "the Company", text, flags=re.I)
    text = re.sub(rf"\b(NYSE|NASDAQ|Nasdaq)\s*:\s*{re.escape(ticker)}\b", "EXCHANGE: TICKER", text)
    return re.sub(rf"(?<![A-Za-z]){re.escape(ticker)}(?![A-Za-z])", "TICKER", text) if len(ticker) > 2 else text


def sentences(text: str) -> list[str]:
    """Sentences of the prose: split paragraphs on end punctuation, drop fragments such as headings."""
    out = []
    for paragraph in text.split("\n"):
        out += [s.strip() for s in SENTENCE_RE.split(paragraph) if len(s.split()) >= 6]
    return out


def paragraphs(text: str, min_chars: int = 250, max_chars: int = 1_200) -> list[str]:
    """Paragraphs long enough to carry a claim and short enough to label by hand."""
    return [p.strip() for p in text.split("\n") if min_chars <= len(p.strip()) <= max_chars]


# --- label space shared by the extractor, the golden set, and the evaluation ---------

SENTIMENTS = ["negative", "neutral", "positive"]
GUIDANCE = ["lowered", "maintained", "raised", "none"]
RISKS = ["demand", "margins", "supply_chain", "fx", "regulatory_legal", "macro", "liquidity_credit"]


def load_golden() -> pd.DataFrame:
    """The golden extraction set: one labelled passage per row, risks as a list."""
    golden = pd.read_csv(DATA / "golden_extraction.csv", keep_default_na=False)
    golden["risks"] = golden["risks"].map(lambda s: [r for r in s.split("|") if r])
    return golden
