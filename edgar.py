"""SEC EDGAR access for the workshop notebooks.

Everything here is public-domain data under EDGAR's fair-access policy: a
User-Agent with contact details and at most 10 requests per second. Every
response is cached under data/edgar, so a rerun sends almost no requests.

    import edgar
    tickers = edgar.ticker_table()
    history = edgar.filing_history("AAPL")            # every filing, with timestamps
    events = edgar.earnings_releases("AAPL", "2021")  # 8-K Item 2.02 + Exhibit 99.1
    html = edgar.fetch(events.iloc[0].url)
    prose = edgar.html_to_text(html, tables="drop")

Point in time
-------------
`accepted` is the moment EDGAR accepted the filing, converted to US/Eastern.
It is the earliest time the public could read the document, so it is the
timestamp every backtest in the workshop keys on. `filing_date` is a date
only and hides whether the filing landed before the open or after the close.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import warnings
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "Data For Science book examples info@data4science.com")
DATA_DIR = Path("data") / "edgar"
MIN_INTERVAL_S = 0.11  # EDGAR fair-access policy: at most 10 requests per second
BLOCK_TAGS = ["p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "title"]

_session = requests.Session()
_session.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})
_last_request = {"t": 0.0}


def polite_get(url: str) -> requests.Response:
    """GET under the EDGAR rate limit, backing off when EDGAR throttles or the network stalls."""
    for attempt in range(5):
        wait = MIN_INTERVAL_S - (time.monotonic() - _last_request["t"])
        if wait > 0:
            time.sleep(wait)
        _last_request["t"] = time.monotonic()
        try:
            response = _session.get(url, timeout=60)
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
            continue
        if response.status_code not in (429, 503):
            break
        time.sleep(2 ** attempt)
    response.raise_for_status()
    return response


def _cache_path(url: str) -> Path:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", url.split("://", 1)[1])[-180:]
    return DATA_DIR / name


def fetch(url: str, refresh: bool = False) -> str:
    """The text of one EDGAR URL, from the disk cache when it is there."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(url)
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8", errors="replace")
    text = polite_get(url).content.decode("utf-8", errors="replace")
    path.write_text(text, encoding="utf-8")
    return text


def fetch_json(url: str, refresh: bool = False) -> dict:
    return json.loads(fetch(url, refresh))


def ticker_table() -> pd.DataFrame:
    """Ticker to zero-padded 10-digit CIK, the key EDGAR files everything under."""
    raw = fetch_json("https://www.sec.gov/files/company_tickers.json")
    table = pd.DataFrame(list(raw.values())).drop_duplicates("ticker").set_index("ticker")
    table["cik"] = table["cik_str"].astype(int).map("{:010d}".format)
    return table[["cik", "title"]]


def filing_history(ticker: str, refresh: bool = False) -> pd.DataFrame:
    """Every filing of one company: form, accession, items, and the acceptance timestamp in US/Eastern."""
    cik = ticker_table().loc[ticker, "cik"]
    subs = fetch_json(f"https://data.sec.gov/submissions/CIK{cik}.json", refresh)
    frames = [pd.DataFrame(subs["filings"]["recent"])]
    for extra in subs["filings"].get("files", []):  # older filings live in overflow files
        frames.append(pd.DataFrame(fetch_json(f"https://data.sec.gov/submissions/{extra['name']}", refresh)))
    history = pd.concat(frames, ignore_index=True)
    history = history.rename(columns={"accessionNumber": "accession", "filingDate": "filing_date",
                                      "reportDate": "report_date", "primaryDocument": "primary_document"})
    # EDGAR stamps acceptance in UTC. Markets run on Eastern time, so convert once, here.
    history["accepted"] = pd.to_datetime(history["acceptanceDateTime"], utc=True).dt.tz_convert("America/New_York")
    history["filing_date"] = pd.to_datetime(history["filing_date"])
    history["ticker"], history["cik"], history["company"] = ticker, cik, subs["name"]
    folder = "https://www.sec.gov/Archives/edgar/data/" + str(int(cik)) + "/" + history["accession"].str.replace("-", "")
    history["folder"] = folder
    history["url"] = folder + "/" + history["primary_document"]
    columns = ["ticker", "cik", "company", "form", "accession", "filing_date", "accepted", "report_date",
               "items", "primary_document", "folder", "url"]
    return history[columns].sort_values("accepted").reset_index(drop=True)


def filing_documents(folder: str, accession: str) -> pd.DataFrame:
    """The documents of one filing, with their exhibit types, from the filing index page."""
    html = fetch(f"{folder}/{accession}-index.htm")
    soup = BeautifulSoup(html, "lxml")
    rows = []
    for tr in soup.select("table.tableFile tr"):
        cells = tr.find_all("td")
        link = tr.find("a")
        if len(cells) >= 4 and link is not None:
            href = link["href"].replace("/ix?doc=", "")
            rows.append({"description": cells[1].get_text(strip=True), "name": href.rsplit("/", 1)[-1],
                         "type": cells[3].get_text(strip=True), "url": "https://www.sec.gov" + href})
    return pd.DataFrame(rows, columns=["description", "name", "type", "url"])


def earnings_releases(ticker: str, start: str = "2021-01-01", end: str | None = None) -> pd.DataFrame:
    """8-K filings that report results (Item 2.02), each with the URL of its press release, Exhibit 99.1."""
    history = filing_history(ticker)
    hits = history[(history["form"] == "8-K") & history["items"].str.contains("2.02", regex=False)
                   & (history["filing_date"] >= start)]
    if end is not None:
        hits = hits[hits["filing_date"] <= end]
    rows = []
    for row in hits.itertuples():
        docs = filing_documents(row.folder, row.accession)
        exhibits = docs[docs["type"].str.upper().str.startswith("EX-99") & docs["name"].str.lower().str.endswith((".htm", ".html"))]
        if exhibits.empty:
            continue  # results furnished some other way, such as a PDF
        rows.append({**row._asdict(), "exhibit": exhibits.iloc[0]["type"], "url": exhibits.iloc[0]["url"]})
    return pd.DataFrame(rows).drop(columns=["Index", "primary_document"], errors="ignore")


def latest_filing(ticker: str, form: str = "10-K", as_of: str | None = None) -> pd.Series | None:
    """The newest filing of one form type that existed at `as_of`."""
    history = filing_history(ticker)
    hits = history[history["form"] == form]
    if as_of is not None:
        hits = hits[hits["accepted"] <= pd.Timestamp(as_of, tz="America/New_York")]
    return None if hits.empty else hits.iloc[-1]


def company_facts(ticker: str, refresh: bool = False) -> pd.DataFrame:
    """Every XBRL fact the company has reported, one row per (concept, period, filing).

    `filed` is the day the fact became public. A restated number shows up as a
    second row with a later `filed`, so filtering on `filed <= as_of` gives the
    numbers as they were known then."""
    cik = ticker_table().loc[ticker, "cik"]
    facts = fetch_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", refresh)
    rows = []
    for taxonomy, concepts in facts["facts"].items():
        for concept, body in concepts.items():
            for unit, values in body["units"].items():
                for v in values:
                    rows.append({"concept": concept, "unit": unit, "start": v.get("start"), "end": v["end"],
                                 "value": v["val"], "fy": v.get("fy"), "fp": v.get("fp"), "form": v.get("form"),
                                 "filed": v["filed"], "accession": v["accn"]})
    table = pd.DataFrame(rows)
    for column in ("start", "end", "filed"):
        table[column] = pd.to_datetime(table[column])
    table["ticker"] = ticker
    return table


# --- HTML to text ------------------------------------------------------------------

TABLE_OPEN, TABLE_CLOSE = "[TABLE]", "[/TABLE]"


def _table_rows(table) -> list[str]:
    """One pipe-separated line per row, with the currency and bracket cells filings scatter put back together."""
    lines = []
    for tr in table.find_all("tr"):
        cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tr.find_all(["td", "th"])]
        merged = []
        for cell in (c for c in cells if c):
            if merged and (cell in (")", "%", ")%") or merged[-1] in ("$", "(", "$ (", "($")):
                merged[-1] += cell
            else:
                merged.append(cell)
        if merged:
            lines.append(" | ".join(merged))
    return lines


def _is_data_table(lines: list[str]) -> bool:
    """A table of figures, not a table used for page layout."""
    numeric = sum(bool(re.search(r"\d", cell)) for line in lines for cell in line.split(" | ")[1:])
    return len(lines) >= 3 and numeric >= 4


def html_to_text(html: str, tables: str = "markdown") -> str:
    """Readable text from filing HTML.

    tables="markdown" keeps each data table as a block of pipe-separated rows
    between [TABLE] and [/TABLE]; tables="drop" removes data tables and keeps
    the prose. Layout tables, which filings use for bullets and headings, are
    always flattened to text."""
    if "<TEXT>" in html[:2000]:  # exhibits open with an SGML header: type, sequence, file name
        html = html.split("<TEXT>", 1)[1]
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head", "title", "ix:header"]):
        tag.decompose()
    for table in reversed(soup.find_all("table")):  # innermost first
        lines = _table_rows(table)
        if _is_data_table(lines):
            block = "" if tables == "drop" else f"\n\n{TABLE_OPEN}\n" + "\n".join(lines) + f"\n{TABLE_CLOSE}\n\n"
        else:
            block = "\n" + "\n".join(line.replace(" | ", " ") for line in lines) + "\n"
        table.replace_with(NavigableString(block))
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.append("\n")
    text = soup.get_text().replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
