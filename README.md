# LLMs for Quant Research: Build Text Signals & Research Agents You Can Trust

![GitHub](https://img.shields.io/github/license/DataForScience/QuantResearch)
[![Twitter @data4sci](https://img.shields.io/twitter/follow/data4sci)](https://twitter.com/intent/follow?screen_name=data4sci)
![GitHub top language](https://img.shields.io/github/languages/top/DataForScience/QuantResearch)
![GitHub repo size](https://img.shields.io/github/repo-size/DataForScience/QuantResearch)
![GitHub last commit](https://img.shields.io/github/last-commit/DataForScience/QuantResearch)

[![Data For Science](https://img.shields.io/badge/Data_For_Science-Subscribe-blue)](https://data4sci.substack.com/)
[![Data Science Briefing](https://img.shields.io/badge/Data_Science_Briefing-Subscribe-blue)](https://data4sci.com/newsletter)
[![AI Engineering Cookbook](https://img.shields.io/badge/AI_Engineering_Cookbook-Coming_2027-orange)](https://www.data4sci.com/book/)

### Code and slides to accompany the four hour hands-on workshop [LLMs for Quant Research](https://luma.com/oiek9sja) by Data For Science.

A language model reads an earnings release and calls it bullish. Did it read the text, or did it remember what the stock did next?

In four hours we build financial research tools and then try to break them: signals extracted from earnings releases, answers about SEC filings with sources you can verify, research agents that run under tight controls, and a backtest that checks whether any of it adds value without leaking the future into the past.

The universe is fifty large US companies. The text is 1,247 earnings press releases filed with the SEC from January 2021 to November 2026 and sixteen 10-K annual reports from eight of those companies. Everything comes from free public sources: SEC EDGAR for filings and XBRL facts, Yahoo Finance for prices. Extraction runs on `claude-haiku-5-5` and the research agent on `claude-opus-5-5`. Every model answer from the saved runs ships in `data/llm_cache_*.jsonl`, so you can follow the whole workshop without an API key.

## Go deeper: the AI Engineering Cookbook

<a href="https://www.data4sci.com/book/"><img src="https://data4sci.com/assets/book/ai-engineering-cookbook-cover.jpg" alt="Cover of AI Engineering Cookbook by Bruno Gonçalves" width="200" align="right"></a>

The building blocks of this workshop get the long treatment in the [**AI Engineering Cookbook**](https://www.data4sci.com/book/) (Pearson, coming 2027): eighteen end-to-end recipes for building AI systems that hold up in production.

Each chapter takes one real problem and builds a working solution in Python, with real data, code and an evaluation harness. The eight parts go from a single structured LLM call through RAG, pipelines, tool-using agents and multi-agent systems to self-hosting and fine-tuning. The book is framework-agnostic and everything runs on a laptop.

[**Get notified at launch**](https://www.data4sci.com/book/). Pre-order links go out through the [Data Science Briefing](https://data4sci.com/newsletter) newsletter.

<br clear="right">

## Setup

Install [uv](https://docs.astral.sh/uv/) if you don't have it yet:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Install dependencies and launch Jupyter:

```bash
uv sync
uv run jupyter notebook
```

The notebooks call Claude through the Anthropic API, and replay from the cache without a key. You need a key only when you change a prompt, a model, or the data, and for the one live citations demo at the end of notebook 2. Before starting Jupyter:

```bash
export ANTHROPIC_API_KEY=...                           # or sign in with `ant auth login`
export SEC_USER_AGENT="Your Name you@example.com"      # EDGAR asks for a contact on every request
```

Notebooks 1, 2, and 4 also run on OpenAI or a local model: set `LLM_PROVIDER=openai` or `LLM_PROVIDER=selfhosted` with `LLM_BASE_URL` and `LLM_MODEL` (see `llm_client.py`). The model settings can also live in a `.env` file in the repository folder.

The processed data ships in `data/`. Notebook 2 downloads the sixteen 10-K filings from EDGAR on its first run and caches them in `data/edgar/`.

## Schedule (4 hours)

| Time | # | Notebook | What you build |
|------|---|----------|----------------|
| 0:00 |   | Welcome and setup | Environment, API access, the plan |
| 0:10 | 1 | [Financial Text Signals](01.%20Financial%20Text%20Signals.ipynb) | Earnings releases from EDGAR with public timestamps, identity masking, a FinBERT baseline, LLM extraction of sentiment, guidance changes, and risk flags with verbatim evidence, scored on the golden set |
| 1:05 |   | Break | |
| 1:15 | 2 | [RAG for Financial Research](02.%20RAG%20for%20Financial%20Research.ipynb) | 10-K parsing that keeps the tables, point-in-time hybrid retrieval, query expansion, answers with validated citations, abstention, grading against XBRL |
| 2:05 |   | Break | |
| 2:15 | 3 | [Research Agents](03.%20Research%20Agents.ipynb) | Tools for filings, prices, and Python, a policy with access control, a spending limit, and human approval, an audit log, grounding checks, the memory leak tools cannot stop, an agent test suite |
| 3:05 |   | Break | |
| 3:10 | 4 | [Evaluation and Backtesting](04.%20Evaluation%20and%20Backtesting.ipynb) | Point-in-time alignment, tone level against tone surprise, information coefficients, a validity check against the announcement reaction, incremental-information tests, look-ahead tests for the model itself, walk-forward backtesting with an embargo, a run manifest |
| 3:55 |   | Wrap-up | The [pre-deployment checklist](CHECKLIST.md) |

Run the notebooks in order: notebook 1 writes the signals notebook 4 tests, and notebook 2 writes the index notebook 3 searches.

## Repository layout

```
.
├── 01. Financial Text Signals.ipynb ... 04. Evaluation and Backtesting.ipynb
├── CHECKLIST.md               Pre-deployment checklist: data leakage, evidence quality, incremental value and more
├── llm_client.py              One client for Anthropic, OpenAI, and self-hosted models, with cost accounting and a replay cache
├── edgar.py                   EDGAR access: filing history with acceptance timestamps, exhibits, XBRL facts, HTML to text with tables
├── workshop.py                The universe, cached loaders for releases and prices, masking, the label space
├── research_tools.py          Point-in-time hybrid search index over filings (BM25 and embeddings, fused)
├── build_golden.py            Rebuilds the golden set: seeded stratified sample, rubric, labelling
├── data/
│   ├── earnings_releases.parquet  1,247 earnings press releases with the time EDGAR accepted each one
│   ├── prices.parquet         Daily prices for the fifty tickers and SPY, from December 2019
│   ├── golden_extraction.csv  199 labelled passages for sentiment, guidance, and risks
│   ├── finbert_scores.parquet The FinBERT baseline score for every release
│   ├── signals.parquet        Written by notebook 1: tone, guidance, and risk flags per release
│   ├── filing_chunks.parquet  Written by notebook 2: 6,759 prose and table chunks from the 10-Ks
│   ├── filing_embeddings.npy  Written by notebook 2: one embedding per chunk
│   ├── run_manifest.json      Written by notebook 4: commit, seed, models, universe
│   ├── llm_cache_*.jsonl      Every model answer from the saved runs, one file per notebook plus the golden set
│   └── edgar/                 Raw EDGAR downloads. Not in the repository, created on first run
├── slides/                    Slide deck: LLMs for Quant Research (PDF)
└── d4sci.mplstyle             Matplotlib style used for all figures
```

## The golden set

`data/golden_extraction.csv` holds 199 passages from the releases, labelled for sentiment, guidance, and risks. The labels were drafted by `claude-opus-5-5` to a written rubric and none has been checked by a person yet: the `reviewed` column is there for your corrections, and notebook 1 reports the reviewed share next to every score. To redraw the sample or change the rubric:

```bash
uv run python build_golden.py
```

## A note on the data

Earnings call transcripts are copyrighted and have no free official source. The workshop uses the press release each company attaches to its 8-K (Item 2.02, Exhibit 99.1), which is public domain, lands at the same moment as the call, and carries the same results, guidance, and management quotes. Every method applies unchanged to transcripts you are licensed to use.

Nothing here is investment advice. The universe is fifty large companies chosen today, the sample is short, and notebook 4 shows the signals do not clear the bar. That is the point of testing them.

## Author

<table border="0">
 <tr>
	<td>
	  <img src="data/bgoncalves.png" alt="Bruno Gonçalves" width="150" height="150" style="border-radius: 50%; object-fit: cover;">
	</td>
	<td>
	  <h2>Bruno Gonçalves</h2>
	  <h3>Data For Science, Inc.</h3>
	  <p>
			Web: <a href="http://www.data4sci.com/">www.data4sci.com</a><br>
			Twitter/X: <a href="https://twitter.com/bgoncalves">@bgoncalves</a><br>
			LinkedIn: <a href="https://www.linkedin.com/in/bmtgoncalves/">@bmtgoncalves</a><br>
			Email: <a href="info@data4sci.com">info@data4sci.com</a><br>
			Schedule a Call: <a href="https://data4sci.com/call">https://data4sci.com/call</a>
	  </p>
	</td>
 </tr>
</table>