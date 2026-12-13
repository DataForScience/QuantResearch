# LLMs for Quant Research

![GitHub](https://img.shields.io/github/license/DataForScience/QuantResearch)
[![Twitter @data4sci](https://img.shields.io/twitter/follow/data4sci)](https://twitter.com/intent/follow?screen_name=data4sci)
![GitHub top language](https://img.shields.io/github/languages/top/DataForScience/QuantResearch)
![GitHub repo size](https://img.shields.io/github/repo-size/DataForScience/QuantResearch)
![GitHub last commit](https://img.shields.io/github/last-commit/DataForScience/QuantResearch)

[![Graphs For Science](https://img.shields.io/badge/Graphs_For_Science-Subscribe-blue)](https://graphs4sci.substack.com/)
	[![Data Science Briefing](https://img.shields.io/badge/Sunday_Briefing-Subscribe-blue)](https://data4science.ck.page/a63d4cc8d9)

### Code and notebooks for the workshop [LLMs for Quant Research: Build Text Signals & Research Agents You Can Trust](https://luma.com/oiek9sja) by Data For Science.

Build financial research tools that extract signals from earnings releases, answer questions about SEC filings with verifiable sources, run research agents under tight controls, and test whether any of it adds value without leaking the future into the past.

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

**Model access.** The notebooks call Claude through the Anthropic API. Sign in with `ant auth login`, or set `ANTHROPIC_API_KEY`. Every model answer used in the saved runs ships in `data/llm_cache_*.jsonl`, so the notebooks replay without a key; a key is needed only when you change a prompt, a model, or the data, and for the one live citations demo at the end of notebook 2. Notebooks 1, 2, and 4 also run on OpenAI or a local model: set `LLM_PROVIDER=openai` or `LLM_PROVIDER=selfhosted` with `LLM_BASE_URL` and `LLM_MODEL` (see `llm_client.py`).

**Data.** Everything comes from free public sources: SEC EDGAR (filings, XBRL facts) and Yahoo Finance (prices). The processed files ship in `data/`. Notebook 2 downloads sixteen 10-K filings from EDGAR on its first run and caches them in `data/edgar/`. EDGAR asks for a contact in the User-Agent: set `SEC_USER_AGENT="Your Name you@example.com"`.

## Schedule (4 hours)

| Time | Notebook | What you build |
|---|---|---|
| 0:00 | Welcome and setup | Environment, API access, the plan |
| 0:10 | [01. Financial Text Signals](01.%20Financial%20Text%20Signals.ipynb) | Earnings releases from EDGAR with public timestamps, identity masking, FinBERT baseline, LLM extraction of sentiment, guidance changes, and risk flags with verbatim evidence, scored on the golden set |
| 1:05 | Break | |
| 1:15 | [02. RAG for Financial Research](02.%20RAG%20for%20Financial%20Research.ipynb) | 10-K parsing that keeps tables, point-in-time hybrid retrieval, query expansion, answers with validated citations, abstention, grading against XBRL |
| 2:05 | Break | |
| 2:15 | [03. Research Agents](03.%20Research%20Agents.ipynb) | Tools for filings, prices, and Python, a policy with access control, spending limit, and human approval, an audit log, grounding checks, the memory leak tools cannot stop, an agent test suite |
| 3:05 | Break | |
| 3:10 | [04. Evaluation and Backtesting](04.%20Evaluation%20and%20Backtesting.ipynb) | Point-in-time alignment, tone level against tone surprise, information coefficients, a validity check against the announcement reaction, incremental-information tests, look-ahead tests for the model itself, walk-forward backtesting with an embargo, a run manifest |
| 3:55 | Wrap-up | The [pre-deployment checklist](CHECKLIST.md) |

Run the notebooks in order: notebook 1 writes the signals notebook 4 tests, and notebook 2 writes the index notebook 3 searches.

## What is in the repository

| File | Purpose |
|---|---|
| `01` to `04` `.ipynb` | The four workshop notebooks, saved with their outputs |
| `CHECKLIST.md` | Pre-deployment checklist: data leakage, evidence quality, incremental value, reproducibility, agent controls |
| `data/golden_extraction.csv` | About 200 labelled passages for sentiment, guidance, and risks. Drafted by a model to a written rubric, with a `reviewed` column for your corrections |
| `build_golden.py` | Rebuilds the golden set: seeded stratified sample, rubric, labelling |
| `edgar.py` | EDGAR access: filing history with acceptance timestamps, exhibits, XBRL facts, HTML to text with tables |
| `workshop.py` | Universe, cached loaders for releases and prices, masking, label space |
| `research_tools.py` | Point-in-time hybrid search index over filings |
| `llm_client.py` | One client for Anthropic, OpenAI, and self-hosted models, with cost accounting and a replay cache |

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