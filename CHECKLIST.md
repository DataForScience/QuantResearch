# Pre-deployment checklist

For any LLM-derived signal or research agent, before it informs a decision. Answer every item with evidence: a number, a file, or a cell. "We think so" is a no. Notebook 4 computes the items marked (auto) from the current run.

## 1. Data leakage

- [ ] Every signal is keyed on the time it became public (EDGAR `accepted`), not on a filing or report date. (auto)
- [ ] The first price used is the first one after that time. The announcement-window return is never part of the label. (auto)
- [ ] Thresholds, ranks, scalers, and model fits use only data from before each decision. (auto)
- [ ] Training labels are fully realized before the test window starts (embargo at least as long as the holding period). (auto)
- [ ] Retrieval and agent tools take the as-of date from configuration, never from the model, and filter before ranking.
- [ ] Company identity is masked before extraction, and the raw-text signal is kept as a canary. (auto)
- [ ] The signal has been evaluated on events after the model's training cutoff, and that result is reported separately. (auto)
- [ ] Fundamentals are as first reported (`filed` date), not restated values.
- [ ] The universe is the one that existed on each date. No survivorship. (auto: fails in the workshop data by construction)
- [ ] Prices are adjusted consistently, and delisted names are present with their final returns.

## 2. Evidence quality

- [ ] Extraction output is validated against a schema, with closed label sets.
- [ ] Every extracted label and every generated claim carries a verbatim quote, and the share found in the source is tracked. (auto)
- [ ] Generated answers cite a retrieved chunk, and citations are checked in code: chunk exists, quote is verbatim, numbers are grounded.
- [ ] The system can abstain, and abstention has been tested with unanswerable questions.
- [ ] A golden set exists, has been reviewed by a person, and the reviewed share is reported with every score. (auto)
- [ ] Rare classes that matter (guidance raised, guidance lowered) have enough examples to measure, and scores are reported per class against a majority baseline.
- [ ] Numeric answers are graded against an independent source (XBRL), with retrieval failures separated from reading failures.
- [ ] Agent reports are checked against tool results. Numbers no tool returned are flagged.
- [ ] Text from documents and tools is treated as data. Injected instructions have been tested.

## 3. Incremental value

- [ ] The signal is compared with cheap baselines on the same events: FinBERT or a dictionary, the announcement return, momentum.
- [ ] Information coefficients are reported by horizon with t-statistics, not as one best number.
- [ ] A regression with the baselines as controls shows what the signal adds. (auto)
- [ ] The backtest is walk-forward, after costs, with a stated holding period and turnover.
- [ ] A confidence interval for the Sharpe ratio is reported, and it excludes zero. (auto)
- [ ] Every variant tried is counted, and the best result clears the multiple-testing hurdle. (auto)
- [ ] Model cost and latency per signal are known and are small next to the expected value of the signal.
- [ ] Capacity and liquidity of the names traded have been considered.

## 4. Reproducibility

- [ ] Data files, LLM response caches, model ID, seed, and parameters are recorded in a manifest with hashes. (auto)
- [ ] The run reproduces from caches with no model calls. (auto)
- [ ] The model ID is pinned, and its training cutoff is recorded.
- [ ] Prompts, schemas, and the labelling rubric are under version control.
- [ ] Package versions and the code commit are recorded.
- [ ] A model upgrade triggers a rerun of the golden set, the agent test suite, and the leakage tests.

## 5. Operating controls for agents

- [ ] Tools, approvals, budget, step limit, and as-of date are set in one policy object that a reviewer can read.
- [ ] Spend is computed from provider usage and enforced by the loop, not by the prompt.
- [ ] Tools that run code or change anything need human approval. Model-written code runs in an isolated environment.
- [ ] Every tool call is logged with its input, status, and cost.
- [ ] A test suite with computable checks runs on every change to prompts, tools, or model.
