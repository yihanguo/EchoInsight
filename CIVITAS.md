# EchoInsight · PDF and analytics baseline

Run a financial report or housing study through page extraction, feature discovery and a private, offline HTML report. The original review entry point, `run_v2.py`, is unchanged. Start with one physical page to see how a table, its commentary and its source links travel together.

## Run the example

Use Python 3.10 or newer. Scanned pages also need Tesseract with English language data. Use `--ocr never` on text-only installations to record pages needing OCR.

```bash
python -m pip install -r requirements-civitas.txt
mkdir -p data
curl -fL 'https://s2.q4cdn.com/423278413/files/doc_financials/2025/ar/cvco_fy25_annual_report.pdf' -o data/cavco.pdf
python run_civitas.py data/cavco.pdf --pages 40 --max-features 4
python run_civitas.py data/cavco.pdf --max-features 12
PYTHONPATH=src python -m unittest discover -s tests -v
```

Each command prints a new directory under `results_civitas/`. Open `report.html` and expand the citations and checks. Omitting `--pages` processes every physical page. Use `--pages 17-18,21` for subsets. Several paths create separate runs. The private page cache under `--out` can resume extraction after an interruption. A new invocation reruns discovery and analytics.

## Two ways to discover features

**Local** is the default. It extracts verbatim English phrases, prioritizes numeric context and checks literal matches. Its gaps include boilerplate and unmatched phrases. A phrase match indicates a document reference. It cannot establish business importance, unique individuals or causality.

**Model** uses an explicit route, model ID and environment credentials. Only send material approved for that provider. Whole reports can require many paid calls because classification covers every record. Start small.

```bash
# Set OPENAI_API_KEY and ECHO_GPT_MODEL outside the repository.
python run_civitas.py data/cavco.pdf --pages 40 --provider openai --max-features 4
```

| Route | Credential variable | Model selection |
| --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | `ECHO_GPT_MODEL` or `--model` |
| `anthropic` | `ANTHROPIC_API_KEY` | `ECHO_CLAUDE_MODEL` or `--model` |
| `qwen` | `DASHSCOPE_API_KEY` | `ECHO_QWEN_MODEL` or `--model`, plus `DASHSCOPE_BASE_URL` ending in `/compatible-mode/v1` |
| `deepseek` | `DEEPSEEK_API_KEY` | `ECHO_DEEPSEEK_MODEL` or `--model` |
| `grok` | `XAI_API_KEY` | `ECHO_GROK_MODEL` or `--model` |
| `legacy` | `MODELSCOPE_API_KEY`, `BIGMODEL_API_KEY` or `ARK_API_KEY` | `--model` with a [registry alias](config/model_registry.json) |

HTTP contract tests mock responses. Endpoint access and JSON capability depend on the chosen account and model. The Anthropic route uses Messages. There is no Claude Code shell. Provider errors end the run without switching models. For a local harness, pass `model_factory(provider, model_id, emit)` to `run_civitas.run`. The returned object exposes `model_id` and `generate(stage, instruction, payload) -> dict`.

## Read the trace

| Question | Artifacts and implementation |
| --- | --- |
| Which page produced this number? | [Ingestion](src/echoinsight/civitas/ingest.py) writes `pages.jsonl` and `records.jsonl` with 1-based page numbers, coordinates, text, record IDs, revisions and extraction method. `manifest.json` holds source SHA-256 and output hashes. |
| Which evidence was sampled, classified or missed? | [Discovery](src/echoinsight/civitas/discovery.py) reuses V2 MasterAgent chunking. The PDF prompts and validators preserve verbatim support and omit sentiment. See `discovery.sample`, `candidates.jsonl`, `catalog.json`, `decisions.jsonl` and `gaps.jsonl`. A late feature triggers backfill. Expansion stops at two passes or the feature budget. |
| Why did the system ask this? | [Analytics](src/echoinsight/civitas/analytics.py) recognizes specific disclosure layouts and ranks topics by distinct supported records. The model can prioritize checks and propose one additional qualitative question tied to a validated passage. It can abstain. No generated Python or SQL runs. |
| Which obligations were checked? | `questions.jsonl` stores question IDs, parent links and criteria hashes. `facts.jsonl` stores typed operands. `analytics.incomplete` can trigger one focused discovery pass in `focused.json`. A scoped feature does not increase document-wide counts. Missing entity keys block rates. Failed checks withhold the chart. A configured model can veto an interpretation. |
| What was published locally? | `findings.jsonl` includes claims, values, status, checks and source references. [Report](src/echoinsight/civitas/report.py) uses those same values for tables and bars. HTML includes a trace preview and up to eight excerpts per card. `trace.jsonl` holds the full sequenced event log including model call hashes and failures. |
| Did the process finish? | `complete` means every requested page produced records. `partial` flags empty pages or missing OCR. `failed` records an exception. These states describe processing only. An individual result can remain `UNRESOLVED`. |

Keep all outputs private, including cache, decision spans and excerpts. Default output paths are ignored by Git. The baseline collects traces without human ratings or a quality score. Inspect misses, false links and unsupported questions before selecting an evaluation protocol.

## Real documents to try

| Source | Physical pages | Built-in investigation |
| --- | --- | --- |
| [Cavco FY2025](https://s2.q4cdn.com/423278413/files/doc_financials/2025/ar/cvco_fy25_annual_report.pdf#page=40) | 40, 96 | [Reconcile](src/echoinsight/civitas/revenue.py) the factory-built housing change to signed volume and price effects, then compare wholesale shares. The directly reported change and the two effects set a conditional rounding allowance. The duplicated balance on a different page is never added. |
| [D.R. Horton FY2025 SEC edition](https://www.sec.gov/Archives/edgar/data/882184/000088218425000116/DHI2025ARS.pdf#page=47) | 47 | [Compare](src/echoinsight/civitas/housing.py) closed-property revenue to rental segment revenue with other revenue included. |
| [HUD Choice Neighborhoods](https://www.huduser.gov/portal/sites/default/files/pdf/Choice-Neighborhoods-An-Evaluation-of-Outcomes-and-Neighborhood-Impact.pdf#page=211) | 211 | Show emergency repair response rates with their site and cohort denominators. Keep suppressed rates blank and reported zeroes visible. |
| [Housing Ombudsman](https://www.housing-ombudsman.org.uk/app/uploads/2025/06/Spotlight-report-on-repairs-and-maintenance-v2.pdf#page=17) | 17–18 | Follow a complaint to a labeled resident quotation. Avoid a population estimate. |
| [FinRegLab financing study](https://finreglab.org/wp-content/uploads/2024/12/FinRegLab_12-17-2024_Modernizing_Manufactured_Home_Financing.pdf#page=14) | 14 | Test a possible PDF handoff and incomplete applications. Unlinked quotations cannot establish a field-loss rate. The regression uses a synthetic pair. |

### Limits of this experiment

The layout readers support specific English disclosures on the same page. A changed heading, OCR-only table or ambiguous cell can leave a question absent or unresolved. Unrecognized layouts still go through discovery and can produce an evidence index. The index ignores topics dominated by exact repeated blocks and, in local mode, single words. The raw catalog preserves these for inspection. Source overlap alone is a weak signal for relevance. The optional model review uses the configured model and does not establish independent ground truth. No custom training, human annotation or performance benchmark is required for this run.
