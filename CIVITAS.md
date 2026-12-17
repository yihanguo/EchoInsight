# EchoInsight · API-driven PDF analytics

The PDF runner requires an explicit provider. The only offline mode is a strict replay of recorded responses. There is no keyword fallback, session agent, document-specific calculator or preset business question. The existing CSV workflow in `run_v2.py` remains available.

## 1. Install on macOS or Linux

From a fresh checkout, use Python 3.10 or newer. Run commands in Bash or Zsh.

```bash
git clone --branch civitas-extension --single-branch https://github.com/yihanguo/EchoInsight.git
cd EchoInsight
python3 -m venv "$HOME/.venvs/echoinsight"
source "$HOME/.venvs/echoinsight/bin/activate"
python -m pip install -r requirements-civitas.txt
PYTHONPATH=src python -m unittest discover -s tests -v
```

For an existing checkout, run `git fetch origin`, `git switch civitas-extension` and `git pull --ff-only origin civitas-extension`. Keep your own edits safe before switching. The tests simulate model responses and make no paid requests.

Scans need Tesseract with English data. On macOS with Homebrew, use `brew install tesseract`. The default `--ocr auto` uses OCR selectively. With `--ocr never`, inspect the page exceptions before interpreting the result. OCR-only amounts cannot enter arithmetic.

## 2. Select an API

Use the model ID available to your API account. The Python prompts below work in an interactive terminal. They keep the key out of the command history. No .env loader is required. Do not enter a key in a chat, a Git commit or the model argument.

```bash
export OPENAI_API_KEY="$(python -c 'from getpass import getpass; print(getpass("OpenAI API key: "))')"
printf 'OpenAI model ID with JSON support: '
read -r ECHO_GPT_MODEL
export ECHO_GPT_MODEL
```

Use one route throughout a run. For another provider, replace the environment names and the `--provider` value. A direct `--model` value overrides the corresponding model environment variable.

| Provider | Key | Model ID | Transport |
| --- | --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | `ECHO_GPT_MODEL` | OpenAI Responses |
| `anthropic` | `ANTHROPIC_API_KEY` | `ECHO_CLAUDE_MODEL` | Claude Messages |
| `qwen` | `DASHSCOPE_API_KEY` | `ECHO_QWEN_MODEL` | DashScope Chat Completions |
| `deepseek` | `DEEPSEEK_API_KEY` | `ECHO_DEEPSEEK_MODEL` | DeepSeek Chat Completions |
| `grok` | `XAI_API_KEY` | `ECHO_GROK_MODEL` | xAI Responses |
| `legacy` | `MODELSCOPE_API_KEY`, `BIGMODEL_API_KEY` or `ARK_API_KEY` | `--model` with a [registry alias](config/model_registry.json) | Original registered host |

Qwen also needs `DASHSCOPE_BASE_URL`, the region-matched compatible-mode base ending in `/compatible-mode/v1`. Use the endpoint for your own workspace. The direct Anthropic route calls Messages. The separate Claude Code SDK runtime is outside this runner. HTTP contract tests use mocked responses. A live account must accept the chosen endpoint, JSON settings and output budget. Authentication errors, refusals, truncation and transport failures never select a different provider.

## 3. Run all stages on one page first

Use only sources approved for processing by the provider. The model receives extracted passages, table context, proposed facts and stage prompts. It has no access to the repository or the PDF file itself.

```bash
mkdir -p data
curl -fL 'https://s2.q4cdn.com/423278413/files/doc_financials/2025/ar/cvco_fy25_annual_report.pdf' -o data/cavco.pdf

python run_civitas.py data/cavco.pdf --provider openai --pages 40 \
  --sample-size 16 --max-features 4 --max-calls 50 --record-calls
```

`--pages` uses physical page numbers starting at 1 and accepts selections like `17-18,21`. `--sample-size` controls initial feature proposals. Classification and coverage checks still process **all selected records**. `--max-features` caps the shared catalog. `--objective` optionally supplies decision context to the planner only. Omit it to observe proactive discovery.

Progress and the run directory appear on stderr at startup. A successful process prints the run directory on stdout. Each invocation creates a new private directory under `results_civitas/`. Open `report.html` and expand its evidence and checks. A run with a valid empty plan shows no findings.

## 4. Process a full PDF and control cost

Omit `--pages`. Each PDF in a multi-file invocation is isolated. The following full run has **no call cap**. A large PDF can take thousands of API requests and incur substantial charges. Set a provider budget or use `--max-calls` and resume in batches.

```bash
python run_civitas.py data/cavco.pdf --provider openai \
  --sample-size 16 --max-features 8 --seed 0 --record-calls
```

For scale, a local parsing check of the linked 100-page edition produced 1,793 records, 449 V2 chunks and 321 numeric extraction batches. With one accepted feature batch and one validation pass over all chunks, classification, validation and facts alone would take about 1,219 requests. This estimate excludes proposals, expansions, additional validation, analytics and transport retries. No provider usage or quality is inferred from these counts.

A bounded alternative for a new full-document run follows. When the cap is exhausted the command exits nonzero. A failed run retains the event log, partial files and successful recorded calls. Use the directory printed at startup for the next command.

```bash
python run_civitas.py data/cavco.pdf --provider openai --max-features 8 \
  --max-calls 100 --record-calls
```

Set `RUN` to **your own prior directory**. Keep the same PDF bytes, provider, model, OCR setting, sample, feature limit, seed, page selection and objective. Resume checks recorded input hashes, reuses matching responses once each and calls the API for misses. For another continuation, use the newest directory. Each resumed run with `--record-calls` carries forward the reused responses.

```bash
RUN=results_civitas/REPLACE_WITH_RUN_ID
python run_civitas.py data/cavco.pdf --provider openai --max-features 8 \
  --resume-from "$RUN" --max-calls 100 --record-calls
```

`--max-calls` limits new logical model requests per document. One transient HTTP retry may occur on a 429 or server error. A call cap is not a dollar cap. Use `manifest.json` to inspect actual HTTP attempts and reported tokens.

### Replay the completed single-page example

Use the original page run directory. This mode does not need a key, never contacts a provider and stops if a request or reply is missing or damaged. The same PDF is required. Earlier local-baseline traces do not implement this format.

```bash
RUN=results_civitas/REPLACE_WITH_PAGE_RUN_ID
python run_civitas.py data/cavco.pdf --provider openai --pages 40 \
  --sample-size 16 --max-features 4 --replay-from "$RUN"
```

## 5. Inspect decisions and failures

`trace.jsonl` is always written incrementally. `--record-calls` adds private `calls.jsonl` with instructions, evidence payloads and normalized JSON replies. It excludes authorization headers and raw provider envelopes. Even without that flag, artifacts can include source content. Do not publish your run directory. The default output path and `data/` are ignored by Git.

| Question | Files to inspect |
| --- | --- |
| What was sent, what returned and what did it cost? | `run.json`, `trace.jsonl`, optional `calls.jsonl`, final `manifest.json`. HTTP attempts and logical calls are distinct. Missing usage remains explicit. |
| Which source was analyzed? | `snapshot/manifest.json` pins file and catalog digests. `pages.jsonl`, `blocks.jsonl`, `exceptions.jsonl` and `records.jsonl` in the snapshot preserve physical provenance. |
| Was the feature sampled, validated and backfilled? | In `snapshot/` inspect `sample_map.jsonl`, `candidates.jsonl`, `catalog.json`, `decisions.jsonl` and `gaps.jsonl`. Unknown classifications and null sentiment remain explicit. |
| How did a measurement reach a question? | `snapshot/facts.jsonl` holds raw token locations, normalized values, scopes, evidence IDs, sign cues and precision. `feature_evidence.jsonl` and `profile.json` show the evidence graph and bounded planner input. |
| Why did the agent select or skip a question? | `proposals.jsonl` retains rejection reasons. `questions.jsonl` stores selected questions, business decisions, counterchecks and parent IDs. `criteria.json` freezes the compiled checks. |
| Was an answer verified? | `tasks.jsonl`, `results.jsonl`, `verdicts.jsonl` and `findings.jsonl` map action, calculation, draft, criterion verdicts and released card. `review_queue.jsonl` records unresolved prerequisites for future investigation. No human ratings are required. |

With `RUN` set as above, inspect the trace during execution or after completion.

```bash
tail -f "$RUN/trace.jsonl"
# Press Ctrl-C to stop tailing. Run these after the pipeline finishes.
python -m json.tool "$RUN/manifest.json"
python -m json.tool --json-lines "$RUN/questions.jsonl"
python -m json.tool --json-lines "$RUN/findings.jsonl"
open "$RUN/report.html"  # macOS
```

## 6. How questions reach the report

1. [Ingestion](src/echoinsight/civitas/ingest.py) extracts text and tables. [PDF discovery](src/echoinsight/civitas/discovery.py) drives the original `MasterAgent` catalog initialization, routing and dynamic generation, `ClassifyAgent.classify_one`, `ValidationAgent.validate` and the V2 candidate filter. PDF adapters replace the product prompts, preserve verbatim spans and batch API calls. Late additions are checked against earlier records. Two bounded expansion passes include a final validation.
2. [Fact extraction](src/echoinsight/civitas/facts.py) asks the model to identify measurements in supplied source tokens. Python validates references, normalizes scale and direction, separates suppression from zero and holds conflicting facts. The immutable snapshot closes before planning.
3. [The planner](src/echoinsight/analytics/__init__.py) sees up to four example records per accepted feature and 60 selected facts. It proposes up to five questions. At most three enter investigation. A narrower question receives its own ID. Missing evidence can leave the parent unresolved.
4. [The controller](src/echoinsight/civitas/analytics.py) combines mandatory requirements with model-selected predicates and semantic rubrics. Each frozen contract contains a snapshot ID and a digest. Unknown operations, arbitrary thresholds, unsupported requirements and changed scopes cannot be approved.
5. [Numeric tools](src/echoinsight/analytics/tools.py) support lookup, comparison, difference, sum, ratio, share and reconciliation. Python independently recomputes results before release. An evidence-only question uses cited records. A model never executes code or writes chart data.
6. A model drafts a claim with value placeholders and selects a permitted view. A separate judge request checks each semantic criterion. The same configured model handles these requests. A gap can trigger one targeted claim revision or additional evidence retrieval per turn, up to two turns. Failing results are withheld. [Rendering](src/echoinsight/civitas/report.py) binds the verified values to local tables or bars.

`complete` and `partial` describe page processing. `SUPPORTED` means the implemented checks passed for one question. A missed topic, incorrect model interpretation or incomplete business coverage is still possible. Whole-document runs can omit facts from the planner context. Inspect the recorded profile, rejected proposals and coverage gaps before drawing conclusions about a model's performance.
