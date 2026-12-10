# VeriClaim: traceable car-insurance claim triage

VeriClaim turns a car-insurance claim (form, policy, repair estimate, damage photos) into a decision that can be
checked line by line: covered, not covered, or sent to a human. Every decision cites the evidence it relies on
and the contract clauses (C-01 to C-05) it applies; a decision citing something that does not exist is rejected.

It runs fully offline: no LLM and no API key are needed. The image agent uses a small model we trained on the
VehiDE dataset; everything else is deterministic code.

The original hackathon brief is in [docs/hackathon-kit.md](docs/hackathon-kit.md) and [BRIEF.md](BRIEF.md).

**Report (PDF):** [`VeriClaim-report.pdf`](VeriClaim-report.pdf), source `docs/report.html`.

## Quick start

Python 3.12. A GPU is optional (CPU works; the first photo takes about 2 s while the model loads).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU-only PyTorch, about 200 MB
pip install -r requirements.txt
python -m pytest                           # run the test suite
python -m vericlaim.demo                   # normal, suspicious and degraded case, step by step
streamlit run app/portal.py                # review queue for humans + results dashboard
python -m eval.run_eval --pipeline real --split test-split   # metrics -> results/metrics.json
python -m eval.report results/metrics.json                   # readable summary -> results/metrics.md
python -m eval.run_perturbations --split test-split          # robustness -> results/perturbations-test-split.md
```

Skip the first `pip install` line only if you have an NVIDIA GPU and want the CUDA build (about 2.5 GB, pulled
by `requirements.txt`). Without PyTorch at all, the pipeline still runs: the image agent falls back to fixed mock
answers, and the one test that needs the model is skipped.

Other commands:

```bash
python -m vericlaim.orchestrator data/synthetic-dataset CLM-SYN-003     # one claim, full JSON output
python -m vericlaim.demo --split test-split CLM-TST-011 CLM-TST-014     # any claims, readable
python -m vericlaim.agents.image_agent data/sample-claim/damage-left-side.svg
```

`.env` is optional and never committed (see `.env.example`). Set `LLM_API_KEY`, `LLM_MODEL` and
`VERICLAIM_VISION=llm` only to try the LLM image backend instead of the local model.

## How it works

```text
claim + policy + attachments
        |
   Orchestrator (code)  -- validates input, runs specialists in parallel, records every failure
        |
   +----------------+------------------+-----------------+
   Form agent        Estimate agent      Image agent
   form + policy     .txt/.pdf estimate  damage photos (local EfficientNet-B0)
   +----------------+------------------+-----------------+
        |
   EvidenceStore  (typed: contracts/evidence-store.schema.json, vericlaim/models.py)
        |
   Fraud aggregator + consistency auditor (code)
        |
   BM25 search adds matching contract clauses to the EvidenceStore
        |
   Arbiter: reads the EvidenceStore only, applies clauses C-01..C-05
        |
   Citation check: every evidence ID and cited clause must be in this claim's store
        |
   Decision (results/example-decision.json)
        |
   French draft letter for review (PipelineResult.letter)
```

| Step | File | Deterministic or probabilistic |
| --- | --- | --- |
| Orchestration, retries, error states | `vericlaim/orchestrator.py` | deterministic |
| Form and policy extraction | `vericlaim/agents/form_agent.py` | deterministic |
| Estimate extraction | `vericlaim/agents/estimate_agent.py` | deterministic (pypdf text + regex) |
| Damage type from photos | `vericlaim/agents/image_agent.py`, `damage_model.py` | **probabilistic** (trained model) |
| Fraud signals, consistency | `vericlaim/fraud.py` | deterministic |
| Contract search with BM25 | `vericlaim/rag.py` | deterministic |
| Decision and citations | `vericlaim/arbiter.py` | deterministic |
| Draft letter | `vericlaim/letter.py` | deterministic templates |

The arbiter never opens a file: it receives the EvidenceStore only. A test deletes every raw file and
reaches the same decision from the stored JSON (`tests/test_orchestrator.py::test_arbiter_is_blind`).

### Try contract retrieval offline

From the repository root, activate your Python environment and run these searches.

```bash
python -m vericlaim.rag "collision"
python -m vericlaim.rag "collision damage effective dates"
python -m vericlaim.rag "deductible eligible repair amount"
```

1. `build_index` splits the synthetic Markdown contract at each clause heading.
   It keeps the clause ID for citation and indexes the title and full text.
2. `tokenize` lowercases the text and splits it into words and numbers. For example,
   `collision_damage` becomes two words. Queries use the same tokenizer.
3. `search` ranks clauses by matching terms. Rare words carry more weight, repeated
   hits have diminishing returns, and document length affects the score. Compare
   scores within one search. A score measures relevance to the query.
4. `claim_queries` builds a separate search for each issue. In CLM-SYN-001, the
   word "collision" alone also matches the short mechanical exclusion. Adding
   "damage effective dates" brings C-01 to the top. The deductible query finds C-05.
5. `retrieve` saves the best positive match per query in the EvidenceStore, including
   its exact text, source, clause ID, query and score. The arbiter applies the existing
   rules. If a required citation is missing, the pipeline clears the proposed payment
   and sends the claim to human review.

The queries and decision rules target this five-clause English policy. A new policy
needs a review of its terms, identifiers and rules. This example runs a single claim
with simulated image analysis:

```bash
VERICLAIM_MOCK=1 python -m vericlaim.demo CLM-SYN-001
```

Optional, only if needed: on macOS with Homebrew, `export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib` helps
Python find Cairo; with no network, `LITELLM_LOCAL_MODEL_COST_MAP=True` stops litellm from downloading its price table.

### Decision rules

1. Mechanical failure: **not covered** (C-02).
2. Fraud score at least 0.5: **undetermined, fraud review** (C-01, C-04). A signal is never presented as proof.
3. Missing or unusable evidence (no estimate, no photo, empty description, failed agent): **undetermined,
   human review** (C-03).
4. Collision inside the policy period with collision cover: **covered**. Eligible amount = lower of the declared
   amount and the estimate, minus the deductible, never below 0 (C-01, C-05). Image findings with confidence
   of at least 0.8 are cited as supporting evidence.
5. Otherwise: **not covered** (C-01).

### Fraud signals

Each signal cites its evidence. For scored claims, the rule is `1 - 0.95 × 0.4^n`, where
`n` counts the signals. Zero, one and two signals give 0.05, 0.62 and 0.85 respectively.
The review threshold is 0.5. These numbers measure rule strength and have no probability calibration.

* For a collision with missing evidence and no independent contradiction, the decision gives
  `fraud_risk="unknown"` and `fraud_score=null` (C-03). The EvidenceStore requires a numeric
  score, so `assessed=false` marks its zero as a placeholder. Display the risk label first.
* For mechanical failures we assume an estimate describing only recognizable body panels
  is unrelated. Its date, amount and zone stay in the store, with a note explaining the exclusion.
  Mechanical, mixed and unrecognized repairs still go through the checks. This heuristic
  uses a small French/English vocabulary. C-02 controls the coverage decision.

| Signal | Evidence compared |
| --- | --- |
| Incident outside the policy period | form date vs policy period |
| Estimate dated before the incident | estimate date vs form date |
| Estimate differs from the declared amount by more than 30% | estimate amount vs form amount |
| Damaged zone differs between sources | description vs estimate (vs image, if a confident zone is ever given) |

### Draft letters

Step 5 of the demo displays the French draft returned in `result.letter`. The draft uses the
arbiter's eligible amount after the deductible and cites the verified contract clauses.
For missing evidence, it requests the specific items the audit could not find. A fraud review
produces a neutral notice without internal scores or signals. Invalid inputs and rejected
citations leave the letter field empty (`null` in JSON). No letter is sent automatically.

```bash
VERICLAIM_MOCK=1 python -m vericlaim.demo CLM-SYN-001 CLM-SYN-002 CLM-SYN-003 CLM-SYN-004
python -m pytest -q tests/test_letter.py
```

### Error states

| State | When | Result |
| --- | --- | --- |
| `invalid_input` | missing claim fields, policy mismatch, unsupported file type | human review |
| `low_quality` | missing, empty or unreadable file | human review, C-03 |
| `extraction_failed` | estimate fields not found, scanned PDF without text, image model error | human review, C-03 |
| `citation_invalid` | decision cites an ID absent from the store or contract | decision rejected, human review |
| `needs_human_review` | ambiguous or risky case | human or fraud review |

The run always finishes: one failing agent never stops the others.

## Results

All numbers come from `python -m eval.run_eval` and `python -m eval.run_vision_eval`, committed in `results/`.

### Claims (full pipeline, local image model)

| Metric | Dev split (4 public cases) | Test split (16 held-out cases) |
| --- | ---: | ---: |
| Decision accuracy | 100% | 100% |
| Route accuracy | 100% | 100% |
| Invalid citation rate | 0% | 0% |
| Required clause citations found | 100% | 100% |
| Fraud risk level (low / high / unknown) | 100% | 100% |
| Fraud precision / recall | no labels | 100% / 100% (4 fraud, 9 not fraud) |
| False positives on the 3 "hard negative" cases | n/a | 0 |
| Eligible amount exact match | no labels | 100% (7 cases) |
| Latency p50 / p95 per claim | 24 ms / 2.2 s | 22 ms / 2.2 s |
| Cost per claim | 0 EUR | 0 EUR |

p95 latency is the first claim loading the image model; later claims take about 20 ms.
Details: [results/metrics.md](results/metrics.md), [results/metrics-dev.md](results/metrics-dev.md).

### Images (98 held-out VehiDE photos)

Damage-type accuracy **86.7%** (tear 64%, puncture 79%, the other classes 86-100%), 59 ms per photo, 0 EUR.
On all 2,322 VehiDE validation photos: mean average precision 0.86. Details:
[docs/image-model.md](docs/image-model.md).

### How to read these numbers

- **The test split is held out from tuning, but not independent.** The same team wrote the 16 test cases
  (`eval/make_test_split.py`) and the rules. 100% shows that the rules do what we designed them to do,
  not that they generalise. Cases written by someone who has not seen the rules would be a fairer test.
- **The fraud score is coarse.** Every fraud test case triggers exactly one signal (score 0.62), and every
  clean case none (0.05). Any threshold from 0.1 to 0.6 gives the same result; the sweep is in
  `results/metrics.json`.
- **Where false positives would come from in real data:** an estimate legitimately revised upward by more than
  30%, a claim filed just after a policy renewal recorded with the old dates, or a description naming the wrong
  side. All of these go to a human, never to an automatic refusal.

### Perturbation benchmark

`python -m eval.run_perturbations` damages every claim of a split in 10 known ways, on a temporary copy, and
checks each result against a rule taken from the contract (not from the pipeline's own output):

| Kind | Perturbations | Pass rule |
| --- | --- | --- |
| blocking | estimate deleted, photo removed, photo corrupted, estimate unreadable, scanned PDF without text, description emptied | no automatic payment; human review (C-03), or decline for a mechanical failure (C-02) |
| contradiction | incident moved before the policy start, estimate dated before the incident, declared amount = 2 x estimate | fraud review (C-04) |
| benign | declared amount +5% | same decision and route as expected |
| invalid | incident date removed | `invalid_input`, human review |

| Split | Perturbed runs | Robustness | Crashes |
| --- | ---: | ---: | ---: |
| Test (16 claims) | 158 | 100% | 0 |
| Dev (4 claims) | 33 | 100% | 0 |

Every perturbed run that was not paid automatically carries its reason (an error, a missing-evidence issue or
a fraud signal). Errors by stage on the test split: estimate agent 45 (15 missing, 15 unreadable, 15 scanned),
image agent 13 (corrupted photos), input validation 16. Per-perturbation tables:
[results/perturbations-test-split.md](results/perturbations-test-split.md).

The benchmark is tested against a deliberately unsafe pipeline that always pays: it scores under 30% and every
blocking, invalid and contradiction perturbation fails (`tests/test_perturbations.py`). While building it, one
perturbation was wrong (doubling the declared amount moved it *closer* to an estimate that was already 60% higher),
so it now declares twice the estimate.

### Tested failure cases

`tests/test_orchestrator.py` covers: a deleted estimate, an unreadable photo, an incident date moved before the
policy start, a claim with missing fields, and an arbiter that invents citations (rejected). The demo shows
the deleted-estimate case.

## Review portal and dashboard

`streamlit run app/portal.py` runs the pipeline on a split and opens two tabs:

- **Review queue**: every claim routed to human or fraud review. A reviewer sees the pipeline's decision, fraud
  signals and missing evidence, the full EvidenceStore, the draft letter, and, unlike the arbiter, the raw photos
  and estimates. The final decision (covered with an amount, not covered, or ask for more information) needs a
  name and a reason, and is appended to `results/reviews.jsonl` (never rewritten, not committed).
- **Dashboard**: the committed results: accuracy, invalid citations, robustness, image accuracy per class,
  route and fraud confusion tables, perturbation table, and the human reviews saved so far.

`tests/test_review.py` runs the portal headless and saves a review through its form.

## Limits

- The image model gives the damage **type** only: VehiDE has no zone or severity labels, so photos cannot
  catch "wrong side" contradictions, and the model always names some damage (it never saw a clean car).
- Estimates are read from `.txt` files or text PDFs with fixed labels (`Montant total TTC`, `Date du devis`,
  `Zone`). Half the test-split estimates are PDFs. Scanned PDFs (no text layer) are not OCR'd: they go to a human.
- No audio agent. Drafts and review-queue decisions require a human; the portal has no login (anyone with access
  to the machine can sign a review with any name).
- Fraud uses 4 rules, not a model trained on fraud data.
- `data/sample-claim/claim.json` uses a different format; the same case is `CLM-SYN-001` in the synthetic dataset.

## Repository layout

```text
vericlaim/          pipeline: models, orchestrator, agents, fraud, retrieval, arbiter, letter, review, demo
app/                Streamlit review portal and dashboard
eval/               test-split generator, claim eval, perturbation benchmark, vision eval, report
training/           training script for the image model
models/             trained image model (16 MB) and its training report
data/test-split/    16 held-out synthetic claims (never used for tuning)
data/vision-split/  98 test + 42 dev VehiDE photo names and labels (photos not committed)
results/            committed metrics and example decision
tests/              pytest suite
docs/               image model write-up, original hackathon kit
```

## Data and licences

All claims, policies and amounts are synthetic. VehiDE (Kaggle, Apache 2.0 as stated on its page) is
downloaded locally and never committed; its photos carry licence-plate overlays. The base model is torchvision's
ImageNet EfficientNet-B0 weights (originally from timm); check their licence before any commercial use.
