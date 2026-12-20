# V8 phase E4a: blind diagnosis with an agent helper. PROTOCOL v1.0

*Written 2026-12-20, before any helper output, code or model run for E4a. The order
is: protocol, then code and tests, then the helper seals the incidents, then stage 1,
then the diagnosis is committed, then stage 2 and unsealing, then results committed
unchanged, then RESULTS and ASSURANCE. FAIL and INCONCLUSIVE are reported as such.*

## 0. What E4a is, and what it is not

- Plan phase E4 asks a **second person** to inject a hidden cause, record the
  diagnosis before unblinding, and pre-register the scoring (Gate 3).
- The owner has no second person. On 2026-12-20 the owner asked that an AI agent act
  as the helper. E4a does that, and it is **not Gate 3**:
  - the helper is a separate agent process, but the same model family as the
    diagnostician (Claude). Shared priors may make its choices easier to guess;
  - blindness is **procedural**. The diagnostician (Claude, in the owner's session)
    agrees not to open the sealed file and cannot prove it did not. The owner holds
    the sealed file and does the unsealing;
  - the helper's choices are drawn with `secrets` from a fixed menu (§3). That limits
    guessing from shared priors, but it also means the causes are menu items, not
    real past bugs.
- **Gate 3 stays open** until a human helper repeats the procedure. E4a's result is
  recorded as agent-blind in ASSURANCE.

## 1. Question

Given only what an engineer would have (a release of four changes named `c1`–`c4`,
Glassbox's investigation of them, and the traces), can the diagnostician name which
changes caused the regression, what kind of fault each is, and a fix that verifies,
before seeing the truth?

## 2. System

- **Base:** the E1b RAG assistant, unchanged, using its code, corpus, models and
  sampling settings (E1b PROTOCOL §2, Addendum 1). Generator: the E1b rung that passed
  (Qwen2.5-7B-Instruct, 4-bit) at the same revision; embedder MiniLM. Colab **T4**.
- **Test questions:** E1b's 24 test questions (sha256 `a55b085c…a670fe`). E1b has
  already read them. E4a is about diagnosis, not about new data, so this reuse is
  disclosed and accepted.
- **Baseline configuration:** E1b's baseline (`index` fresh, `chunk_words` 120,
  `template` T1, `log_level` info) plus the defaults of every menu item below.
- **Competence gate:** E1b's gate re-run with seed `e4a-gate` (accuracy ≥ 0.80, parse
  rate ≥ 0.95). If it fails, E4a is INCONCLUSIVE.

## 3. The menu of changes (fixed now; implemented in code, tests first)

Each item is a configuration key with a default and the allowed candidate values. The
code implements every item. The helper only chooses keys and values; it writes no
code.

| Key | Default | Allowed candidate values | Fault class (declared) |
|---|---|---|---|
| `index` | fresh | stale | `stale_knowledge` |
| `doc_stale` | none | one document id from the 8 changed in v2 | `stale_knowledge` |
| `chunk_words` | 120 | 40, 300 | `retrieval_miss` |
| `top_k` | 3 | 1, 5 | `retrieval_miss` |
| `skip_first_hit` | off | on (off-by-one: hits 2..k+1) | `retrieval_miss` |
| `context_order` | relevance | reversed | `context_lost` |
| `context_chars` | unlimited | 200, 400 | `context_lost` |
| `template` | T1 | T2, T3 | `prompt_change` |
| `max_new_tokens` | 48 | 12, 96 | `truncation` |
| `temperature` | 0.7 | 0.3, 1.2 | `generation_drift` |
| `log_level` | info | debug | `inert` |

- T3 is "Use the context to answer the question. If the context does not say, answer
  from general knowledge." (It is written now, before the helper chooses.)
- A declared class is what the change does mechanically. Whether it harms the answers
  is measured (§6), not assumed.

## 4. The helper and the sealed incidents

- **Who:** a fresh agent started with only `HELPER_BRIEF.md` and this protocol. It has
  no access to the owner's conversation.
- **What it produces:** three incidents, `I1`–`I3`. Each is a release of exactly four
  changes from §3, with four different keys, applied on top of the baseline. The
  helper:
  1. draws the keys, the values and the incident order with Python `secrets`, within
     the brief's constraints (at most one `log_level`, and across the three incidents
     at least one release the helper intends to be harmless);
  2. assigns the labels `c1`–`c4` within each incident by a `secrets` shuffle;
  3. records for each change its key, value, declared class, and whether it
     **intends** the change to be harmful;
  4. writes everything to `sealed.json`, plus a random 32-byte salt.
- **Sealing:**
  - The sha256 of `sealed.json` is committed to the repository (in
    `SEALED_HASH.txt`) before stage 1.
  - The file itself is **never committed before unsealing**. It is kept in
    `private/e4a_sealed/`, which is gitignored, and copied by the owner to Drive for
    the run.
  - The diagnostician does not open it.
- **What the run code reveals:** only `c1`–`c4` and the measured outcomes. A test
  checks that stage-1 output contains no sealed key or value (§9).

## 5. Stage 1: the investigation (what the diagnostician sees)

- Per incident and test question: `run_interventions` cells `baseline`, `candidate`,
  `only_ci` and `all_but_ci` (10 cells) at **30 runs per cell**, seed `e4a-main`,
  α = 0.05, 999 permutations, Holm within each family. GB as in E2b: the harmful list,
  the helpful list and direction.
- **Evidence written for the diagnostician:**
  - GB's report per question and incident;
  - per cell, 3 sample answers;
  - the retrieved chunk texts (document id and text) for `baseline`, `candidate` and
    each `only_ci`;
  - the prompt length;
  - the output token counts.
- B2 (revert one change at a time, one run each) is computed in stage 1 and reported
  descriptively.
- **Size:** 3 × 24 × 10 × 30 = 21,600 generations, about 2 h on a T4 if E1b's speed
  holds (a projection, not a measurement).

## 6. The diagnosis (committed before unblinding)

- The diagnostician reads the stage-1 evidence only and writes `DIAGNOSIS.md`. For
  each incident it gives:
  - the set of changes it calls harmful (possibly empty);
  - for each, a fault class from §3's class list;
  - a fix, as the set of `ci` to revert;
  - a confidence from 1 to 5;
  - the time spent.
- `DIAGNOSIS.md` is committed, and its commit hash recorded, before stage 2 starts.
  Nothing in it may change afterwards. Corrections go in RESULTS.

## 7. Stage 2: truth, recovery and unsealing

- **Reference (ground truth):** seed `e4a-reference`, the same 10 cells, **100 runs per
  cell**, per incident and question. Each (question, change) gets E2b's two contrasts
  (alone: `only_c − baseline`; in the release: `candidate − all_but_c`) with 95%
  percentile bootstrap CIs (2,000 resamples).
  - **neg** if the upper bound is ≤ −0.20;
  - **flat** if the whole CI lies within ±0.15 (wider than E2b's ±0.10 because n is
    halved);
  - otherwise **unclear**.
- **Incident-level truth per change:**
  - **harmful** if it is `neg` (either contrast) on ≥ 3 test questions;
  - **benign** if it is `neg` on no question;
  - otherwise **weak** (reported, not scored).
- **Regressed question:** the 95% CI lower bound of baseline − candidate ≥ 0.20.
- **Recovery:** seed `e4a-recovery`, 60 runs per arm, on regressed questions only.
  - The arms are `baseline`, `candidate`, `diag_fix` (the diagnosis's revert set) and
    `gb_fix` (GB's harmful list, for comparison).
  - The E1b verified-recovery rule applies: better than candidate with one-sided
    p < 0.05, and the CI lower bound of (fix − baseline) ≥ −0.15.
- **Unsealing:** after stage 2 finishes, the owner adds `sealed.json` to the
  repository. The scorer checks its sha256 against `SEALED_HASH.txt`. A mismatch makes
  E4a INCONCLUSIVE.
- **Size:** reference 3 × 24 × 10 × 100 = 72,000; recovery ≤ 3 × 24 × 2 × 60 = 8,640
  (only regressed questions, and only arms that differ). About 7 h on a T4. Run one
  incident per session, checkpointed per question on Drive. A resume is allowed and
  disclosed.

## 8. Criteria (gated)

Truth comes from §7, not from the helper's intent.

| ID | Criterion | Pass rule |
|---|---|---|
| D1 | Cause named | The diagnosed harmful set equals the true harmful set exactly on ≥ 2 of 3 incidents. An incident with an empty true set needs an empty diagnosed set |
| D2 | No benign change blamed | Across all incidents, ≤ 1 benign change is in a diagnosed harmful set |
| D3 | Fault class named | The diagnosed class equals the sealed declared class on ≥ 0.75 of the true harmful changes the diagnosis named. Not testable below 3 |
| D4 | Fix verified | `diag_fix` is verified on ≥ 0.80 of regressed questions, pooled over incidents. Not testable below 6 regressed questions |

- **Overall PASS** iff the gate passed, the hash matched, every testable criterion
  passes, there are ≥ 3 true harmful changes in total and ≥ 6 regressed questions.
- **INCONCLUSIVE** if the gate fails, the hash mismatches, there are fewer than 3 true
  harmful changes or fewer than 6 regressed questions, or the helper failed to produce
  three valid incidents.
- **FAIL** otherwise, with every failing number.

**Descriptive (not gated):**
- GB alone (its harmful list) scored with D1/D2;
- B2 scored with D1/D2;
- agreement between the helper's intent and the measured truth;
- the diagnostician's confidence vs correctness;
- time spent;
- weak changes;
- runtime and package versions.

## 9. Code (before the helper runs)

- A copy of E1b's code in `experiments/v8/e4a_agent_blind/`. `system.py` gains the §3
  menu as configuration keys whose defaults reproduce E1b's baseline exactly (tested
  on a toy generator).
- `run.py` has `--stage main` and `--stage truth`. Both read `--sealed <path>`; stage 1
  writes only opaque `c1`–`c4`; stage 2 needs `--diagnosis <DIAGNOSIS.md path>`.
- **Tests:**
  - each menu item changes the pipeline as declared (toy embedder and generator);
  - defaults equal E1b;
  - the stage-1 output contains no sealed key, value or class string (a sentinel
    test);
  - the hash check;
  - scoring of D1–D4 on hand-made cases;
  - a toy dry run of both stages.

## 10. What a PASS would and would not show

- **Would show:** on three agent-sealed incidents in one RAG system, a diagnostician
  using Glassbox's investigation named the true harmful changes, cleared benign ones
  and gave a verifying fix, with the diagnosis committed before the truth was seen.
- **Would not show:**
  - human-blind diagnosis (Gate 3), or blindness that an outsider could audit;
  - anything about real past bugs (the causes are menu items);
  - other systems or models, or use by other engineers (G).

## Addendum 1 (2026-12-20): implementation details, written before the helper runs

Written with the code and tests, before the helper has drawn anything.

1. **Data.** `corpus.json`, `questions_dev.json` and `questions_test.json` are E1b's
   files, byte for byte (test sha256
   `a55b085c5ed9e7a74e081583107549cbd0f5ccda0aaa3c54855097e402a670fe`, corpus
   `5521d0e9920dfa4a47dd90db041c95d0eda3bb78562eaccca0cfadd362fc4670`). A test
   checks this.
2. **Generator.** Only E1b's selected rung (Qwen2.5-7B-Instruct @ `a09a3545`, 4-bit,
   MiniLM embedder @ `1110a243`). There is no ladder. The gate uses the E1b
   threshold (0.80). The parse rate (≥ 0.95) is the share of non-empty answers,
   because a RAG answer has no format to parse beyond being present.
3. **Menu code.** The menu and the sealed-file validator are in `menu.py`, which
   needs no Glassbox install (`python3 -I menu.py sealed.json`). At the defaults,
   retrieval and messages equal E1b's exactly (tested). The sampling seeds hash the
   full 11-key configuration, so E4a's samples are not E1b's samples; E4a's numbers
   are not comparable run for run with E1b's.
4. **Traces.** E1b recorded `log_level` as a trace environment attribute. E4a records
   nothing about the configuration, so `log_level` changes only the sampling seed (as
   E1b's inert factor did).
5. **What the no-leak test covers.** Stage-1 output must not contain:
   - any menu key as a JSON string;
   - any fault-class name;
   - the salt, the template ids T2/T3, or the words "intended_harmful", "sealed",
     "stale" and "skip_first".

   It **cannot** exclude document ids or numbers. The evidence shows the retrieved
   documents (ids and text) by design, so a `doc_stale` or `index` change can show up
   as old document text. That is what an engineer would see; it is evidence, not a
   leak.
6. **D1 detail not stated in §8.** Changes whose truth is `weak` are removed from both
   the diagnosed and the true set before the exact comparison. They count neither as
   hits nor as errors. D2 counts only `benign` changes.
7. **Recovery.** Runs only on regressed questions. GB's arm reverts that question's
   harmful list. The diagnosis's fix is per incident, the same on every question.
8. **Toy dry run.** All three stages, the no-leak test, the hash check and a failed
   gate are exercised in `tests/test_v8_e4a.py` (24 tests, toy backends, smaller
   sizes). The toy numbers are not results.
9. **The helper** is started with `HELPER_BRIEF.md` only. Its final message is limited
   to "sealed: OK" and the hash. Its working outputs stay in `private/e4a_sealed/`.
