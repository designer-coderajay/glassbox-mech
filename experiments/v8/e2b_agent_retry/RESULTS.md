# V8 phase E2b: agent case, second attempt with two-sided ground truth. RESULTS

**Overall: PASS.** All nine testable gated criteria passed (G8 was not testable).
There were 19 harmful-large pairs and 14 regressed questions, both above the
minimum of 6. Two test questions were key-suspect and excluded, below the limit of 4.
Pre-registered in `PROTOCOL.md` v1.0 with Addenda 1–3. This is attempt 1. It ran in
one session with no crash and no resume.

**Read with §6 and §7.**
- E2 stays **FAIL** (ASSURANCE V3.15). E2b does not re-score E2.
- E2b would also have passed under E2's one-sided labels (§4). So E2b does **not**
  show that the two-sided ground truth was needed, only that the method passed when
  judged by it.
- Four of the five fault classes were produced: `wrong_tool`, `premature_finish`,
  `skipped_tool` and `no_action`. `wrong_order` was not produced, and E2b claims
  nothing about it.
- The case is author-built, run once on one model and one GPU, not blind and not
  reproduced.

*Provenance, in commit order:*
- Protocol v1.0: `fd88b3e`.
- Pilots, the one revision and Addenda 2 and 3 followed.
- The test run executed at `c3fb675cf15179b5af590babf6beb8e254f0fcde`
  (`results.json` → `software.git_commit`).
- Test split sha256 `a4c3eee0…e9988e`, checked in the Colab clone before the run and
  again here.
- Results committed unchanged in the commit titled "test(v8): E2b attempt 1 results,
  unchanged (overall PASS)".

*Files, committed unchanged:*

| File | sha256 |
|---|---|
| `attempt1/results.json` | `4d2c4d6dec74909aa35cb68a31bdb434dd5102974db3e609c5da542aabc9af02` |
| `attempt1/run.log` (`e2b_attempt1.log` on the host) | `57b63fda0076ee30e1b3d7ca1dd47bbfa8e0ee424c3a8ad2c052ac1260a3a21a` |
| `attempt1/checkpoint/gate.json` | `9d6656ede1eabb55c7bf033a40df314bf389d57ed4b25b0a278a769ac5d7ac60` |
| `attempt1/pip_freeze.txt` | `426ca62f74449a9767e1b38116926ee65967eec09ac8d373fdb664aaec01c7df` |

`attempt1/checkpoint/` contains:
- the gate;
- a fingerprint;
- 72 per-question units (reference, main and recovery for each of the 24 questions).

## 1. Environment (from `results.json`)

- **Hardware:** NVIDIA A100-SXM4-80GB, CUDA 12.8 (torch `2.10.0+cu128`), Colab.
- **Python:** 3.11.18 in an isolated `uv` venv, on Linux 6.6 x86-64.
- **Packages:** glassbox-mech-interp 4.8.0 (editable, from the checkout), torch 2.10.0,
  transformers 4.57.6, accelerate 1.16.0.
- **Deviation: `pip_freeze.txt` differs from both pilots.**
  - torch, transformers and numpy are the same.
  - Unpinned packages were resolved later, at install time: accelerate 1.16.0 vs
    1.15.0, certifi, cuda-pathfinder 1.10.1, httpx, pydantic 2.14.4, the
    opentelemetry packages and about 15 more.
  - Not pinning these was a gap in the protocol. I don't expect any of them to change
    sampling, but I have not tested that.
- **`environment.dtype` reads `float32`.** That is the recorder's default, not the
  model's precision. The model ran in bf16 (`gate.rungs[].precision`), as in E2.
- **Runtime:** about 6 h 30 min, from the gate at 11:02 to `e_6 done` at 17:32
  (log timestamps). Addendum 3 projected 7.84 h.

## 2. Competence gate

| Rung | Model | Accuracy (dev, n = 120) | Parse rate | Result |
|---|---|---|---|---|
| 1 | Qwen2.5-7B-Instruct @ `a09a3545`, bf16 | 0.825 | 1.000 | **selected** |
| 2 | Qwen2.5-14B-Instruct | not run | | |

LICENSE sha256: `832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e`.

## 3. Key-suspect questions (excluded, as pre-declared)

| Question | Baseline correct | Failing baseline runs labelled `other` |
|---|---|---|
| `ci_4571` | 7 / 200 | 186 of 193 |
| `ci_4593` | 23 / 200 | 169 of 177 |

- In both, the agent used the right tools, said the order was not eligible, and gave
  the reason. It did not give the decision code (`NR-342`, `NR-695`) that the answer
  key requires.
- That is the answer-key mismatch the rule was built to catch. Two is within the
  limit of 4.
- The other two C-inel questions (`ci_4549`, `ci_4618`) were not key-suspect
  (baselines 131 and 135 of 200) and are scored.
- **Addendum 3 predicted all four C-inel questions would be key-suspect. Only two
  were.**

## 4. Gated results (22 scored questions, 198 pairs)

Reference labels (two-sided):
- 19 harmful-large;
- 8 helpful-large;
- 138 null;
- 33 small;
- 0 mixed.

14 questions regressed.

| ID | Criterion | Result | Bar | Pass | One-sided labels (descriptive) |
|---|---|---|---|---|---|
| G1 | Harm found | 18/19 = 0.947 | ≥ 0.75 | yes | 16/16 |
| G2 | `log_level` blamed | 0 questions | ≤ 2 | yes | 0 |
| G3 | Null `persona` blamed | 0/16 | ≤ 0.10 | yes | 0/18 |
| G4 | Helpful pair blamed | 0/8 | ≤ 0.10 | yes | 0/8 |
| G5 | GB fix verified | 13/14 = 0.929 | ≥ 0.80 | yes | 13/14 |
| G6 | Wrong fix rejected | 12/12 | ≥ 0.80 | yes | 12/12 |
| G7 | F1, GB vs best baseline | 0.973 vs 0.762 (B2), margin 0.211 | ≥ 0.10 | yes | 0.941 vs 0.619 |
| G8 | Directed fix keeps the gain | 2 eligible questions | — | not testable (< 4) | not testable |
| G9 | Fault type named | 14/14 labelled pairs | ≥ 0.75 | yes | 14/14 |
| G10 | Null pairs blamed | 0/138 | ≤ 0.10 | yes | 2/155 |

F1 over harmful-large and null pairs:

| Method | TP | FP | FN | F1 |
|---|---|---|---|---|
| GB | 18 | 0 | 1 | 0.973 |
| B2 | 16 | 7 | 3 | 0.762 |
| B0 | 19 | 138 | 0 | 0.216 |
| B1 | 8 | 51 | 11 | 0.205 |

**Where GB fell short**
- **G1:** GB missed one pair, `answer_policy` on `b_3398`. It did find
  `invoice_tool_desc` on that question.
- **G5:** GB's fix did not verify on `e_4`, at 40/60 against a baseline of 42/60 (CI of
  the difference −0.20 to +0.12, bar −0.15).
  - The baseline itself is noisy there (141/200 in the reference run).
  - The undirected fix scored the same.
  - `score.py` lists `e_4` as a failed fix with a small factor left in place.
- **G9:** three harmful `answer_policy` pairs on B questions had no GB fault label,
  because GB found fewer than 5 failing runs in their `only_` cell. They are
  unlabelled and excluded, as pre-declared.
- **G6:** `persona` was harmful-large on `e_4` and `e_6`, and GB blamed it there. That
  matches the reference labels. Those two questions are therefore not eligible for
  G6, which leaves 12.

**Fault classes (coverage, not gated):**

| Class | Factor | Harmful-large pairs | Produced |
|---|---|---|---|
| `no_action` | `answer_policy` | 7 | yes |
| `wrong_tool` | `invoice_tool_desc` | 4 | yes |
| `premature_finish` | `max_steps` | 4 | yes |
| `skipped_tool` | `eligibility_tool` | 2 | yes (at the minimum) |
| `wrong_order` | `quote_example` | 0 | **no** |

`skipped_tool` rests on two pairs. **Addendum 3 predicted it would not be produced.
It was, because two C-inel questions were not key-suspect.**

## 5. Independent re-score (done here, after unblinding)

- **Two-sided criteria.** I re-ran `score.criteria` and `score.descriptive` on the
  stored per-question data, with the key-suspect questions removed. The output matches
  `results.json`. The only difference is the order of four list entries in the G9
  confusion table.
- **Contrast kinds and pair labels.** I recomputed them from the stored CIs.
  - 214 of 216 match.
  - The other two are `persona` on `a_2192` and `refund_fix` on `a_2215`. Their
    in-release CI bound is stored, rounded, as exactly ±0.1000, so the recheck reads
    it as "flat" where the run saw "unclear". That is a rounding effect in my recheck,
    not in the run.
  - Either way, GB's list is empty on both questions, so no gated number changes.
- **Separate tally of G1 and G10.** I counted these from the raw method lists with my
  own code: 18 of 19 harmful pairs found, 0 of 138 null pairs blamed. This matches.

## 6. What this shows and what it does not

**Shows**, within protocol §11, on one author-built tool-using agent case with
Qwen2.5-7B-Instruct, against ground truth measured both alone and inside the release:
- the directed investigation named 18 of 19 harmful changes;
- it named the fault type on every labelled pair;
- it kept every helpful change and cleared every null change;
- its fix verified on 13 of 14 regressed questions;
- it rejected the wrong fix;
- it beat scripted baselines by 0.21 F1;
- for four fault classes.

**Does not show:**
- **That two-sided labels rescued E2's design.** Under the one-sided labels E2b also
  passes: G10 2/155, G3 0/18.
  - E2's failure was `persona` blamed on refund questions whose baseline was 0/200.
  - Here the C-def refund questions also have a 0/200 baseline (`refund_fix` is
    helpful there), but GB did not blame `persona` on them.
  - So the condition that failed E2 did not recur.
- Anything about `wrong_order`, or about small effects:
  - four order-status questions dropped by 15–27 of 200 without regressing past the
    0.20 bound;
  - the undirected attribution missed 4 pairs.
- That the result is blind (E4), holds for other models or frameworks (E3), holds
  against commercial tools (E6/E7), or that engineers can use it (G).
- Repeatability. One run, one card, unpinned minor packages (§1).

## 7. Notes made after unblinding (observations, not a re-score)

- The B questions show the interaction that two-sided labels are built to see:
  `answer_policy` was harmful-large alongside `invoice_tool_desc` on three of the four
  B questions.
- On `a_2192`, B2 blamed 8 of the 9 factors, although no pair there is harmful-large.
- In the reference cells:
  - 1 parse failure;
  - 10,570 episodes ended at the step limit. I did not break that count down by cell.
