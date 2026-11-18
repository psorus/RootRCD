# flex_gen Change Log

Tracks all significant changes to transformer architecture, training pipeline, and data synthesis. Maintained for publication record. Update this file whenever a meaningful change is made to any of these three areas.

**Entry format:** Date/time (PT) · Category tag · Files · What/Why · Experiment result · Follow-up TODOs

Categories: `[ARCHITECTURE]` `[TRAINING]` `[DATA]` `[PIPELINE]` · plus `[REPO]` for cross-cutting tooling / docs changes.

## Recent milestones — quick index

Most-recent-first; full entries below.

- **2026-08-26** [DATA] Severity denominator changed from pointwise clean magnitude to clean channel std.
- **2026-05-21 13:30 PT** [REPO] Handoff cleanup — new README, CHECKPOINTS.md, archived `aidan_*` notebooks, `.gitignore` for training artefacts.
- **2026-05-21 02:55 PT** [TRAINING] Campaign rollup — severity-weighted CE port + 5-run amplitude lever sweep; baseline unbeaten in campaign 1.
- **2026-05-21 02:54 → 23:45** [TRAINING] Runs 7–11 individual entries — `sev_v1`, `sev_wd6`, `sev_wd6_d256`, `sev_wd6_d256_20k`, `sev_wd6_panom85`.
- **2026-05-20 00:08 PT** [TRAINING] Run 6 — first legitimate amplitude baseline (combined F1 0.425) on the corrected localisation task.
- **2026-05-19 22:27 PT** [DATA] `p_zero` default changed from `uniform(0,0.3)` to `0.0` (cleaner training signal).
- **2026-05-19 PT** [DATA] / [TRAINING] Severity tensor + per-spec stats; severity-weighted CE for the univariate trainer.
- **2026-05-07 10:45 PT** [DATA] Fix anomaly length so the training window contains clean context (commit `fe2adb0`) — invalidates pre-fix amplitude results.
- **2026-05-06** Multivariate transformer rollout: factored attention, 2+3 layer split, N≥2, weight rebalance, cosine LR, `p_anom=0.7`, `steps=10 000`.
- **2026-05-05** First multivariate transformer + 6-stream RNG architecture + causal/GFC anomaly kinds.
- **2026-04-23 / 04-21 / 04-16 / 04-14** Earlier data-axis additions: chaotic readout modes, anomaly registry, structural-pass primitives.
- **2026-03-19** Initial `flex_gen` package + Moirai multi-embedding experiment.

Jump to **Pending TODOs** at the bottom for the open research questions.

---

## 2026-08-26

**[DATA]** Std-normalized severity denominator

Files: `flex_gen/generator.py`, `flex_gen/types.py`, `flex_gen/config.py`, `flex_gen/anomalies/spec.py`, `flex_gen/tests/test_severity.py`

**What:** `GeneratedDataset.anomaly_severity` now uses `|full_anom - full_clean| / max(std_t(full_clean_channel), 1e-3)` instead of dividing by the pointwise clean magnitude. Chaotic 3-D bases still collapse the coordinate axis by max after per-coordinate severity is computed.

**Why:** Pointwise `max(|full_clean|, eps)` can explode severity when the normalized clean signal crosses near zero. The std denominator measures anomaly magnitude relative to the channel's clean variability, which is the intended scale for severity-weighted CE.

**Experiment affected:** new std-severity continuation script under `new_model/server_training/run_resume_step370_std_severity.sh`.

---

## 2026-05-21 13:30 PT

**[REPO]** Handoff cleanup — README rewrite, CHECKPOINTS.md, notebook archive, training-artefact gitignore

Files: `.gitignore`, `flex_gen/README.md`, `flex_gen/training/checkpoints/CHECKPOINTS.md` (new), `flex_gen/notebooks/archive/` (new), `CLAUDE.md` (root)

**What:** Repo is being handed off to a new researcher. Changes in this commit:
- `.gitignore` now excludes `flex_gen/training/checkpoints/` with `!` exceptions for the three reference checkpoints (`multivariate_amplitude_sev_soft/`, `multivariate_amplitude_v3/`, `multivariate_amplitude_sev_wd6/`) and the new `CHECKPOINTS.md`. Deletes all other checkpoint dirs and per-run log files from the working tree.
- New `flex_gen/training/checkpoints/CHECKPOINTS.md` documents the three kept checkpoints with full config, metrics, design-choice notes, and a loading example.
- `flex_gen/README.md` rewritten end-to-end (was March-era; missed anomaly system, training package, severity infra, all sub-docs). Now serves as the single entry point with a documentation index, the four conceptual layers, current SOTA, and open research questions.
- `flex_gen/notebooks/aidan_*.ipynb` (3 exploratory notebooks, ~4 MB) moved to `flex_gen/notebooks/archive/` with a short README explaining their status. Maintained notebooks stay at the top level per CLAUDE.md.
- Root `CLAUDE.md` "Environment + commands" section refreshed to include `train_multivariate` and point at the new docs.

**Why:** State of the repo before cleanup made handoff difficult — stale README, 310 MB of training artefacts mixed with code, 13 checkpoint dirs with no provenance, exploratory notebooks divergent from current API. After this commit, opening the README gives a new reader the full architecture, current best model, and reproducible training paths within two clicks.

**Experiment affected:** none — repo hygiene only. All 157 tests still pass.

**TODOs:**
- [ ] Push to `origin/main` with the three reference `.pt` files included
- [ ] Verify the GitHub repo renders cleanly (README links, CHECKPOINTS.md table)

---

## 2026-05-21 02:55 PT

**[TRAINING]** Campaign rollup — severity-weighted CE port + 5-run amplitude lever sweep; baseline unbeaten

Files: `flex_gen/training/train_multivariate.py` (severity port + 7 edits), `flex_gen/training/checkpoints/multivariate_amplitude_sev_*/`

**What — implementation:** Ported severity-weighted CE from `train_univariate.py:382-405` to the multivariate trainer (3-class, `(B, N, W)` shape). Five new `Args` fields with defaults `use_severity_weighting=True`, `tau_drop=0.10`, `s_ref=1.0`, `w_min=0.1`, `w_max=10.0`. `_sample_window` / `sample_batch` now return a third tensor (per-tick severity); `_severity_targets_and_weights` relabels tokens with `sev < τ_drop` to normal and weights surviving anomaly tokens by `clip(sev / s_ref, w_min, w_max)`. Loss is `nn.CrossEntropyLoss(weight=class_weights, reduction='none')` reduced as `(per_tick * w).mean()`. Eval always uses raw labels (production truth).

**What — campaign:** Five amplitude runs sequenced as incremental lever additions over run 6's config. Best combined F1 per run:

| Run | Lever added | Best step | Combined | Root F1 | Desc F1 | Root P/R | Desc P/R | Acc |
|---|---|---|---|---|---|---|---|---|
| run 6 (baseline) | none (no severity) | 8 750 | **0.425** | 0.461 | 0.389 | .44 / .49 | .30 / .68 | .889 |
| run 7 sev_v1 | severity ON | 1 750 | 0.396 | 0.370 | 0.422 | .40 / .41 | **.79** / .31 | .914 |
| run 8 sev_wd6 | + `w_desc=6` | 1 750 | 0.398 | 0.403 | 0.392 | **.50** / .40 | **.89** / .27 | .924 |
| run 9 sev_wd6_d256 | + `d_model=256` | 5 750 | 0.409 | 0.381 | 0.437 | .33 / .48 | .81 / .32 | .911 |
| run 10 sev_wd6_d256_20k | + `steps=20 000` | 8 250 | 0.423 | 0.391 | **0.455** | .32 / .55 | .64 / .38 | .898 |
| run 11 sev_wd6_panom85 | severity + `w_desc=6` + `p_anom=0.85` (d=128) | 3 750 | 0.390 | 0.417 | 0.364 | **.51** / .38 | .51 / .29 | .929 |

**Why:** Address run-6 diagnostics — desc precision 0.30 (over-predicting class 2), training-loss still slowly decreasing at step 10 000, model possibly undersized. Severity was hypothesised to remove gradient noise from physically-undetectable tokens; w_desc=6 to relieve desc false-positive pressure; d_model=256 / steps=20 000 / p_anom=0.85 as orthogonal data and capacity levers.

**Experiment affected — no F1 improvement, dramatic precision/recall reshape:**
- No run beat run 6's combined F1. Closest is run 10 at 0.423 (Δ = −0.002, within noise).
- Severity ON shifts the model toward conservatism: desc precision jumped 0.30 → 0.89 (run 8), desc recall fell 0.68 → 0.27. Same direction for root: precision climbs (0.44 → 0.51), recall drops (0.49 → 0.38). Severity is doing what it's designed to — relabeling subtle tokens to normal, focusing gradient on loud ones — but eval uses raw labels, so the relabeled tokens count as missed positives.
- Severity runs hit best F1 *very early* (steps 1 750–5 750 vs baseline 8 750). The remaining 8 250 steps in run 9 produced no further improvement. Suggests severity makes the training task easier early but caps the achievable F1.
- All 6 runs cluster in [0.39, 0.43] combined F1 across four different levers (loss reweighting, class weights, capacity, data density). The bottleneck is likely **not** in any lever touched here — candidates are architecture shape, eval-batch noise, or fundamental generator-side detectability.

**Decisions adopted:**
- Severity-weighted CE infrastructure landed (worth keeping; configuration needs tuning, not removal).
- **No changes** to default `w_desc`, `d_model`, `steps`, `p_anom` — current values either match or exceed alternatives tested.
- `use_severity_weighting` stays default-`True` for new exploration, but tuning of `τ_drop` is the next priority.

**TODOs:**
- [ ] Tune severity: lower `τ_drop` (0.10 → 0.03), raise `w_min` (0.1 → 0.3), set `s_ref=2.0` ≈ empirical sev mean — softer drop policy may convert precision gains into F1 gains
- [ ] Verify the 0.42 plateau isn't eval-noise: rerun baseline with `eval_batches=32` (currently 8)
- [ ] Architecture re-think: 1+4 split (`num_temporal_layers=1`, `num_layers=5`) — desc is cross-node-limited, give the cross-node stack more capacity
- [ ] If severity tuning doesn't recover F1, treat it as a precision-trade tool (deploy-time toggle), not an F1 booster

---

## 2026-05-21 02:54 PT

**[TRAINING]** Run 11 `sev_wd6_panom85` — severity + `w_desc=6` + `p_anom=0.85` (d_model=128)

Files: `flex_gen/training/checkpoints/multivariate_amplitude_sev_wd6_panom85/`

**What:** 10 000 steps. `p_anom` raised from 0.7 → 0.85 (denser positive supervision per step). Best at step 3 750: combined F1 **0.390** (root P=0.506 R=0.379 F1=0.417, desc P=0.507 R=0.291 F1=0.364, acc 0.929).

**Why:** Test whether more positive-class density (data lever) compensates for the recall losses from severity.

**Experiment affected:** −0.008 vs run 8 (same args at `p_anom=0.7`). More positive density hurt slightly — the model didn't benefit from more positives because severity already keeps the loud ones; more anomaly windows just adds more low-severity tokens that get relabeled. **Do not adopt** `p_anom=0.85` as a default.

**TODOs:** none.

---

## 2026-05-21 02:23 PT

**[TRAINING]** Run 10 `sev_wd6_d256_20k` — severity + `w_desc=6` + `d_model=256` + `steps=20 000`

Files: `flex_gen/training/checkpoints/multivariate_amplitude_sev_wd6_d256_20k/`

**What:** Twice the training budget of run 9. Best at step 8 250 (well before halfway): combined F1 **0.423** (root P=0.318 R=0.546 F1=0.391, desc P=0.636 R=0.376 F1=0.455, acc 0.898). Highest desc F1 of any run.

**Why:** Run 9's best was at step 5 750 with 4 250 steps of unused budget; test whether longer cosine LR helps convergence.

**Experiment affected:** +0.014 over run 9 (combined 0.409 → 0.423). Marginal, and best step still falls before the 20 000-step run completes — extra steps were mostly wasted. **Not worth doubling training time** for +0.014. **Do not adopt** `steps=20 000` as a default.

Notable: highest desc F1 (0.455) of the campaign, driven by recall (0.376 vs 0.31–0.32 in other severity runs). Suggests longer cosine helps the model gradually broaden its desc predictions — but at the cost of precision (0.636 vs 0.81 in run 9).

**TODOs:**
- [ ] Cheaper test of this insight: shorter cosine (`steps=10 000`) with `--lr_min` raised so the schedule finishes at a higher LR, mimicking the late-stage learning rate of step 8 250 in a 20 000-step run

---

## 2026-05-21 00:58 PT

**[TRAINING]** Run 9 `sev_wd6_d256` — severity + `w_desc=6` + `d_model=256`

Files: `flex_gen/training/checkpoints/multivariate_amplitude_sev_wd6_d256/`

**What:** 10 000 steps. `d_model` raised 128 → 256 (param count 680 K → 2.6 M). Best at step 5 750: combined F1 **0.409** (root P=0.327 R=0.481 F1=0.381, desc P=0.810 R=0.322 F1=0.437, acc 0.911).

**Why:** Test session-5's capacity hypothesis — cross-node discrimination is desc-F1-bottlenecked; more width should help.

**Experiment affected:** +0.011 over run 8 (combined 0.398 → 0.409). Small gain that does not justify the 4× compute / 4× checkpoint-size cost on its own. The capacity bump did shift the trade-off in the right direction (best step 1 750 → 5 750, model used more of the training budget) but didn't crack the F1 plateau. **Do not adopt** `d_model=256` as a default purely on this evidence.

**TODOs:** none beyond rollup.

---

## 2026-05-21 00:14 PT

**[TRAINING]** Run 8 `sev_wd6` — severity ON + `w_desc=6` (down from 10)

Files: `flex_gen/training/checkpoints/multivariate_amplitude_sev_wd6/`

**What:** 10 000 steps. `w_desc` reduced from 10.0 → 6.0 with severity weighting on. Best at step 1 750: combined F1 **0.398** (root P=0.496 R=0.401 F1=0.403, desc P=0.892 R=0.270 F1=0.392, acc 0.924).

**Why:** Severity already up-weights anomaly tokens by magnitude; combined with `w_desc=10` the desc class was being aggressively up-weighted twice. Lower w_desc to let severity carry the rare-class signal.

**Experiment affected:** +0.002 over run 7 (combined 0.396 → 0.398) — essentially flat. But desc precision climbed further (0.789 → 0.892), confirming the lever does dampen desc over-prediction; recall took a corresponding hit. **Adopt `w_desc=6`** as new default when severity is on (precision-leaning regime is cleaner). Best step at 1 750 again — model converges fast under severity and never breaks past 0.40.

**TODOs:**
- [ ] Try `w_desc=4` to see if precision keeps climbing or starts hurting recall too much

---

## 2026-05-20 23:45 PT

**[TRAINING]** Run 7 `sev_v1` — severity-weighted CE ON, otherwise identical to run 6

Files: `flex_gen/training/checkpoints/multivariate_amplitude_sev_v1/`

**What:** First multivariate training run with severity-weighted CE active. Defaults `τ_drop=0.10`, `s_ref=1.0`, `w_min=0.1`, `w_max=10.0`. All other hyperparameters identical to run 6 (2026-05-20). Best at step 1 750: combined F1 **0.396** (root P=0.401 R=0.413 F1=0.370, desc P=0.789 R=0.307 F1=0.422, acc 0.914). Per-step `drop_frac` averaged 0.15.

**Why:** Establish severity's contribution in isolation. Hypothesis was +0.03 to +0.08 over run 6's 0.425.

**Experiment affected:** **Hypothesis falsified** — combined F1 dropped −0.029 vs run 6 (0.425 → 0.396). The precision/recall reshape is dramatic (desc precision 0.30 → 0.789) but F1 didn't follow. Root cause analysis:
- The model finds the "be conservative" optimum almost immediately (step 1 750 of 10 000), then plateaus.
- Severity-relabeling drops ~15 % of anomaly tokens to normal; eval uses raw labels, so those drops translate directly to missed positives.
- `τ_drop=0.10` is likely too aggressive for amplitude (empirical mean severity ~1.9, but the long tail starts well above 0.10).

**Status of the severity infrastructure:** worth keeping for precision-leaning deployment scenarios. Configuration needs tuning before it can be an F1 booster.

**TODOs:**
- [ ] Sweep `τ_drop ∈ {0.02, 0.05, 0.10}` to find the F1-optimal cutoff
- [ ] Sweep `severity_w_min ∈ {0.1, 0.3, 0.5}` — higher floor weights mean subtle tokens still contribute to the loss
- [ ] Consider `s_ref=2.0` (≈ empirical sev mean) so the typical weight is ~1.0 rather than ~2 (currently subtle tokens are under-weighted *and* loud tokens are very over-weighted)

---

## 2026-05-20 00:08 PT

**[TRAINING]** Run 6 — first legitimate amplitude baseline on the corrected localisation task (combined F1 **0.425**)

Files: `flex_gen/training/checkpoints/multivariate_amplitude_v3/`, `flex_gen/training/train_multivariate.py`

**What:** `python -m flex_gen.training.train_multivariate --kind amplitude --run_name v3` with current defaults: 2+3 layers, `d_model=128`, `w_root=8.0`, `w_desc=10.0`, 10 000 steps, cosine `lr 3e-4 → 3e-5`, `p_anom=0.7`, 680 323 params. Best eval at **step 8 750**: combined F1 **0.425** (root P=0.442 R=0.492 F1=0.461, desc P=0.298 R=0.679 F1=0.389, acc 0.889). Loss curve rendered at `multivariate_amplitude_v3/loss_curve.png`.

**Why:** Establish the real baseline now that two prior data-regime issues are resolved (May 7 anomaly-length fix; May 19 `p_zero=0` propagation fix — entries below).

**Experiment affected — IMPORTANT reframe:** This is **not** a regression vs run 1 (0.835), despite identical trainer args. Run 1 was trained on the **pre-fix anomaly-length regime** where each anomaly filled 40–100 % of the 128-tick window — it was effectively solving a *window-level* "is this window anomalous?" task rather than the per-tick *localisation* task post-fix runs target. Both are valid problems, but their F1 numbers aren't directly comparable.

Run 6 is the first amplitude run on the **localisation task** as currently defined (anomaly is 13–32 of 128 ticks, surrounded by clean context) with the propagation fix (`p_zero=0` so every DAG edge actually carries signal). Comparison to run 2 (0.339, also post-anomaly-length-fix but with worse 25 / 15 class weights): combined F1 +0.086. So run 6 is the **post-fix localisation baseline**.

Severity infrastructure (2026-05-19 `[DATA]`) was verified inert here — `train_multivariate.py` never sets `compute_severity=True`, and the `_finalize` non-severity path is byte-identical to its pre-May-19 behaviour.

**TODOs:**
- [ ] Treat **0.425** as the amplitude target; future improvements compare against this, not against run 1
- [ ] Try `d_model=256` (next capacity lever per session 5) — current architecture may be undersized for the harder localisation task
- [ ] Lower `w_desc` from 10 toward 6–8 — descendant precision is only 0.30 (over-predicting class 2); F1 may improve with less aggressive desc weighting
- [ ] Train `extremum` and `mean` kinds with the same config to confirm generalisation
- [ ] Optionally wire severity-weighted CE into `train_multivariate.py` (currently univariate-only) and A/B against run 6

---

## 2026-05-19 22:27 PT

**[DATA]** `WeightedSumGenerator` default `p_zero`: `uniform(0.0, 0.3)` → `0.0`

Files: `flex_gen/generator.py:_make_struct_gen`

**What:** Default `p_zero` for `WeightedSumConfig` (when caller does not pass one) changed from a per-seed sample `uniform(0.0, 0.3)` to a constant `0.0`. `p_zero` is the probability that each entry of `W_scalar` (the per-node scalar weight in the structural equation `x_i = base_i + activation(w_i · sum_of_parents + b_i)`) is forced to zero in `causaldynamics.initialize_weights`.

**Why:** Under the old default ~15 % of weights per batch were zeroed (`E[p_zero] = 0.15`). A zeroed `w_i` makes node `i` ignore its parents in the structural pass — `x_i` collapses to its own base series. But the DAG-based label propagation (`anomaly_labels`) is purely topological: descendants of an anomalous root still get label `2`. So under the old default, in roughly 15 % of batches the training data carried "label = descendant, signal = absent" mismatches that the model could not learn from. `p_zero=0` keeps every DAG edge live so labels match observable structure.

**Experiment affected:** Active for run 6 (2026-05-20). Effect size on amplitude F1 vs old default is plausibly small (estimated ≤ 0.05 combined F1) but in the correct direction — cleaner training signal. Not the dominant driver of the run-1-vs-run-6 difference; that's the May 7 anomaly-length fix (next entry).

**TODOs:**
- [ ] Confirm with a stash-revert + 1 000-step amplitude smoke run: revert `p_zero` and check whether run 6's plateau shifts materially
- [ ] If the new default is good, commit it (currently uncommitted in working tree)

---

## 2026-05-19 PT

**[DATA]** Severity tensor + per-spec stats from internal clean twin

Files: `flex_gen/anomalies/spec.py`, `flex_gen/types.py`, `flex_gen/config.py`, `flex_gen/generator.py`, `flex_gen/tests/test_severity.py`

**What:** New `GeneratorConfig.compute_severity` flag. When True (and a non-trivial `anomaly_config` is set), `generate()` runs an internal twin pair (clean + anom, sharing z-score stats via `_finalize`'s `shared_zscore_stats`) and writes a `(T, N) float32` severity tensor onto `GeneratedDataset.anomaly_severity`. This entry originally introduced the pointwise clean-magnitude denominator; the current formula is documented in the 2026-08-26 entry above. Each entry in `anomaly_specs` now also records `severity_mean` / `severity_max` over its `(start:start+length, node)` window. Chaotic 3-D base is collapsed via max over the coord axis so the tensor is always `(T, N)`.

**Why:** Training currently treats every labelled anomaly as equally important, but the generator's broad ranges for seasonality / volatility / anomaly magnitudes produce many windows where the injection is physically tiny relative to the local baseline — practically undetectable from the window alone. A per-token severity signal lets the trainer down-weight or relabel those cases instead of letting them cap achievable F1.

**Experiment affected:** none yet — infrastructure landed alongside trainer wiring (see `[TRAINING]` entry below); first severity-weighted run pending.

**TODOs:**
- [ ] Run A/B (severity weighting on vs off) at default `Args` for 5000 steps; expect higher per-kind F1 on `amplitude` near factor≈1 and no regression on `extremum`
- [ ] Plot a severity histogram on the trainer's default mix to tune `τ_drop` empirically (current default 0.10)

---

## 2026-05-19 PT

**[TRAINING]** Severity-weighted per-token CE loss

Files: `flex_gen/training/train_univariate.py`, `flex_gen/tests/test_severity.py`

**What:** `sample_batch` / `_sample_window` now return a third tensor (per-token severity) and accept `compute_severity`. New `Args` knobs: `use_severity_weighting` (default True), `severity_tau_drop=0.10`, `severity_s_ref=1.0`, `severity_w_min=0.1`, `severity_w_max=10.0`. The loss is now per-token CE with `reduction='none'`: labels with `severity < τ_drop` are relabeled to normal; surviving anomaly tokens are weighted by `clip(severity / s_ref, w_min, w_max)`; normal tokens stay at weight 1.0. Training log prints `F1_eff` (against the relabeled target) and `F1_raw` (against the original label) side-by-side; eval reports raw-label F1.

**Why:** Many of the 'amplitude' and 'mean' anomalies sampled by the existing config are physically negligible relative to their local baseline (e.g. factor near 1.0 on a high-volatility series). The model can't learn them and gets penalised for missing them, which inflates FP pressure on the kinds it *can* learn (notably `extremum`). Severity weighting matches loss to detectability.

**Experiment affected:** none — first run forthcoming.

**TODOs:**
- [ ] First training run with severity weighting on; compare per-kind F1 to most recent baseline
- [ ] Once histograms are in hand, consider lowering `pos_class_weight` (currently 3.0) since severity weighting partially overlaps with class up-weighting

---

## 2026-05-07 10:45 PT

**[DATA]** Fix anomaly length so the training window contains clean context (commit `fe2adb0`)

Files: `flex_gen/training/train_multivariate.py:_sample_window`

**What:** When sampling an anomaly window, the trainer used to pass no `length_frac` to `GeneratorConfig`, so `spec.py`'s default `length_frac ∈ [0.10, 0.30]` applied — relative to `seq_len = win_size × gen_context_factor = 512`, that's **51–154 ticks**. Since `win_size = 128`, the anomaly filled **40–100 % of every training window**. The trainer now computes `length_frac` relative to `win_size` directly: `anom_ticks = U[0.10, 0.25] × win_size = 13–32 ticks`, then converts to a `length_frac` relative to `seq_len` before passing it to the generator.

**Why:** With anomalies filling most of the window the model never saw clean context bordering an anomaly. Token-level prediction degenerated to "is this whole window anomalous?" rather than "where in this window is the anomaly?" — high token-F1 reflected the easier window-level task, not localisation. The fix narrows the trainer to the intended localisation problem.

**Experiment affected — pre-fix runs target a different task:**
- Run 1 (2026-05-06 13:58, combined F1 0.835), runs 3 and 4 (1+3 architecture), and earlier amplitude experiments were trained on the buggy regime. Their F1 numbers measure window-level rather than per-tick localisation — they're valid results on that easier variant but not directly comparable to post-fix runs.
- First post-fix run was run 2 (below, 2026-05-07 11:50). The post-fix localisation baseline is run 6 (2026-05-20, combined F1 0.425); current SOTA is sev_soft (2026-05-21, 0.439).

**TODOs:**
- [x] Verify anomaly occupies 10–25 % of `win_size` (commit message claims verified)
- [ ] Re-derive an apples-to-apples comparison: run the pre-`fe2adb0` code with `win_size=512` (matching the old effective ratio) to confirm the F1 collapse is task-difficulty, not training instability

---

## 2026-05-07 11:50 PT

**[TRAINING]** Run 2 — aggressive class-weight ablation `w_root=25 / w_desc=15`

Files: `flex_gen/training/checkpoints/multivariate_amplitude_v2/`, `flex_gen/training/train_multivariate.py`

**What:** 10 000-step amplitude run, 2+3 architecture, all hyperparameters identical to run 1 (below) **except** `w_root=25.0` and `w_desc=15.0` (vs session-5 defaults 8 / 10). Best == final at step 10 000: combined F1 **0.339** (root P=0.170 R=0.809 F1=0.280, desc P=0.279 R=0.720 F1=0.398, acc 0.671).

**Why:** Probe whether further up-weighting the rare classes would push F1 past run 1's 0.835.

**Experiment affected:** Decisive negative — root precision collapses to 0.17 because the model over-predicts class 1; accuracy drops 0.885 → 0.671. The 8 / 10 weights from session 5 are at or near the sweet spot; do not raise further. `best.pt == last.pt` (best F1 recorded only at the final eval) signals the run never converged.

**TODOs:**
- [x] Don't pursue higher class weights — settled

---

## 2026-05-06 13:58 PT (session 6)

**[TRAINING]** Run 1 — 2+3 architecture amplitude training, combined F1 **0.835** (pre-fix window-level task)

Files: `flex_gen/training/checkpoints/multivariate_amplitude/`, `flex_gen/training/train_multivariate.py`

> **Note — different task than post-fix runs.** This run trained before the 2026-05-07 10:45 PT anomaly-length fix (commit `fe2adb0`). The training windows had anomalies covering 40–100 % of the 128-tick window, so the model was effectively solving a **window-level** "is this window anomalous?" problem rather than the per-tick **localisation** problem the post-fix runs target. Both are valid supervised tasks but they're not directly comparable; the 0.835 here is a result on the window-level variant. The post-fix localisation baseline is run 6 (2026-05-20, combined F1 0.425); current localisation SOTA is sev_soft (2026-05-21, 0.439).

**What:** First 10 000-step amplitude run with the session-5 2+3 architecture (`num_layers=5`, `num_temporal_layers=2`, 680 323 params) and class weights `w_root=8.0`, `w_desc=10.0`. Best eval at **step 5 000**: combined F1 **0.835** (root P=0.769 R=0.943 F1=0.846, desc P=0.730 R=0.961 F1=0.823, acc 0.885). Final at step 10 000: combined F1 0.827 (root F1=0.864 — still improving; desc F1=0.791 — drifted down from peak).

**Why:** Realises the session-5 TODO: "Run full 10 000-step amplitude training with 2+3 and compare to run 4 best (combined 0.801)."

**Experiment affected:** *Originally* read as a +0.034 win over run 4 and a validation of the 2+3 architecture, but both numbers are now suspect — run 4 was on the same pre-fix regime. The 2+3 architecture decision needs re-evaluation against the post-fix task; current evidence (run 6) does not yet confirm or refute it.

**TODOs:**
- [x] Confirms 2+3 architecture decision from session 5 — **superseded; re-evaluate after run 6**
- [ ] Re-validate 2+3 vs 1+3 on the post-fix task before committing to it
- [ ] Train `extremum` and `mean` kinds — but with the post-fix config, not this run's metrics as a benchmark

---

## 2026-05-06 PT (session 5)

**[ARCHITECTURE]** 2+3 split: 2 temporal + 3 cross-node layers (num_layers 4→5)

Files: `flex_gen/training/train_multivariate.py`

**What:** `num_layers` default 4→5, `num_temporal_layers` default 1→2. No model code changes — `num_temporal_layers` was already a constructor argument. New param count: 680,323 (was 547,843, +24%, +132,480 = exactly one additional `TransformerEncoderLayer`).

**Why — capacity wall identified in run 4:**
Run 4 (10000 steps, 1+3 architecture) showed desc F1 peaked at **0.798 at step 5250** then oscillated between 0.68–0.77 for the remaining 4750 steps. Loss sparklines after step 7000 were nearly all `▁▁▁▁▁▁▁` — genuine convergence, not training instability. Every previous fix targeted training signal quality (class weights, N minimum, cosine LR, p_anom, more steps). Each produced a clear improvement. The final run showed no improvement from more steps — the only remaining lever is architectural capacity.

**Why 2 temporal (not staying at 1):** Root F1 continued improving in run 4 (0.804 → 0.838) while desc stalled. The temporal encoder still had room. A second temporal layer produces richer per-node temporal representations before the cross-node stage compares them — potentially lifting both classes by giving the cross-node encoder better features to work with.

**Why keep 3 cross-node:** Desc is the bottleneck and 3 cross-node layers has been consistently the allocation since the 1+3 switch. Adding a temporal layer while keeping cross-node capacity is the targeted intervention.

**Run 4 results (motivating this change):**
- Best combined F1: 0.801 at step 5250 (root 0.804, desc 0.798)
- Final combined F1: 0.781 (root 0.825, desc 0.737)
- Desc plateau confirmed: 4750 steps of additional training after peak produced no desc improvement

**Experiment affected:** Run 1 (session 6, same day) realised this architecture and beat run 4 by +0.034 combined F1 (0.835 vs 0.801). Validation tentative pending run-6 regression investigation (2026-05-20 entry at top).

**TODOs:**
- [x] Run full 10000-step amplitude training with 2+3 and compare to run 4 best (combined 0.801) — done, run 1
- [ ] If desc F1 pushes past 0.82, try d_model=256 as next capacity lever — trigger met by run 1 (desc 0.823)

---

## 2026-05-06 PT (session 4)

**[TRAINING]** Increase default steps 5000→10000

Files: `flex_gen/training/train_multivariate.py`

**What:** `steps` default changed from 5000 to 10000. Argparser default updated to match.

**Why:** Run 3 (cosine LR + p_anom=0.7) had its best checkpoint at the final step (5000) — not at an earlier peak like runs 1 and 2. The desc F1 trend sparkline at the end of run 3 showed `▇██`, still climbing. Root F1 trend showed `█▇▇▇`, essentially plateaued. Desc is the remaining bottleneck and it is not converged. Doubling steps costs the same compute per step and directly gives the cosine schedule more room to refine — the LR will now decay from 3e-4 to 3e-5 over 10000 steps instead of 5000, meaning the first 5000 steps match run 3 exactly and the second 5000 steps operate at a lower LR where fine-grained desc attribution learns.

**Experiment results (run 3 at 5000 steps, motivating this change):**
- Root F1: 0.810 (plateaued)
- Desc F1: 0.773 (still rising)
- Combined: 0.791 — best checkpoint at step 5000 (final step)

**TODOs:**
- [ ] Analyze 10000-step run — expect desc F1 to reach 0.80+
- [x] Consider 2+3 architecture — implemented 2026-05-06 after run 4 capacity wall

---

## 2026-05-06 PT (session 3)

**[TRAINING]** Cosine LR schedule; raise p_anom 0.5→0.7

Files: `flex_gen/training/train_multivariate.py`

**What:**

**1. `CosineAnnealingLR(T_max=steps, eta_min=lr_min=3e-5)`**
LR decays from 3e-4 → 3e-5 following a cosine curve over the full training run. Exposed as `--lr_min` (default 3e-5). Current LR printed in every log line so the decay is visible in the terminal.

**2. `p_anom` 0.5 → 0.7**
70% of windows per batch now contain an anomaly (was 50%).

**Why — cosine schedule:**
The amplitude 5000-step run showed two clear symptoms of a flat LR:
- **Mid-training plateau (steps 1250–1750):** eval F1 dipped from its step-1000 peak (root 0.657, desc 0.686) back to root 0.587, desc 0.602 before recovering. Cosine decay naturally reduces the step size as training progresses, smoothing over these oscillations.
- **Best checkpoint at step 4000, not step 5000:** final eval (root 0.809, desc 0.737) was below the step-4000 best (root 0.812, desc 0.766). The optimizer was still taking 3e-4 steps in the final 1000 steps — too large for fine-grained convergence. Decaying to 3e-5 gives the model 10× smaller steps in the final phase for precision refinement.

**Mathematical framing:** CosineAnnealingLR sets `lr(t) = lr_min + 0.5·(lr_max - lr_min)·(1 + cos(π·t/T))`. At t=0: lr=3e-4. At t=T/2 (step 2500): lr≈1.65e-4. At t=T (step 5000): lr=3e-5. The schedule is monotonically decreasing for a single cycle, which is what we want — no restarts.

**Why — p_anom 0.5→0.7:**
With p_anom=0.5 and batch_size=8, an average batch contains only 4 anomaly windows. Those 4 windows are the only source of class 1 and class 2 gradient. The other 4 windows only reinforce class 0. Raising to 0.7 gives 5-6 anomaly windows per batch on average — 25-50% more positive-class gradient per step at no extra compute cost.

**Experiment affected:** Next amplitude run and all subsequent kind runs.

**TODOs:**
- [ ] Run full 5000-step amplitude training with cosine + p_anom=0.7 and compare to previous best (combined F1 0.789)
- [x] Raise p_anom — done
- [x] Add cosine LR schedule — done

---

## 2026-05-06 PT (session 2)

**[ARCHITECTURE] [TRAINING]** 1-3 temporal/cross-node split; N≥2 minimum; desc class weight raised

Files: `flex_gen/models/multivariate_transformer.py`, `flex_gen/training/train_multivariate.py`

**What — three targeted fixes for desc F1 plateau observed in amplitude 5000-step run:**

**1. Minimum N=2 (was N≥1) in both training and eval loops**
Changed `rng.integers(1, max_vars+1)` → `rng.integers(2, max_vars+1)` in both the training step loop and `evaluate()`.

**Why:** With N=1 there are zero edges, zero descendants, and every `anomaly_labels` entry for class 2 is structurally impossible. ~20% of training steps (uniform sample from {1,2,3,4,5}) provided zero desc gradient AND actively reinforced desc=0 predictions through shared weights. Evidence from the amplitude run: every N=1 step in the log showed desc F1 = 0.000 with no exception across all 5000 steps.

**2. Class weight rebalance: `w_root` 10→8, `w_desc` 4→10**

**Why:** Root detection was solved — final eval root F1 = 0.857. Continuing to upweight root provides no benefit and draws gradient budget away from the harder problem. Desc precision at final eval was only 0.365, meaning 63.5% of predicted-desc tokens were false positives. Raising `w_desc` to 10 (equal to old `w_root`) forces the model to penalise missed descendants as seriously as missed root-cause tokens.

**Mathematical framing:** CrossEntropy with class weights is equivalent to resampling the dataset so class `k` appears `w_k` times more often. Setting `w_desc=10` is equivalent to presenting every descendant token 10× to the loss function — exactly the correction needed when desc tokens are structurally sparse.

**3. Layer split: 2+2 → 1+3 temporal/cross-node**
Added `num_temporal_layers: int = 1` constructor argument to `MultivariateAnomalyTransformer`. Default split: 1 temporal + 3 cross-node (was `num_layers//2` = 2+2).

**Why:** Root F1 = 0.857 with 2 temporal layers proves temporal detection was already solved. For amplitude/mean/extremum, 1 temporal attention pass is sufficient — these anomalies are sustained shifts or single-tick spikes that are locally obvious. Cross-node attribution (desc) is the bottleneck: the model must compare representations across N≤5 nodes at each timestep to decide root vs descendant vs normal, and that comparison benefits from more composition rounds. Reallocating one temporal layer to the cross-node stack costs nothing in parameters (same `num_layers=4` total) and triples the cross-node capacity (2→3 layers). A 2-3 split (adding a layer) was considered but rejected — it would add ~25% parameters and is unnecessary while the simpler rebalancing hasn't been tried first.

**Verified:** Smoke test (3 steps, amplitude): `class_weights=[1.0, 8.0, 10.0]`, no N=1 steps sampled, desc F1 0.244 > root F1 0.209 at eval — desc already receiving more signal than root at random init.

**Experiment affected:** Next full training run for all three kinds.

**TODOs:**
- [ ] Run full 5000-step amplitude training with these three fixes and compare to baseline (root F1 0.857, desc F1 0.432)
- [x] Try 2+3 split — done 2026-05-06

---

## 2026-05-06 10:46 PT

**[TRAINING]** Add terminal training visualisations

Files: `flex_gen/training/train_multivariate.py`

**What:** Three Unicode terminal displays added to the training loop:
- **Loss sparkline** (▁▂▃▄▅▆▇█) — rolling last-30-steps history printed every `log_every` steps
- **Prediction class distribution** — fraction of all (B×N×W) tokens predicted as each class: `0: 72%  1: 14%  2: 13%`. The primary collapse detector: if classes 1 and 2 stay near 0% the model is predicting all-normal and not learning despite a low training loss
- **F1 bar + trend sparkline** at each eval — `[████████░░░░░░] 0.412  trend ▁▂▃▄` — filled bar for current F1 and sparkline over all eval checkpoints so far for both root and desc classes

**Why:** Training output was opaque raw numbers. Early runs showed the flat model had root/desc F1 of 0.000 at step 1 while reporting 86% accuracy — without the pred dist display this looked like it might be learning. The display makes the all-zeros collapse immediately visible.

**Experiment affected:** All future training runs for all three kinds.

**TODOs:**
- [ ] Add gradient norm to log line — catch gradient explosion/vanishing early

---

## 2026-05-06 10:31 PT

**[ARCHITECTURE] [TRAINING]** Replace flat joint attention with factored temporal + cross-node attention; tighten defaults

Files: `flex_gen/models/multivariate_transformer.py`, `flex_gen/training/train_multivariate.py`

### What was reverted

The initial flat `MultivariateAnomalyTransformer` (added 2026-05-05, same session) flattened all N×W tokens into a single sequence and ran one bidirectional encoder over them — identical in structure to `rcsm/src/transformer.py`. This was replaced entirely with the factored design below.

**Reverted architecture (flat, 2026-05-05):**
```
(B, N, W) → reshape(B, N*W, 1) → input_proj → (B, N*W, d_model)
          + var_emb[0..N-1 repeated W times]
          + time_emb[0..W-1 tiled N times]
→ single TransformerEncoder (4 layers) over N*W tokens
→ Linear head → (B, N*W, 3) → reshape(B, N, W, 3)
```
Defaults: `win_size=500`, `batch_size=32`, `d_model=128`, `nhead=4`, `num_layers=4`, `dim_feedforward=256`. Parameter count: 595,459.

### Why it was replaced

**Problem 1 — attention complexity is O((N·W)²).**
With N=5, W=500: sequence length = 2,500. Attention complexity per head = 2,500² = **6,250,000 pairs**. Even after reducing to W=128: 640² = **409,600 pairs per head**. On CPU with batch_size=32 this was ~10–30 seconds per step, making 5,000 steps take days.

**Problem 2 — extreme class imbalance from long windows.**
For `extremum` (1-tick spike on 1 node): with N=5, W=500 there are 2,500 tokens per sample and only 1 is class 1 (root-cause). That is 0.04% positive rate. Even with `w_root=10` the model collapses to predicting all class 0. Reducing to W=128 brings it to 0.16% — still very sparse, but 4× less extreme.

**Problem 3 — temporal detection and cross-node attribution mixed in same layers.**
Root-cause detection requires recognising temporal anomaly patterns within a single node's window. Descendant attribution requires comparing token representations across nodes at the same timestep. These are structurally different problems. A flat encoder applies the same attention to both, which means gradients from both tasks compete and interfere in the same weight matrices.

### New factored design

```
(B, N, W) → input_proj + var_emb + time_emb → (B, N, W, d_model)

Stage 1 — temporal encoder (num_layers//2 = 2 layers):
  reshape(B*N, W, d_model)    # treat each (batch, node) as its own W-length sequence
  TransformerEncoder           # tokens within a node attend across W timesteps ONLY
  reshape(B, N, W, d_model)   # nodes are physically separated — no cross-node attention

Stage 2 — cross-node encoder (num_layers - num_layers//2 = 2 layers):
  permute(0,2,1,3).reshape(B*W, N, d_model)   # treat each (batch, timestep) as its own N-length sequence
  TransformerEncoder                            # tokens at a timestep attend across N nodes ONLY
  reshape(B, W, N, d_model).permute(0,2,1,3)  # reshape back to (B, N, W, d_model)

Linear head → (B, N, W, 3)
```

**Complexity reduction (N=5, W=128, 4 heads):**

| Design | Attention pairs per head | Total |
|--------|--------------------------|-------|
| Flat | (N·W)² = 640² | 409,600 |
| Stage 1 temporal | N · W² = 5 · 128² | 81,920 |
| Stage 2 cross-node | W · N² = 128 · 25 | 3,200 |
| **Factored total** | | **85,120 (~5× cheaper)** |

The mathematical justification for separating the stages: the two tasks have different inductive biases. Temporal anomaly detection benefits from attending across a long axis (W=128 timesteps) with fixed variable identity — essentially a 1-D sequence labelling problem. Cross-node attribution benefits from attending across a short axis (N≤5 nodes) with fixed time — essentially a set-comparison problem at each tick. Forcing a single encoder to learn both biases simultaneously is unnecessary and inefficient.

**Defaults updated:**
- `win_size`: 500 → 128 (4× fewer tokens per sample; extremum imbalance 0.04% → 0.16%)
- `batch_size`: 32 → 8 (CPU-feasible; each step now ~1–3s instead of 10–30s)
- Parameter count: 595,459 → 547,843 (reduced despite two separate encoders because the flat design's single encoder was wider to compensate)

**Experiment result (smoke test, 5 steps, amplitude, batch_size=4):**
- Step 1: root F1=0.010, desc F1=0.027
- Eval (5 steps): root F1=**0.341**, desc F1=0.038, acc=0.387
- Compare to flat model eval at step 1: root F1=**0.000**, desc F1=0.000
- Root recall jumped from 0.000 to 0.629 after just 5 steps — the factored temporal encoder immediately finds the amplitude signal without needing to simultaneously solve cross-node attribution.

**TODOs:**
- [x] Try 1 temporal + 3 cross-node split — done 2026-05-06
- [ ] Benchmark wall-clock time per step vs flat design on same hardware

---

## 2026-05-05 18:43 PT

**[ARCHITECTURE] [TRAINING] [DATA]** Initial multivariate transformer + training loop; mean shift signal fix

Files: `flex_gen/models/multivariate_transformer.py`, `flex_gen/models/univariate_transformer.py`, `flex_gen/models/__init__.py`, `flex_gen/training/train_multivariate.py`, `flex_gen/anomalies/spec.py`

### Architecture (initial flat version — later replaced same session)

`MultivariateAnomalyTransformer`: per-(node,timestep) 3-class classifier. Flat joint attention over all N×W tokens. Shared weights across all N from 1 to `max_vars=5` — variable and time embeddings summed with projected scalar, then one bidirectional `TransformerEncoder`.

```
Input  (B, N, W)  →  flatten  →  (B, N*W, d_model)  →  4-layer encoder  →  (B, N*W, 3)  →  reshape  →  (B, N, W, 3)
```

Hyperparameters: `d_model=128`, `nhead=4`, `num_layers=4`, `dim_feedforward=256`, `dropout=0.1`, `win_size=500`, `batch_size=32`. 595,459 parameters.

`UnivariateAnomalyTransformer`: binary (normal / anomalous) 2-class classifier for single-node series. Shallower: `d_model=64`, `nhead=4`, `num_layers=2`, `dim_feedforward=128`. Registered as sanity-check model — confirms a transformer can detect simple spike anomalies before tackling 3-class multivariate attribution.

### Training loop design

Online generation — every batch freshly generated by `FlexibleGenerator`, no on-disk dataset. `N` sampled uniformly from `{1,...,max_vars}` each batch so the model sees all graph sizes during training.

Loss: `CrossEntropyLoss(weight=[w_normal=1.0, w_root=10.0, w_desc=4.0])`. Class weights chosen to compensate imbalance: with `amplitude` on 1 of N=5 nodes and a 20% window, class 0 tokens ≈ 84%, class 1 ≈ 4%, class 2 ≈ 12%. Setting `w_root=10` means a missed root-cause token costs 10× a normal token in the loss — forces the model to attend to the rare class rather than defaulting to all-zeros.

Checkpoint strategy: saves `last.pt` every `eval_every=250` steps and `best.pt` when combined F1 = (root_F1 + desc_F1) / 2 improves. Also adds `load_checkpoint()` helper so inference needs no boilerplate beyond loading the file.

Supported kinds: `amplitude`, `extremum`, `mean`.

### Data fix: mean shift range

`spec.py`: mean anomaly shift range changed from `[-1.0, -0.5] ∪ [0.5, 1.0]` → `[-2.0, -1.0] ∪ [1.0, 2.0]`.

**Why:** `flex_gen` z-scores each node's output over the full generated length. With `gen_context_factor=4`, the anomaly window is ~25% of the normalisation span — a shift of 0.5 in raw units survives as roughly 0.125 standard deviations after normalisation, which is visually invisible and not learnable. Doubling the minimum shift to 1.0 produces a 0.25 σ shift after normalisation, consistently visible as a step-change.

**Mathematical reasoning:** If the anomaly occupies fraction `f = 1/context_factor = 0.25` of the series, the z-score normalises the mean as `μ_norm ≈ f·shift`, so a shift of `s` in raw units becomes `s·f / σ` ≈ `s · 0.25` in z-score units (assuming σ≈1 outside anomaly). To guarantee a ≥0.25 σ effect, need `s ≥ 1.0`. This is why the lower bound was raised from 0.5 to 1.0.

**Experiment affected:** All `mean` kind training runs from this point forward generate a stronger signal.

**TODOs:**
- [x] Identify flat attention bottleneck — done, led to factored architecture (2026-05-06)
- [ ] Run full 5000-step training for all three kinds after architecture fix

---

## 2026-05-05 15:30 PT

**[DATA] [PIPELINE]** 6-stream RNG architecture; causal + GFC anomaly kinds; univariate transformer scaffold

Files: `flex_gen/generator.py`, `flex_gen/anomalies/causal.py`, `flex_gen/anomalies/generating_function.py`, `flex_gen/anomalies/spec.py`, `flex_gen/anomalies/registry.py`, `flex_gen/structural/weighted_sum.py`, `flex_gen/base/chaotic.py`, `flex_gen/models/transformer.py` (univariate scaffold, later superseded), `flex_gen/training/train_univariate.py`, `flex_gen/tests/test_rng_isolation.py`

### 6-stream RNG architecture

**Before:** Generator used a single `np.random.Generator(seed)` that was consumed sequentially through the pipeline. Adding `anomaly_config` consumed RNG between base generation and structural generation, shifting the structural seed and changing edge weights. Result: `generate(seed=N)` and `generate(seed=N, anomaly_config={...})` produced different DAGs and edge weights — clean and anomaly datasets were not comparable.

**After:** `np.random.SeedSequence(seed).spawn(6)` derives six independent child generators: `dag`, `base`, `observed`, `anom`, `struct`, `causal`. Each pipeline stage reads from its own stream. Adding or removing anomaly config only touches the `anom` stream; `dag`, `base`, `struct` are unaffected.

**Mathematical basis:** `SeedSequence.spawn(n)` uses a counter-based PRNG derivation that guarantees the child sequences are statistically independent — no cross-stream correlation regardless of how many values are consumed from any one stream. This is a formal independence guarantee, not just empirical.

**Consequence:** `generate(seed=N)` and `generate(seed=N, anomaly_config={...})` are now bit-identical on DAG, observed set, and edge weights. The only difference is the anomaly injection.

**`generate_twin()` added:** Returns `(ds_clean, ds_anom)` sharing upstream artifacts physically. Both datasets are bit-identical post-z-score outside the anomaly window. Critical for chaotic base recipes: `causaldynamics.solve_random_systems` uses joblib parallel workers that consume `np.random` state non-deterministically across worker firing order, so two standalone `generate()` calls with the same seed produce different trajectories. `generate_twin()` solves this by generating one trajectory and sharing it.

### New anomaly kinds (causal post-structural)

All three operate on `full_ts` after structural propagation — they cannot be applied pre-structurally because they modify the causal relationships themselves rather than the base signal:

- `child_as_cause` — scales all parent→child edge weights by a factor (0.0 removes all parents, 5.0 amplifies them). Simulates a regime change where a child node's relationship to its parents shifts. Works for composite + chaotic.
- `structural_intervention` — zeros one specific parent→child edge weight for the anomaly window. Models a broken causal link (sensor failure, process cutoff). Requires adjacency matrix to identify valid parents.
- `noise_inflate` — multiplies the node's residual noise by a factor sampled from U(3, 8). Simulates increased measurement noise or process variance without changing the causal structure.

### `generating_function_change` (pre-structural, composite + chaotic)

Replaces the base generating function for the target node's anomaly window with a different one:
- Composite: resamples (seasonality, trend, volatility) components to a different combination
- Chaotic: integrates the node forward under a different ODE system, starting from the current state

This is the most structurally faithful anomaly — the node's underlying dynamics change, which then propagates through the DAG exactly as a real distributional shift would.

### Univariate transformer scaffold (later superseded by multivariate)

`flex_gen/models/transformer.py` added as the initial single-series baseline. Hyperparameters: `d_model=96`, `nhead=4`, `num_layers=3`, `dim_feedforward=128·3=384`, `win_size=500`, `batch_size=32`, `lr=3e-4`. Binary output (normal / anomalous). Online training via `train_univariate.py` with the same online-generation loop design later used for multivariate.

**This file was deleted** in the 2026-05-05 multivariate commit (same session) and its content split into `univariate_transformer.py` (model) and `train_univariate.py` (trainer), which remain.

**TODOs:**
- [x] Port 6-stream RNG to multivariate training — done implicitly (FlexibleGenerator used directly)
- [x] Validate RNG independence with tests — `test_rng_isolation.py` added, 301 lines, all passing

---

## 2026-04-23 14:24 PT

**[DATA]** Restrict anomaly targets to observed nodes; fix clean/anomaly DAG divergence

Files: `flex_gen/generator.py`, `flex_gen/anomalies/spec.py`, `flex_gen/notebooks/recipe_gallery.ipynb`

**What:**
- `_select_observed` moved to before anomaly injection in the pipeline. Previously it ran after, so the anomaly RNG was consumed before the observed-node selection RNG — meaning clean and anomaly runs with the same seed selected different observed nodes.
- `sample_spec` gains `observed_mask` parameter; `_resolve_target` for `'random'` and `'root'` targets now restricts to observed nodes only. Explicit integer targets bypass the restriction (escape hatch for debugging hidden-node injection).
- Recipe gallery resolves `None` seeds to a concrete integer once and reuses it for both clean and anomaly calls.

**Why:** Injecting anomalies onto hidden (unobserved) nodes produced ground-truth labels that no model could ever observe. The DAG divergence bug meant the clean and anomaly plots in the recipe gallery showed different underlying graph structures — making the visual comparison meaningless and the labelled data unusable for training.

**Bug details:** With the old pipeline order, the anomaly RNG consumed approximately 3–7 random values (target node selection, window sampling, parameter sampling) before the observed-selection RNG ran. This shifted the observed-selection stream by those 3–7 values, producing a different `observed_indices` array. The fix: all pre-structural pipeline state (DAG, base, observed set) is finalized before the anomaly RNG is touched.

**Experiment affected:** Recipe gallery cache invalidated — all pickles regenerated. All labelled datasets from this point forward guarantee anomalies are on observable nodes.

**TODOs:**
- [x] Verify tests pass with new observed-mask threading — 109/109 passing

---

## 2026-04-21 18:53 PT

**[DATA]** Initial GutenTAG-style anomaly injection system

Files: `flex_gen/anomalies/__init__.py`, `flex_gen/anomalies/pointwise.py`, `flex_gen/anomalies/composite_aware.py`, `flex_gen/anomalies/labels.py`, `flex_gen/anomalies/registry.py`, `flex_gen/anomalies/spec.py`, `flex_gen/generator.py`, `flex_gen/types.py`, `flex_gen/notebooks/recipe_gallery.ipynb`

**What:** 9 anomaly kinds across two injection stages:

*Pre-structural (composite base only — chaotic raises `NotImplementedError` until 2026-05-05):*
- **Pointwise** (mutate individual timestep values): `amplitude` (multiply window by factor), `extremum` (single-tick spike), `mean` (constant additive shift), `platform` (clamp to fixed value), `trend` (linear ramp), `variance` (rescale noise within window)
- **Composite-aware** (mutate base-generation parameters): `frequency` (stretch/compress seasonal frequency by factor ∈ [0.3,0.6] ∪ [1.7,3.0]), `pattern` (swap waveform shape: sine/square/triangle), `pattern_shift` (phase-shift seasonal component by Δφ ∈ [π/2, 3π/2])

Injection point: between base generation and structural equations. This means perturbations propagate through the DAG naturally — a root-cause anomaly in node 0's base series affects all downstream children through the structural equations, producing realistic correlated anomaly patterns.

`GeneratedDataset` gains:
- `anomaly_labels: (T, N) int8` — 0=normal, 1=root-cause, 2=DAG-descendant
- `anomaly_specs: list[dict]` — full spec of every injection (kind, node, start, length, params)

Label convention `1 vs 2` is intentional: root-cause (directly perturbed) and descendant (propagated) are structurally different fault types. Collapsing to binary loses the most scientifically valuable signal.

**Why:** Generator produced clean synthetic time series with no way to inject known anomalies. Supervised anomaly-detection training requires (signal, label) pairs where the label is ground-truth — not heuristic. By injecting at a known location with a known kind, every label is exact.

**34 new tests added.** Full suite: 109/109 passing.

**TODOs:**
- [x] Add causal post-structural kinds — done 2026-05-05
- [x] Add `generating_function_change` — done 2026-05-05
- [x] Extend to chaotic base — done 2026-05-05
- [x] Restrict targets to observed nodes — done 2026-04-23

---

## 2026-04-16 08:56 PT

**[DATA]** Auto-randomise all generator config knobs; drop 3-D Moirai path

Files: `flex_gen/config.py`, `flex_gen/generator.py`, `flex_gen/DATASET_GENERATION_SETTINGS.md`

**What:** Generator now auto-samples all major config dimensions from documented distributions when left unset:

| Parameter | Auto-sample distribution |
|-----------|--------------------------|
| `num_nodes` | U[5, 20] integer |
| `observed_fraction` | U[0.1, 1.0] |
| layered `p_adj` / `p_skip` / `node_layer` | uniform per docs |
| powerlaw `redirect_prob` | U[0, 0.5] |
| composite seasonality / trend / volatility | per-component distributions |
| chaotic noise | U[0, 0.05] |
| weighted-sum `p_zero` | U[0, 0.3] |
| flow `split_noise` | U[0, 0.2] |

All resolved values echoed into `ds.config` — the snapshot is JSON-serialisable and reproducible from seed alone.

**Why:** Fixed defaults produced datasets with nearly identical structure across seeds. When training a model on many seeds, structural similarity means the model sees the same DAG topology and similar signal characteristics repeatedly — it fits to the distribution rather than learning general patterns. Auto-randomisation ensures that even two datasets with the same family combination (e.g. `layered+composite+weighted_sum`) are structurally different.

3-D Moirai path dropped: the `causaldynamics` embedding pipeline was handling chaotic nodes as `(N, T, 3)` tensors but the Moirai model was designed for `(N, T, 1)` — passing 3-channel input required channel replication or projection hacks that degraded embedding quality. Collapsed to scalar-channel `(N, T, 1)` path for all base families.

**Experiment affected:** Recipe gallery and all downstream training data diversified.

**TODOs:**
- [x] Document all distributions in `DATASET_GENERATION_SETTINGS.md` — done

---

## 2026-04-14 18:13 PT

**[PIPELINE]** Refactor `root_only_base`; split Moirai embedding pipeline by base family

Files: `flex_gen/base/chaotic.py`, `flex_gen/base/composite.py`, `flex_gen/generator.py`, `flex_gen/notebooks/moirai_embedding_pipeline.ipynb`

**What:**
- `root_only_base` mask plumbed through `BaseSeriesGenerator.generate_all` as `root_mask: Optional[np.ndarray]`. Generators skip non-root nodes entirely instead of generating a full series then post-zeroing it. `CompositeBaseGenerator` iterates only over active indices; non-root columns stay zero. `base_meta` records `None` for skipped nodes.
- Moirai utilities route by `base_family`: chaotic → `(N, T, 3)` from `base_meta['raw_trajectories']`; composite → `(N, T, 1)` from `full_series`. Embeddings extracted per-series as independent univariate batch items.

**Why:** Post-zeroing generated a full composite series for every non-root node (wasted compute) and left zeros in the structural equations that interacted unexpectedly with the `flow` accumulator. Routing Moirai by base family ensures each dataset type gets the correct tensor shape — chaotic attractors have meaningful 3-D geometry that the 3-channel path preserves.

**All 68 tests passing.**

---

## 2026-04-14 18:12 PT

**[DATA]** Add linear-projection readouts for chaotic nodes

Files: `flex_gen/config.py`, `flex_gen/base/chaotic.py`

**What:** `ChaoticBaseConfig` gains `projection` field with four readout modes:
- `coord_k` — extract coordinate k (x/y/z) of the ODE state (original behaviour)
- `random_coord` — pick a random coordinate per node
- `fixed_projection` — user-specified (a, b, c) linear weights: `scalar = a·x + b·y + c·z`
- `random_projection` — per-node random unit vector projected onto the ODE state

All four unified into a single einsum path; coordinate selection is handled as a one-hot special case of linear projection.

**Mathematical reasoning:** A chaotic attractor lives on a low-dimensional manifold in ℝ³ (e.g. Lorenz on a 2-D surface embedded in ℝ³). Extracting a single coordinate discards most of the dynamical information — for Lorenz, projecting onto x captures ~60% of variance while y and z capture the oscillation structure. A random linear projection onto a unit vector samples a random direction in ℝ³, capturing a different cross-section of the attractor and producing a more diverse set of scalar readouts from the same underlying ODE system.

`base_meta` gains `readout_mode` and `projection_per_node (N, 3)`.

**Experiment affected:** Chaotic base datasets. Composite unaffected.

**3 new tests. All 68 tests passing.**

---

## 2026-03-19 11:08 PT

**[PIPELINE]** Initial flex_gen package; Moirai multi-embedding experiment

Files: `flex_gen/` (new package — all of `generator.py`, `config.py`, `types.py`, `dag/`, `base/`, `structural/`), `flex_gen/GUIDE.md`, `flex_gen/README.md`

**What:** `flex_gen` created as a unified synthetic multivariate causal-time-series generator, porting composite-base ideas from `rcsm` and integrating `causaldynamics` chaotic attractors. Three orthogonal axes:

| Axis | Choices |
|------|---------|
| DAG topology | `layered`, `powerlaw` |
| Base series | `composite` (S+T+V), `chaotic` (3-D ODE) |
| Structural equation | `weighted_sum`, `flow` |

Single API: `FlexibleGenerator().generate(config)` → `GeneratedDataset`. All 8 family combinations valid. Reproducible: same seed → same dataset.

**Moirai embedding experiment:** Tested four extraction strategies on the Moirai foundation model:
- `middle_last` — last token of middle layer
- `middle_mean` — mean-pooled middle layer (**best result**)
- `penultimate_last` — last token of penultimate layer
- `penultimate_mean` — mean-pooled penultimate layer

**Result:** `middle_mean` (mean pooling over all timesteps in the middle transformer layer) produced the cleanest UMAP separation between recipe families. Last-token extraction was sensitive to the final values of the series and didn't aggregate global structure. Penultimate layer had less semantic content than the middle layer for this domain.

**Why flex_gen over rcsm + causaldynamics separately:** `rcsm` generated composite-base data; `causaldynamics` generated chaotic-base data. They had different APIs, different output formats, and neither supported the other's anomaly kinds or structural equations. `flex_gen` provides a single interface over all combinations and a common `GeneratedDataset` output type that carries full provenance (config, base_meta, edge_meta).

---

## Pending TODOs (open across all entries)

### Architecture
- [x] Try 1 temporal + 3 cross-node layer split — done 2026-05-06
- [~] Try 2 temporal + 3 cross-node layer split — done 2026-05-06 session 5; run-1 "validation" invalidated by anomaly-length fix; needs re-evaluation against post-fix task
- [ ] Re-validate 2+3 vs 1+3 architecture on the post-fix localisation task (head-to-head with same data regime)
- [ ] Benchmark factored vs flat wall-clock time per step on same hardware
- [ ] Try `d_model=256` as next capacity lever (post-fix task may need more capacity)

### Training
- [x] Set minimum N=2 during training — done 2026-05-06
- [x] Rebalance class weights: `w_root=8, w_desc=10` — done 2026-05-06
- [x] Add cosine LR schedule — done 2026-05-06
- [x] Raise `p_anom` to 0.7 — done 2026-05-06
- [x] Run >5000 steps after applying above fixes — done by run 6 (10 000 steps)
- [ ] Lower `w_desc` from 10 toward 6–8 — run-6 desc precision is 0.30 (over-predicting class 2)
- [ ] Increase `eval_batches` to 20–32 — 8-batch eval is too noisy given N variation per batch and 50% clean ratio
- [ ] Train `extremum` and `mean` kinds with the post-fix config
- [ ] Optionally wire severity-weighted CE into `train_multivariate.py` (currently univariate-only) and A/B against run 6
- [ ] Add gradient norm to log line

### Data
- [x] Fix anomaly length so it occupies 10–25 % of `win_size` instead of 40–100 % — done 2026-05-07 (commit `fe2adb0`)
- [~] Change default `p_zero` from `uniform(0,0.3)` to `0.0` — done in working tree 2026-05-19; **uncommitted, needs committing**
- [ ] Commit the working-tree `p_zero=0` change (currently uncommitted)
- [ ] Verify desc tokens actually exist in generated batches for small N — check that the DAG always has at least one root→child edge when N=2
- [ ] Stash-revert smoke test: revert `p_zero` to `uniform(0,0.3)` and run 1 000 amplitude steps to quantify its effect size in isolation
