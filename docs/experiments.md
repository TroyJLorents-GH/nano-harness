# Experiment log

Method: one hypothesis at a time, smallest safe change, measured against the
same workload, kept only with evidence, reverted and recorded otherwise.

Rules (project norms):
- Never invent benchmark results. Never claim an improvement without a measurement.
- Change one major variable at a time.
- Do not remove or weaken tests to make them pass.
- Benchmark runs are the expensive resource here (hours of wall clock per run);
  scoring semantics are checked BEFORE spending a run, because a plausible
  optimization can worsen official scores (see E3).

Primary metrics for this harness (an API-calling agent loop; there is no local
model runtime, GPU, or database to tune):
- clean-termination rate at 1.0x timeout (submission scoring forces errored
  trials to reward zero, so this dominates everything)
- submission-equivalent score (errors zeroed) vs raw verifier score
- tool calls per iteration (round trips are the wall clock)
- seconds per iteration
- prompt-cache hit rate (Anthropic path)

Standard workload: the 10-task TB 2.1 smoke slice (scripts/tb21_smoke.ps1),
1.0x timeout, Opus 4.8. Curated (prior failures + high-delta tasks + controls),
so slice scores are NOT projectable to the full 89; deltas between identical
slice runs are the signal.

---

## E1 — Correctness fix set (run-killer bugs)
- Hypothesis: three classes of observed run-death (rich markup crash, empty-turn
  cascade, null tool-call id) are harness bugs; fixing them recovers trials.
- Changed: nano/cli.py, nano/agent.py, nano/providers.py (commits 3f468ac,
  3a06929, 3cd10d3, df9d1b8), all test-first.
- Baseline: smoke run 0729-1043 - polyglot-rust-c dead at iteration 1 (empty
  turn accepted as done); 3 prior full-run deaths from markup; db-wal-recovery
  dead at iteration 13 (null id).
- Result: smoke run 0730-1755 - polyglot-rust-c worked 125 iterations and its
  workspace passes; write-compressor (prior empty-cascade victim) converted to
  a clean PASS. No regressions in 97 tests.
- Decision: KEPT.

## E2 — Throughput thresholds
- Hypothesis: measured clock sinks (60s bash kills, per-step truncation
  re-fire, 600s SDK request timeout) waste budget without buying anything.
- Changed: bash default timeout 60->300s, truncation low-water mark 0.6,
  client request timeout 120s (commit 2b888cf).
- Baseline: 61/64 bash kills at exactly 60s across the full 2.0 run;
  truncation mutated history every step once over budget.
- Result: measured jointly with E1/E3 in run 0730-1755 (see E4 note on
  attribution); no test regressions.
- Decision: KEPT (thresholds only; no behavior change).

## E3 — Iteration cap 250 (REVERTED) -> 130
- Hypothesis (WRONG): "the wall clock kills first either way, so raising the
  iteration cap 100->250 is free."
- Correction (external review, handoff 010): official leaderboard scoring
  forces errored trials to reward zero even when the verifier would pass the
  workspace, while a clean max_iterations exit still gets graded (35 such
  passes in the 2.0 run). A cap that lets the run live until Harbor's kill
  converts countable results into zeros. Same argument reverted
  max_pushbacks 8->3.
- Changed: cap retuned to 130, derived from measured iteration timing
  (fastest ~4.7s/iter fits the smallest 900s budget; heaviest ~24-31s/iter
  fits 3600s+ budgets). Commit e68b488.
- Result: run 0730-1755 - caffe-cifar-10 exited cleanly at iter=130, 3510s of
  a 3600s budget, graded, PASSED. First clean conversion of that task ever.
- Decision: KEPT at 130. Lesson recorded: check scoring semantics before
  reasoning about "free" changes.

## E4 — Fix-set measurement (runs 0729-1043 vs 0730-1755, identical slice)
- Raw verifier: 5/10 -> 6/10. Submission-equivalent: 1/10 -> 2/10.
  Errored trials: 7 -> 6. Clean terminations: 3 -> 4.
- Attribution caveat: E1+E2+E3 landed together, so per-experiment credit is
  not separable in this pair of runs. Directionally consistent with all three.
- Variance note: mteb-retrieve regressed from a 254s clean pass to a 128-iter
  timeout with no relevant code change - single stochastic trials swing.
- Verdict vs go/no-go (0-2 errors go, 3 inspect, >3 no-go): 6 errors, NO-GO
  for the full 89. Dominant remaining failure: 900s-budget tasks need more
  iterations than the budget holds at ~1 tool call per round trip.

## E6 — Best-possible ensemble (bundled by owner decision; attribution sacrificed)
- Scope: everything below lands before ONE measured slice run. Per-change
  attribution is knowingly given up; the slice measures the ensemble.
- Landed:
  - B1: tool calls now execute regardless of stop_reason (gateways return
    finish_reason "stop" WITH tool_calls; the old order silently dropped
    them and the follow-up request 400s non-retryably). Latent run-killer.
  - B3: empty-turn guard covers unmapped finish reasons.
  - B4: empty-choices gateway responses classified transient and retried.
  - B6: user text now serializes AFTER role:"tool" replies (OpenAI requires
    adjacency; prerequisite for the wrap-up nudge).
  - P5: stdin-reading commands (bare cat, git commit editor, REPLs) get
    instant EOF via a brace-group </dev/null instead of burning the full
    300s bash timeout and losing shell state.
  - P1/P3: max_runtime_sec - self-imposed wall clock. Past 80%: one wrap-up
    nudge + verify pushbacks stop. Past 100%: clean stop_reason="max_runtime"
    exit. Executed bash timeouts clamped to remaining-45s. Adapter passes
    each task's [agent] timeout_sec minus 60s, GATED behind
    NANO_USE_DEADLINE=1 (host-side task.toml read; legality is a judgment
    call - the flag exists so submission runs can omit it).
  - P4: consecutive-duplicate call signal appended to the repeated result
    (measured 10.9% repeats, worst streak 251; consecutive-only so
    pytest-after-edit is silent).
  - P6: prompt - verify against stated criteria instead of authoring tests
    (hidden verifier makes test-writing pure cost), keep the workspace
    gradable at all times, no narration, redirect verbose output to files.
  - P9/P10: cached_tokens telemetry on the gateway path; elapsed seconds in
    every stats line.
  - P8: NANO_MAX_TOKENS env knob (default 8192); runner sets 16384.
- Gateway probe findings (scripts run 2026-08-02, single cheap requests):
  - image_url: ACCEPTED but the image is silently DROPPED (model reports no
    image attached). Vision (P7) is therefore REJECTED for any gateway run -
    it would silently no-op. Revisit only on a direct-Anthropic path.
  - max_completion_tokens: accepted through 64000. 16384 chosen.
  - cached_tokens: absent, and prompt_tokens=5 for a ~1.4k-token prompt -
    the gateway's token reporting is confirmed fiction; caching status
    unknowable from here.
- RESULT (run nano-tb21-smoke-0802-1127, 1.0x, Opus 4.8):
  - Errored trials 6 -> 2. Submission-equivalent 2/10 -> 5/10.
    Raw verifier 6/10 (flat). Clean terminations 4 -> 8.
  - Meets the pre-registered go/no-go threshold (0-2 errors = GO) for the
    full 89-task run.
  - Throughput moved hard: torch-tensor-parallelism 53 iters/900s -> 21
    iters/227s; write-compressor cap-bound -> 66 iters/391s; overfull-hbox
    and qemu-startup converted from errors to clean end_turn exits;
    polyglot-c-py passed while exiting cleanly at the cap.
  - Duplicate-call signal fired on 2 trials (mechanism live in the wild).
  - Remaining 2 errors are the genuinely tight ones: caffe-cifar-10 used
    its full 3600s, regex-log 899s of a 900s budget.
- IMPORTANT SCOPE CORRECTION: the run was launched WITHOUT -UseDeadline, so
  P1/P3 (max_runtime exit, wrap-up nudge, timeout clamp) never executed -
  confirmed by zero "Time is nearly up" occurrences and no --max-runtime in
  the invocation. Every gain above therefore comes from the bug fixes, the
  stdin guard, the batching prompt, prompt tuning, and the 16k ceiling.
  None of it carries the host-side-task.toml legality caveat. The accidental
  omission bought back the per-feature attribution E6 had given up.
- Decision: KEPT.

## E7 — Deadline feature in isolation
- Hypothesis: -UseDeadline converts the 2 remaining errored trials into
  clean graded exits by stopping before Harbor's kill.
- Change: same code, run with -UseDeadline. Single variable vs E6's run.
  (One latent-bug fix also landed first: a null finish_reason from the
  gateway now maps to stop_reason "unknown" instead of dying in pydantic
  validation. Inert on healthy turns; no trial in either run hit it.)
- Caveat to carry into any writeup: this reads the task's timeout host-side,
  which Harbor does not expose to agents by design. A number produced with
  the flag is a research number and must be labeled as such; the E6 number
  (5/10 submission-equivalent) is the one with no caveat.
- RESULT (run nano-tb21-smoke-0808-1346, 1.0x, Opus 4.8): CONFIRMED.
  - Errored trials 2 -> 0. Raw verifier 6/10 -> 7/10.
    Submission-equivalent 5/10 -> 7/10. Clean terminations 8 -> 10/10.
  - Both E6 errors converted exactly as hypothesized: caffe-cifar-10 went
    from AgentTimeoutError at 3754s to a clean end_turn PASS at 2911s
    (first full pass of that task ever); regex-log went from a
    forced-zero AgentTimeoutError (verifier would have passed) to a clean
    PASS at 770s.
  - make-doom-for-mips exercised the new exit path directly: clean
    stop_reason=max_runtime at iter 106 instead of an external kill
    (reward 0 either way, but graded, not errored).
  - Single-trial variance both directions: polyglot-rust-c 0 -> 1,
    write-compressor 1 -> 0 (max_iterations at 130). qemu-startup still 0.
  - Duplicate-call signal fired on 7/10 trials.
- Decision: KEPT as an opt-in flag. Full-89 runs intended for a
  publishable/leaderboard number stay -UseDeadline OFF (E6 config);
  deadline-on full runs are research numbers, labeled as such.

## E5 — Batching instruction (bundled into E6's measurement, not yet run)
- Hypothesis: the measured 1.01 tool calls per iteration means every round
  trip buys one shell command; instructing the model to issue multiple
  independent tool calls per turn and chain independent shell work raises
  calls/iteration and lowers wall clock enough to convert 900s-budget
  timeouts into clean terminations.
- Change: +2 lines in nano/prompts.py. Nothing else in the same experiment.
- Measure: identical smoke slice; compare calls/iteration, s/iteration,
  errored count, both scores.
- Separately queued (NOT in this experiment): duplicate-call signal (+5 lines
  in agent.py) - 10.9% of calls in the full run were exact repeats, 251
  consecutive.

## E8 — Adversarial-review fix set (bundled; no slice gate)
- Source: 5-dimension multi-agent review of the whole harness, each finding
  then put through an adversarial verifier whose default stance was "this
  claim is wrong". 16 raw findings -> 10 after dedup -> 10 survived
  refutation. Three were reproduced live against the running code.
- Landed (8 of the 10; all test-first, 108 -> 120 tests):
  - NANO_MAX_TOKENS is now forwarded into the task container. Harbor does not
    propagate host env, and the adapter forwarded only the three API vars, so
    the probe-verified 16384 ceiling set by BOTH runners had never applied to
    a single trial - every measurement to date, E6 and E7 included, actually
    ran at the 8192 default.
  - The max_tokens continuation nudge is capped at 3 consecutive cutoffs and
    resets on any productive turn. Uncapped, a gateway stuck at the output
    ceiling burned the whole task budget and died on the EXTERNAL kill
    (forced zero); a clean max_tokens exit is graded instead.
  - A turn that is empty AND flagged "length" now reaches the empty-turn
    guard. The continuation branch used to swallow it, so the dead-model
    detector never fired - the polyglot-rust-c failure mode, resurrected
    through a different stop_reason.
  - Truncation no longer blanks the freshest tool_result (the output of the
    calls the model just issued and has not been shown). Oversized tool_use
    inputs are reclaimed first; a single result larger than the whole budget
    still gets cut as a last resort.
  - `set -e` can no longer kill the shell. The brace group is now the left
    arm of an OR list, so a model that once ran `set -euo pipefail` does not
    arm every later failing command to terminate the shell before the
    sentinel - which had been surfacing as "Shell process exited
    unexpectedly" with the diagnostics discarded and cwd/env silently reset.
  - Timeout kills carry the output captured before the hang, matching the
    exit-code path. A suite that passed 40 tests then deadlocked used to come
    back with nothing at all.
  - edit_file judges uniqueness on the NORMALIZED view - the only view the
    model ever sees. A byte-exact single match no longer bypasses the
    ambiguity error when a second copy differs only in line endings.
  - Every 5xx is retryable (not a hand-listed set): the SDK maps 504 and
    Cloudflare 520-524 to one InternalServerError whose class name matches no
    substring check, so the likeliest gateway failure was classified
    non-transient and ended the trial on the first attempt. Request timeouts
    now scale with the output ceiling (a non-streaming 16k generation cannot
    fit 120s, and retrying an identical too-slow request fails every time),
    and SDK-internal retries are off so they no longer multiply with
    _call_with_retry's three attempts.
  - Found while wiring the above: cli.py builds its OWN OpenAI client on the
    gateway path - the path the benchmark actually takes - with the old fixed
    timeout and default SDK retries. Provider-side fixes alone would have
    changed nothing in a benchmark run. Both paths now share
    _request_timeout().
- NOT landed, deliberately:
  - Lone-CR files defeat multi-line edit_file (verified). Rare in benchmark
    tasks; the model escapes via sed. Low.
  - No absolute bash-timeout cap when the deadline flag is off (verified).
    Own run data argues against acting: neither E6 error was a hung command,
    because the stdin guard already removed the dominant hang class, and any
    static cap risks killing legitimate long builds on 3600s-budget tasks.
    Recorded as a known risk instead.
- NO SLICE GATE for this set, by decision. The 10-task slice is curated
  (prior failures + high-delta tasks), so chasing a higher slice score fits
  noise on the same ten tasks; single-trial flips with no code change are
  already documented in E4 and E7. The slice's job was clean-termination
  regression detection and it is at 0 errors. The next measurement is the
  full 89, whose failures are unbiased signal.
- Measure: full 89-task TB 2.1, 1.0x, no -UseDeadline, Opus 4.8. Compare
  errored-trial count and both scores against the 2.0 baseline (53/89).
- PRE-RUN FINDING (2026-09-01): the two smoke attempts on 08-26 and 08-27
  both died at iteration 1 on every task with HTTP 403 permission_denied
  from the gateway, zero tokens in or out. Not a harness defect. A real
  OpenAI key had been set in the Windows User environment (for another
  project) after E7; every runner preferred an inherited OPENAI_API_KEY
  over the ASU token, forwarded it into the container, and the ASU gateway
  rejected it. Runners now pair the ASU token with the ASU endpoint
  whenever .env carries both, overriding anything inherited, and print the
  key source at launch. E8 code was separately proven end to end with a
  live `nano run` through the real gateway path (clean end_turn, 4 iters).

## E9 — Opus 5 through the gateway (model swap, same harness)
- Run: nano-tb21-smoke-0901-1530, 1.0x, no deadline, aws/claude5_opus, E8 code,
  first run with the 16384 ceiling actually applied.
- Result: raw 7/10, errored 3, submission-equivalent 6/10 (vs 4.8 E6 same
  config: 6/10, 2, 5/10). Far fewer iterations per task (13-37 vs 43-130)
  at 2-4x the seconds per iteration.
- The three errors: caffe-cifar-10 and make-doom-for-mips were still
  iterating at the kill (capability/time, same as 4.8); qemu-startup PASSED
  the verifier but the agent ran to 900.0s and was force-zeroed - the
  deadline flag would have saved it, and it is off for submission runs.
- NEW FAILURE CLASS, not the harness: write-compressor died on "3
  consecutive empty turns" at iteration 5. Reproduced against the gateway:
  Opus 5 returns finish=stop, no content, no tool calls, 0 thinking tokens,
  in ~1.2s, once there is any tool history. Trigger is LEXICAL - a paraphrase
  of the same task answers. Sweep of all 89 task instructions with one tool
  round, three passes: Opus 5 empty on 6-8 (stable core of 6: polyglot-c-py,
  polyglot-rust-c, crack-7z-hash, distribution-search, vulnerable-secret,
  break-filter-js-from-html), Sonnet 5 empty on 6, Opus 4.8 empty on 0.
  Retry of the identical request: the core 6 stay empty 5/5; two others
  recover (cancel-async-tasks ...E., write-compressor ..EE.).
- Harness change (model-agnostic, test-first): an empty completion is
  re-asked twice at the provider before it reaches the agent's empty-turn
  guard, so stochastic blips no longer pollute history with a placeholder
  and a nudge. The persistent case still surfaces as an honest error.
  CLI stats lines now carry elapsed seconds (the qemu kill-vs-finish race
  was undiagnosable without it).
- Decision: full 89 and any leaderboard passes run on Opus 4.8. Opus 5 via
  this gateway carries a defect that force-zeros a handful of tasks no
  harness can fix; committing to it for 445 trials bakes those in.

## E10 — Smoke gate for the full 89 (4.8, E8+E9 code, no deadline)
- Run: nano-tb21-smoke-0906-1153, 1.0x, aws/claude4_8_opus, commit 5a08df7.
  Same config the 445 leaderboard trials will use.
- Result: raw 8/10, errored 2, submission-equivalent 7/10. Best no-deadline
  numbers to date (E6 same config: 6/10, 2, 5/10).
- caffe-cifar-10 PASSED with a clean end_turn at 2771s / 42 iterations -
  first pass of that task ever without the deadline flag.
- The two errors: make-doom-for-mips still iterating at the kill (same as
  every prior run); write-compressor PASSED the verifier and reached
  end_turn at iteration 100, elapsed 910.4s on a 900s budget - force-zeroed
  by ten seconds. The new elapsed field made that diagnosis a one-line grep.
  With -UseDeadline it exits at 840s and counts; off for submission runs by
  decision, so this is the price of legality, recorded as such.
- Gate (0-2 errored = GO): GO for the full 89.

## E11 — Smoke on the token-telemetry tree (4.8, no deadline)
- Run: nano-tb21-smoke-0923-1735, aws/claude4_8_opus, working tree over
  5a08df7 (adapter now reports tokens from the last stats line; JSON-args
  error handling in tools). New ASU token, verified live before launch.
- Result: raw 6/10, errored 3, submission-equivalent 6/10. Gate says
  "3 = inspect". Inspected:
  - qemu-startup: NonZeroAgentExitCode at second 18, BEFORE nano ran. A
    Debian security mirror returned Err: on one package during the adapter's
    `apt-get install curl`. Same task ran 30 iterations fine on 09-06.
    Infra, not harness. FIXED: apt branch now makes three whole attempts
    with per-fetch retries and no longer gates install on `update`
    (eval/tb_agent.py _APT_CURL, test-first, 127 tests).
  - caffe-cifar-10: the model issued a 1000s polling bash call at t=2973s of
    a 3600s budget. Known risk #10 (no absolute bash-timeout cap without
    the deadline flag) costing a task for the second time. A 600s cap would
    NOT have saved this one (3573s + verify), so still not landed.
  - make-doom-for-mips: still iterating at the kill, as in every run.
  - mteb-retrieve: confident wrong answer at iteration 8 / 79s (passed on
    09-06 at iteration 20). Variance, not harness.
- Token telemetry WORKS: agent_result.n_input_tokens / n_output_tokens now
  populated on every trial (cost stays None; the gateway reports none).
  Prerequisite for any Hub upload to show usage.
- Verdict: harness-attributable errors = 2 (same two as always). GO.

## E12 — Opus 5.5 smoke + the qemu install root cause
- Run: nano-tb21-smoke-0928-1942, aws/claude5_5_opus (appeared on the
  gateway 2026-09-25..28), no deadline. Pre-run probe: Opus 5.5 returns
  the same gateway blank completions as Opus 5 on the same 6 tasks (18/21
  synthetic tries), yet live it PASSED both polyglots in the slice - the
  synthetic probe is a worst case.
- Result: raw 6/10, errored 3, submission-equivalent 6/10 (identical to
  4.8's 0923 run). Much faster: 6-15 iterations and 67-180s on the solved
  tasks vs 12-41 iterations and 76-432s for 4.8.
- Errors: caffe-cifar-10 and make-doom-for-mips timed out (as on every
  model); qemu-startup died at install AGAIN.
- qemu ROOT CAUSE (the E11 apt retry was the wrong medicine): the image is
  Debian bullseye, and bullseye-security now returns 404 for
  libnghttp2-14 1.43.0-1+deb11u3, a curl dependency. Retrying a 404 never
  helps. But the image already ships wget, and the uv installer accepts
  wget. FIX: the adapter accepts curl OR wget and only touches a package
  manager when neither exists; the uv download falls back to wget.
  Covers 8 of 89 images (wget, no curl). Verified inside BOTH real cached
  task images (qemu-startup, qemu-alpine-ssh): no apt, uv installs, exit 0.
  Test-first; the apt retry stays for transient blips.
- mteb-retrieve: 4.8 (0923) and 5.5 both answered "HumanEval: ..." where
  the verifier expects "MTEB: Massive Text Embedding Benchmark". Model
  behavior, not harness.
- Decision: headline full 89 stays on 4.8 (comparable to the published
  59.6%, zero blank-completion risk). Opus 5.5 is the natural follow-up
  full run: same harness, newer model, same slice score, far faster.

## E13 — Elapsed stamp; blank-recovery probe (2026-10-20)
- Landscape check (web): Terminal-Bench moved to 4.0 (66 tasks, flat 8h
  agent timeout); community submissions closed for 2.1 and 4.0; Harbor at
  v0.24 (local venv still 0.18, kept for comparability with 0928). On 4.0
  Opus 5.5 scores ~65% with both Claude Code and mini-SWE-agent; Opus 4.8
  ~23%. Anthropic's Opus 5.5 guide recommends appending elapsed time to
  messages.
- Blank-recovery probe (scratchpad blank_probe.py, aws/claude5_5_opus, the
  six E9 core tasks, one synthetic tool round, 3 tries each): baseline,
  the current empty-turn nudge as a new user turn, the nudge inside the
  tool result, a restated task, and an [elapsed 12s] stamp on the tool
  result. Result: 0/18 for EVERY strategy, 0/90 total. The trigger lives in
  the instruction text itself (E9: only a paraphrase answers), so no
  in-loop recovery exists short of rewriting the user's task. Decision: the
  blank-reply code is unchanged; the provider re-ask stays for the
  transient class E9 did measure.
- Probe round 2 (blank_probe2.py, same six tasks, 3 tries each), testing
  an outside hypothesis that the blanks are a refusal classifier coerced to
  finish_reason=stop by the gateway:
  - Raw dump of one blank response: HTTP 200, finish_reason=stop,
    refusal=null, content "", completion_tokens=400 (the whole ceiling)
    yet the gateway's own output_token_details report output_response=0
    and thinking=0, 5.8s. The model generates; the gateway surfaces none
    of it. Not a 1s refusal. No refusal field anywhere in the payload.
  - A generic "isolated sandbox" line in the system prompt: 0/18. First
    tool result replaced by a bland summary: 0/18. No tool round at all
    (assistant text, user "go ahead"): 0/18. So it is not the tool round;
    any second turn after these instructions is blank.
  - aws/claude4_8_opus from the identical blank history: 18/18.
  - Probe 3, same blank history, the Fable ids on the gateway:
    aws/claude5_1_fable 0/18 (3-10s per blank), aws/claude5_fable 2/18.
    Every Claude 5-generation model on this gateway shares the defect;
    4.8 is the fallback because it is the only one that answers, not by
    preference.
- Harness change (test-first): OpenAIProvider takes a fallback model
  (NANO_FALLBACK_MODEL, forwarded by the adapter, -FallbackModel on the
  smoke runner). After the two identical re-asks still come back empty, one
  step goes to the fallback and the primary resumes next turn. StepResult
  carries the model that answered; the transcript records it per turn and
  the stats line counts fallback steps (fb=N) so any two-model run is
  disclosed per task. +21 core lines.
- Harness change (test-first): the last tool result of each turn ends with
  "[elapsed Ns]" and the prompt says the budget is finite and unstated.
  Motivation: E10 write-compressor reached end_turn at 910s on a 900s
  budget. Legal substitute for the deadline flag (no task metadata read).
  +5 core lines (1,288), prompt 767 tokens, 131 tests pass.
- Burn test: nano-tb21-smoke-1021-1056, aws/claude5_5_opus, fallback
  aws/claude4_8_opus, no deadline, mult 1.0, -n 2, same slice and model as
  0928 (6/10, errored 3, sub-eq 6/10). Host had 19 GB free at launch.
- Result: raw 8/10, errored 1, submission-equivalent 8/10. Best smoke on
  the no-deadline config to date (E10 on 4.8: 8/10, 2, 7/10). Fallback
  steps: 0 on every task. Live history does not trigger the gateway blank
  the way the synthetic probe does (same as the 0928 polyglots); the
  fallback is insurance that cost nothing here.
  - caffe-cifar-10 PASSED at 2182s / 32 iterations (0928: killed at 3258s
    after 12 iterations). mteb-retrieve PASSED in 5 iterations (0923 and
    0928: wrong answer). Both polyglots, overfull-hbox, torch, regex-log,
    write-compressor passed as before.
  - make-doom-for-mips: AgentTimeoutError at 905s / 21 iterations, as in
    every run. The model saw [elapsed 46s .. 834s] and kept working: with
    no budget prior the stamp alone does not produce a wrap-up on a 900s
    task. (nano.txt truncates tool output at 2000 chars, so some stamps
    the model received do not appear in the log.)
  - qemu-startup: E12 worked (nano ran; no NonZeroAgentExitCode), the
    agent brought the VM up, logged in over telnet itself, exited cleanly
    at 159s, and the verifier found no server ("spawn id exp4 not open").
    ROOT CAUSE, harness: BashTool's teardown SIGKILLed the shell's whole
    process group on a CLEAN exit; `nohup` ignores SIGHUP but stays in the
    group, so the VM died with the shell. E9 passed this task only because
    Harbor's kill pre-empted the teardown. Any "leave it running" task
    fails the same way.
- Harness change (test-first, verified in a python:3.12-slim container):
  a clean close now closes the shell's stdin and waits; it never touches
  the process group. The tree kill is reserved for the timeout path. The
  prompt tells the model to detach servers with `setsid nohup ... &` so a
  later hung command's group kill cannot take them either. +20 core lines
  (1,329 total), prompt 785 tokens, 138 tests + 2 platform skips.
- Re-run with the fix (nano-tb21-qemu-1021-1144): meant to be qemu-startup
  alone, but the runner's new -Tasks parameter collided with the script's
  $tasks list (PowerShell variable names are case-insensitive; the list
  overwrote the parameter, fixed: the list is now $slice), so it replayed
  the whole slice. An unplanned second replicate, same config.
  - qemu-startup PASSED (1.0, 92s, 9 iterations). Teardown fix confirmed
    live.
  - raw 8/10, errored 2, submission-equivalent 8/10. caffe-cifar-10 hit
    AgentTimeoutError this time (15 iterations, last stats line at 2263s,
    then a training command ran into the kill); doom timed out as always.
  - Two replicates on the burn config: 8/10 and 8/10. Per task over both:
    doom 0/2, caffe 1/2, qemu 1/2 (the miss was the harness bug), the
    other seven 2/2. Fallback steps 0/0.
- Decision: the 16h full 89 on 2.1 stays on hold. TB 2.1 is superseded
  and its board sits at 84-87% for Opus 5-class models, so a ~60% 4.8
  number reads as dated. The comparison that carries the thesis is nano
  vs mini-SWE-agent on the same model on TB 4.0.
