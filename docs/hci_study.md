# Streaming ECG/HCI Demo and User Study Protocol

**Study status: NOT CONDUCTED.** No participants, human workload measurements,
benefit estimates, or clinical evidence are reported here. Engineering tests and
synthetic load tests are not human-subject results. A bundle marked `synthetic`
is software-test-only, even if its calibration object is marked fitted.

## Demo Contract

- `StreamingEngine(predictor, db_path=..., policy=PolicyConfig(...))` accepts an
  injectable `predict_window(raw_window, fs)` model with `fs` and `window_config`.
  Defaults are raw 700 Hz ECG, 30 seconds, 50% overlap, subject to the bundle
  manifest. No protocol labels or sample annotations are accepted by inference.
- A session starts at offset zero. Every chunk must start at `next_offset`.
  Duplicate, overlapping, missing, nonfinite, nonnumeric, oversized, or
  wrong-frequency chunks are rejected before state mutation. Never fill a gap,
  pad a partial window, or resample a wrong-rate stream implicitly.
- Endpoints are exclusive sample offsets: the first default window is
  `[0, 21000)`, available after sample 20999 arrives, at signal time 30 seconds.
  The next is `[10500, 31500)`, available at 45 seconds. Even a large chunk is
  processed in chronological order at those boundaries. Filtering/scaling is
  delegated to the bundle on each completed window, not the entire recording.
- Per-session smoothing is `s_t = alpha*p_t + (1-alpha)*s_(t-1)`, with the first
  accepted probability initializing the smoother. Defaults: alpha 0.35,
  stress-on >= 0.65, stress-off <= 0.40, two consecutive qualifying windows
  for either transition. Intermediate evidence resets the consecutive counter.
  The earliest default stress transition is therefore 45 seconds, not 30.
- `uncertain`, `poor_signal`, explicit failed quality, invalid predictor output,
  uncalibrated output, or a predictor exception immediately produces
  `unavailable`: ordinary interface, normal secondary notifications, no carried
  stress decision, smoother cleared, evidence cleared. Fresh accepted evidence
  is necessary to re-enable adaptation. Probability and model confidence are
  not medical confidence or proof of a user's psychological state.
- The Streamlit demo really hides secondary filters/help cards in reduced mode
  and queues ordinary secondary notifications for at most 15 **signal** seconds.
  On unavailable/neutral, the queue is released. Pausing replay also pauses its
  signal clock. Primary controls and important messages remain available;
  no critical or clinical action is automated. The interface is not a sensor.

## Running Locally

Install the repository dependencies, including FastAPI, uvicorn, Streamlit,
pytest and httpx. From the repository root:

```powershell
streamlit run ecg_hci/live_app.py -- --bundle-dir artifacts/bundle --dataset-dir WESAD
```

Choose a trusted bundle and either an existing local WESAD subject or an NPZ
containing exactly numeric `ecg` and integer scalar `fs`. No labels are read into
the engine. WESAD pickle and baseline bundle pickle can execute code: use only
trusted local files, not uploads from strangers. WESAD is not downloaded or
silently replaced by synthetic recordings. NPZ origin cannot be verified from
its waveform; the UI explicitly says so. File, decompressed archive, plot and
event-table sizes are capped. The plot shows only the already submitted prefix.
Use one-step playback or auto playback (one chunk per second), then export the
retained journal as CSV. A new browser session has independent policy state.

Construct the API explicitly so no model is loaded on module import:

```python
import uvicorn
from ecg_hci.service import create_app

app = create_app(bundle_dir="artifacts/bundle", db_path="artifacts/hci_events.sqlite3",
                 max_sessions=64, ttl_seconds=1800, max_chunk_samples=21000,
                 max_body_bytes=1048576, max_inflight_requests=16)
uvicorn.run(app, host="127.0.0.1", port=8000)
```

`uvicorn ecg_hci.service:create_app --factory` starts an unloaded health endpoint;
model-dependent requests return clear `409 model_unavailable` until configured.
The API is a local research service, not authenticated multi-tenant hosting.
Opaque session IDs are bearer capabilities, not user authentication. Do not
include real names/PHI in user pseudonyms or expose this service publicly.
Network deployment needs authentication/authorization, TLS, external request
timeouts/rate limits, secrets management and a separate privacy review.

| Route | Contract |
| --- | --- |
| `GET /health` | Model readiness, source, calibration; readiness is not validation. |
| `POST /sessions` | `{"user_id":"pseudonym","fs":700}`; optional manifest-matching `window_seconds`, `overlap`; returns session ID and `next_offset`. |
| `POST /sessions/{id}/samples` | `{"fs":700,"offset":0,"samples":[0.1,0.2]}`; raw ECG only, extra fields forbidden. Returns events, current policy and chunk latency. |
| `GET /sessions/{id}/events?after_id=0&limit=100` | Increasing event-ID cursor; limit 1..1000; `next_after_id` for the next page. |
| `DELETE /sessions/{id}` | Deletes buffer and session-associated SQLite summaries; returns 204. |

Frequency/window mismatches and chronological conflicts are 409; invalid input
is 422; oversized bodies are 413 before JSON parsing; compressed bodies are
415; missing/expired sessions are 404; session/admission capacity is 429.
Retry a rejected chunk only with the unchanged expected offset. After a lost
successful response, a duplicate offset is rejected, not re-applied. Recover
using the returned expected offset and journal or create a fresh session.
The factory accepts injected predictors and custom storage paths, including
`:memory:` for tests. Body limits apply to actual received bytes, not merely
the declared Content-Length. Application limits do not replace proxy/socket
timeouts against slow clients.

## Storage and Resource Bounds

SQLite stores session pseudonym, timestamps, fs, window boundaries, status,
probability, confidence, quality **scalar** summaries, calibration/source,
policy/adaptation and model latency. No raw ECG, window vectors, protocol labels
or uploaded archives are written to the database. All user/session values are
SQL parameters. Files containing source ECG remain the operator's responsibility.
Deleting rows is logical deletion, not secure erasure of old SQLite pages,
filesystem backups or exported CSV; apply a retention policy to those separately.

Each active session owns one float32 window buffer. At default settings the
64 persistent buffers occupy 5,376,000 bytes; inference, rollback snapshots,
model intermediates, request objects, and source arrays require additional RAM.
Chunk length, events produced per chunk, simultaneous admitted requests/chunks,
session count and retained events are bounded independently. The default journal
keeps the newest 10,000 events per session. Cursor gaps can reflect retention
or deleted sessions and are not missing inferred windows.

TTL is idle time since creation or successful chunk ingestion, not since a
journal read or rejected request. Expiration is purged lazily on engine
operations, health-independent; there is no background cleanup daemon. Expired
sessions cannot be resumed. After process restart, unexpired persisted journals
can be read/deleted, but raw buffers are intentionally not recovered and sample
submission returns `409 session_not_resumable`. Create a new session. Persisted
unexpired sessions count toward the capacity until deleted or TTL cleanup.
Run a single engine owner per database; cross-process/session replication is
not implemented or claimed. Streamlit browser abandonment is cleaned on the
next operation/TTL, while the explicit delete button cleans immediately.

Window `inference_latency_ms` measures synchronous model call, output validation
and fail-closed handling. `chunk_latency_ms` includes engine queue wait,
window processing, policy and SQLite commit, but excludes HTTP parsing,
network transit and Streamlit rendering. These are wall-compute latencies, not
signal acquisition duration or evidence that a 30-second decision is immediate.
SQLite failure rolls back the chunk's buffer, offsets and policy; no raw data
is committed. Predictor calls must be stateless with respect to window inputs;
an arbitrary stateful injected predictor cannot itself be rolled back.

## Local Scale Benchmark

Use the actual engine and supplied model, not an arithmetic throughput estimate:

```python
from ecg_hci.bundle import ModelBundle
from ecg_hci.streaming import benchmark_streaming

model = ModelBundle.load("artifacts/bundle")
report = benchmark_streaming(model, users=8, chunks_per_user=90, chunk_samples=700)
print(report)
# With a real chronological array of sufficient length:
# benchmark_streaming(model, users=8, chunks_per_user=90, real_ecg=ecg)
```

Without `real_ecg`, the report is explicitly **synthetic ECG-like test chunks**,
not a real-ECG validation. These test waveforms may abstain or fail quality; do
not treat their timings as accepted-inference timings. The model may also be
synthetically trained; inspect its manifest independently of chunk provenance.
The helper uses bounded local threads, no unbounded producer backlog, one real
SQLite store, per-user chronological offsets, and serialized predictor calls.
It reports observed throughput, chunk and model latency p50/p95, window-buffer
bytes, numeric payload bound, admission high-water mark and actual SQLite row
counts. It does not measure distributed scale, network latency, whole-process
RSS, JSON object memory or OS scheduling guarantees. A supplied database must be
empty. Benchmark temporary storage is removed after measurements. No benchmark
numbers or human benefits are asserted in this protocol.

## Proposed Counterbalanced Study

### Question and Scope

Does a non-critical reduced-complexity/notification-delay interface change task
workload, completion time or errors compared with a fixed interface? This first
study uses **prerecorded WESAD replay**, not the participant's own ECG. It can
test the UX of replay-triggered adaptation, not whether the model recognizes
that participant's stress or whether physiological personalization helps.
A future live-sensor study requires a separate protocol and approval.

### Prerequisites and Consent

Before recruitment: obtain the institution's applicable ethics determination;
freeze a non-synthetic WESAD bundle, manifest checksum, acceptance policy and
replay excerpt; preregister hypotheses/analysis; implement and verify the fixed
comparison condition and a task recorder. A pilot recorder is now available in
`ecg_hci/study.py` and the live app's A/B mode. It assigns counterbalanced
sequences, freezes model/source/policy, records consent acknowledgment, arithmetic
card answers against a fixed key, elapsed time and six workload ratings. It is
not a conducted or validated study. Institutional consent documents, practice,
warm-up, the fixed notification schedule and the full procedure below remain
the operator's responsibility. The short arithmetic tasks require pilot matching
before replacing the proposed administrative task sets.
If WESAD or the comparison/logger is unavailable, do not substitute synthetic
data or claim a study has begun.

Recruit a planned 24 adult volunteers, six per sequence below. This is a
feasibility target, not a power calculation or a validated efficacy sample.
Record recruitment, eligibility, exclusions and withdrawals prospectively.
Exclude people unable to provide informed consent; offer accessibility
adjustments and breaks. There is no diagnostic screening or induced clinical
stress, and no treatment decision. Avoid coercive recruitment of dependent
students/employees. Explain replay provenance and that no individual mental
state is being diagnosed. Obtain explicit consent for task/interaction logs,
explain privacy/storage and withdrawal procedures, allow stopping without
penalty, and provide study contact details. No human responses are generated
by software. Record consent separately from deidentified analysis IDs.

### Conditions, Sequences and Tasks

Condition A is a fixed ordinary interface. Condition B applies the frozen
engine policy: hide optional secondary filters/cards and delay only secondary
notifications. Critical and primary controls are identical in both conditions.
Compute and log the same model outputs in both; log applied UI condition
separately from the engine's suggested adaptation. No online learning or
threshold adjustment during data collection.

Prepare two pilot-matched task sets X/Y, each with 12 synthetic administrative
card tasks: locate a specified card, read two values, choose the matching
category, and confirm completion. Use nonmedical, fictitious content, distinct
but equally sized tables, and a frozen answer key. Give four identical
low-priority notifications at predefined signal times (90, 180, 270, 360 s).
Include one important-message availability check at 240 s, never delayed.
No real accounts, payment, deletion or medical decisions are involved.

| Sequence | First Block | Second Block | Planned n |
| --- | --- | --- | --- |
| 1 | A + X | B + Y | 6 |
| 2 | B + X | A + Y | 6 |
| 3 | A + Y | B + X | 6 |
| 4 | B + Y | A + X | 6 |

Allocate in balanced randomized batches of four using a saved random seed.
Record assignment before observing outcomes. Use the same frozen replay
excerpt and timing schedule in both blocks, resetting the engine/session each
time. This controls signal-driven timing, although repetition/order effects
remain possible and must be analyzed. Never select an excerpt post hoc for
an apparent benefit. Pre-check it yields accepted and abstained periods;
report their actual coverage rather than fabricate stress labels.

### Procedure and Measures

1. Consent and pseudonymous ID, device/accessibility check, neutral explanation
   and practice with a separate four-task set. Do not show diagnostic claims.
2. Start a new session; run a 60-second no-task warm-up at real-time playback
   so both conditions have equal evidence availability. Verify no hidden
   precomputed/future windows are injected. Freeze one second of ECG per second.
3. Run the assigned first block for eight minutes or until the 12 tasks are
   completed. Continue the predefined notification schedule only while the
   block runs. Log early completion, timeout, interrupted or skipped tasks.
4. Immediately collect the six raw NASA-TLX dimension ratings (0..100) and
   prespecified unweighted mean, plus perceived predictability (1..7),
   interruption burden (1..7) and free-text comments. These are participant
   responses, not inferred probabilities. Ask whether important controls
   were accessible. Document the exact questionnaire wording before launch.
5. Offer a three-minute rest; start a fresh session and repeat with the
   counterbalanced second block. Collect the same measures and preference,
   then debrief, explain replay limits and provide withdrawal instructions.

Primary proposed outcome: within-participant difference in unweighted TLX.
Secondary outcomes: elapsed task time (monotonic start-to-submit, including
timeouts separately), incorrect selections against the frozen answer key,
omissions, completed tasks, important-message response time, ordinary
notification delay, UI switch count, abstention coverage and subjective burden.
No ECG class label is derived from task errors or self-report. Workload and
model stress probability are different constructs.

Required task-recorder fields: pseudonym, randomized sequence, condition,
task-set/version, task ID, event type (start/answer/submit/skip/notification/
mode change), monotonic and wall timestamps, submitted option, correctness,
timeout/interruption and applied interface mode. Link to model session/event
IDs and exact sample offsets, inference/chunk latency, source/calibration,
status, smoothed probability and suggested adaptation from SQLite. Do not log
raw ECG, personal text, screen recordings or names by default. Log missing
records and clock alignment explicitly. Consent and questionnaires are kept
separately with access controls; propose deletion of identifiable linkage after
30 days and deidentified logs after 12 months, subject to approved policy.

### Analysis and Reporting

Preregister paired differences and confidence intervals for the primary
outcome, a participant-level paired test with assumptions checked, and secondary
descriptive comparisons. Include order/task-set effects in a prespecified
mixed-effects sensitivity analysis if sample size/data permit. Report all
timeouts/withdrawals, missingness and protocol deviations; never silently drop
bad-quality blocks or impute successful tasks. Treat secondary hypothesis
tests as exploratory unless multiplicity handling is preregistered.

Report recruitment/flow, actual condition exposure and mode changes,
abstention/quality coverage, task time/error distributions, questionnaire
responses, latency and uncertainty. Do not call a non-significant result
equivalence, or a replay UX difference evidence of physiological stress
recognition, clinical validity, general deployment readiness or improved health.
Until real participants and approved analysis exist, the results section remains
**NOT CONDUCTED**.
