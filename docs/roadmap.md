# Roadmap

Phases are built in order. Each one ends with working, tested code and an entry in
[`ENGINEERING_LOG.md`](../ENGINEERING_LOG.md). A phase is not "done" because code
exists — it is done when it has been executed and its output verified.

| Phase | Scope | Status |
|---|---|---|
| **0** | Repo, architecture, CLAUDE.md, README, dependency strategy | **Complete** |
| **1** | Hardware / driver / CUDA / framework detection | **Complete** — GPU-present path validated on an NVIDIA L4 (2026-09-20), NVML checked field by field against `nvidia-smi` |
| **2** | Benchmark core: timing engine, warmup, measurement loop, statistics, result schema | **Complete** (validated against a simulated backend; no real runtime yet) |
| **3** | PyTorch backend: model load, CUDA inference, result persistence | **Complete** — CPU and CUDA paths both executed on real hardware; CUDA-event timing validated on an L4 |
| **4** | ONNX Runtime backend: CUDA EP, explicit provider recording | **Complete** — export reproducible; CPU EP and CUDA EP both executed and verified against PyTorch on real hardware |
| **5A** | First NVIDIA hardware validation (NVML, CUDA events, correctness, ORT CUDA EP, telemetry, controlled benchmark) | **Complete** — NVIDIA L4, 2026-09-20; evidence in `results/published/2026-09-20-phase5a-l4/` |
| **5B** | Controlled PyTorch vs ONNX Runtime rerun under unified inputs | **Complete** — NVIDIA L4, 2026-09-20; evidence in `results/published/2026-09-20-phase5b-l4-controlled-inputs/` |
| **6** | TensorRT backend: ONNX→engine build, serialization, inference | **Complete** — NVIDIA L4, 2026-09-22, TensorRT 11.3.0.99: correctness gate passed (6E), controlled benchmark at batch 1 and 8 (6G); evidence in `results/published/2026-09-22-phase6g-l4-tensorrt/` |
| 7 | Experiment runner: YAML configs, batch/precision matrices; in-process GPU telemetry sampling during a run (utilisation, VRAM, power, temperature) | Planned |
| 8 | Comparison engine: baselines, speedups, derived metrics | Planned |
| 9 | Dashboard: experiment browser, filtering, graphs | Planned |
| 10 | LLM benchmarking: TensorRT-LLM, TTFT, tokens/sec, inter-token latency | Planned |
| 11 | Reports: HTML, Markdown, JSON, CSV export | Planned |
| 12 | Polish: CI, examples, reproducibility guide, analysis notebooks | Planned |

## Immediate next steps

1. **Three-backend analysis.** Report PyTorch, ONNX Runtime and TensorRT side by side
   at batch 1 and 8 from the stored Phase 5B and 6G samples (p50/p90/p95/p99, mean,
   stddev, throughput, spread, warmup sufficiency, telemetry), on the host-clock basis
   all three share. Name every difference in conditions — TensorRT's single opt-batch-8
   engine, different sessions, and unequal clocks under the 72 W cap — and do not
   declare a winner.
2. **Close the Phase 6 gaps** listed in `docs/limitations.md` §2: no record of which
   TensorRT shared objects were loaded, no `CUDA_VISIBLE_DEVICES=""` run for TensorRT,
   no on-GPU input-identity check for TensorRT, and no engine-rebuild reproducibility
   test.
3. **Phase 7 — experiment runner.** Matrices over batch, precision and repeats from one
   YAML file, with in-process telemetry.

**On phase numbering.** TensorRT is **Phase 6**: that is what the commit messages, the
plan (`docs/plans/phase-6-tensorrt.md`), the planned evidence directory name and the
`p6-` experiment names in `analysis/gpu_validation/configs/` already say. In-process
telemetry sampling, which this table previously listed as Phase 6, moves into the
Phase 7 row rather than renumbering Phases 7–12 — those numbers are referenced from
ADRs and earlier plans, which are historical records and are not rewritten.

## Deliberately deferred

Not to be started until the measurement core is trustworthy: Triton Inference
Server, multi-GPU, distributed and concurrent-request benchmarking, serving
benchmarks, cost efficiency, Jetson/edge, Nsight integration, a public result
database or leaderboard, and the "Optimization Advisor".

A recommendation engine built on measurements nobody trusts is worse than no
recommendation engine.
