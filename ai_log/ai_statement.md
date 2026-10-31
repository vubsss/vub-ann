median of three repetitions; tuning choices are frozen before held-out evaluation.Why multiple points appear for one index: the points use different search settings (efSearch or nprobe),

across the tested build configurations. A fixed built index can therefore produce several recall–QPS points. More

search effort generally increases recall and lowers QPS. Each family’s plotted Pareto curve retains measured points

for which no other measured configuration is both at least as accurate and faster. Final search timings use the

median of three repetitions; tuning choices are frozen before held-out evaluation.

# AI use statement

AI tools were used to plan the assignment, implement Tickets 01 through 08,
and draft report prose. The prompts and responses are recorded in
`ai_log/conversation_2026-10-16.md`, `ai_log/conversation_2026-10-17.md`,
`ai_log/conversation_2026-10-20.md`, and
`ai_log/conversation_2026-10-21.md`, and
`ai_log/conversation_2026-10-22.md`.

## Source-file classification (current workspace)

| File                                                                        | Classification | Notes                                                                                                             |
| --------------------------------------------------------------------------- | -------------- | ----------------------------------------------------------------------------------------------------------------- |
| `PLAN.md`                                                                 | AI-generated   | Created from the assignment PDF and user instructions; review before using.                                       |
| `tickets/01-setup-and-data.md` through `tickets/10-submission-audit.md` | AI-generated   | Planning tickets created from the assignment PDF and user instructions.                                           |
| `ai_log/conversation_2026-10-16.md`                                       | AI-generated   | Transcript assembled by the AI assistant.                                                                         |
| `ai_log/ai_statement.md`                                                  | AI-generated   | This statement was drafted by the AI assistant.                                                                   |
| `.gitignore`                                                              | AI-generated   | Keeps downloaded datasets out of the project repository.                                                          |
| `.gitattributes`                                                          | AI-generated   | Treats generated PDF artifacts as binary in Git.                                                                  |
| `code/.gitignore`                                                         | AI-generated   | Keeps data, environments, caches, and indexes out of tracked code.                                                |
| `code/README.md`                                                          | AI-generated   | Setup, dataset, and split instructions for Ticket 01.                                                             |
| `code/requirements.txt`                                                   | AI-generated   | Pinned direct dependencies, including ReportLab for Ticket 08.                                                    |
| `code/annbench/__init__.py`                                               | AI-generated   | Package declaration.                                                                                              |
| `code/annbench/data.py`                                                   | AI-generated   | Dataset loading and validation.                                                                                   |
| `code/annbench/benchmarks/__init__.py`                                    | AI-generated   | Placeholder package declaration.                                                                                  |
| `code/annbench/experiments/__init__.py`                                   | AI-generated   | Placeholder package declaration.                                                                                  |
| `code/annbench/plotting/__init__.py`                                      | AI-generated   | Placeholder package declaration.                                                                                  |
| `code/scripts/smoke_data.py`                                              | AI-generated   | Dataset and machine smoke command.                                                                                |
| `code/tests/test_data.py`                                                 | AI-generated   | Loader checks.                                                                                                    |
| `code/annbench/benchmarks/exact.py`                                       | AI-generated   | Exact reference, tie-aware recall, and timing code for Ticket 02.                                                 |
| `code/scripts/run_exact_baseline.py`                                      | AI-generated   | Reproducible exact-baseline command and CSV recording.                                                            |
| `code/tests/test_exact.py`                                                | AI-generated   | Recall and distance tests.                                                                                        |
| `code/annbench/benchmarks/runner.py`                                      | AI-generated   | Configurable ANN index construction and measurement for Ticket 03.                                                |
| `code/scripts/run_benchmark.py`                                           | AI-generated   | Tuning and frozen held-out benchmark command.                                                                     |
| `code/configs/quick_hnsw_sift.json`                                       | AI-generated   | Small reproducible example setting.                                                                               |
| `code/tests/test_runner.py`                                               | AI-generated   | Runner, split, CSV, and selection checks.                                                                         |
| `code/annbench/benchmarks/sweeps.py`                                      | AI-generated   | Tuning grid expansion and setting selection for Ticket 04.                                                        |
| `code/scripts/run_sweeps.py`                                              | AI-generated   | Tuning-only build/search sweeps and frozen selections.                                                            |
| `code/configs/quick_sweep.json`                                           | AI-generated   | Two-dataset quick sweep grid.                                                                                     |
| `code/tests/test_sweeps.py`                                               | AI-generated   | Grid, selection, and index reuse checks.                                                                          |
| `REPORT_DRAFT.md`                                                         | AI-generated   | Report prose and table drafted from measured results.                                                             |
| `results/results.csv`                                                     | AI-generated   | Generated by baseline, tuning, held-out, and synthetic scripts from local measurements; values were not invented. |
| `results/benchmark_smoke.csv`                                             | AI-generated   | Generated by the quick ANN runner from local measurements; values were not invented.                              |
| `results/quick_hnsw_sift_selection.json`                                  | AI-generated   | Frozen setting from the smoke tuning run.                                                                         |
| `results/sweeps_quick.csv`                                                | AI-generated   | Measured quick tuning sweeps; one row per timing repetition.                                                      |
| `results/sweep_summary_quick.json`                                        | AI-generated   | Threshold status derived from quick tuning rows.                                                                  |
| `results/selections/*.json`                                               | AI-generated   | Frozen settings selected only from quick or full tuning rows.                                                     |
| `ai_log/conversation_2026-10-17.md`                                       | AI-generated   | Ticket 03 interaction log.                                                                                        |
| `code/annbench/benchmarks/index_cache.py`                                 | AI-generated   | Temporary full-size index cache with source and version checks for Ticket 05.                                     |
| `code/configs/full_sweep.json`                                            | AI-generated   | Two-dataset full-size tuning grid for Ticket 05.                                                                  |
| `code/scripts/run_main_final.py`                                          | AI-generated   | Held-out measurement using frozen tuning selections.                                                              |
| `code/scripts/analyze_main.py`                                            | AI-generated   | Plots, tables, and analysis derived from run-level CSV data.                                                      |
| `results/sweep_summary_full.json`                                         | AI-generated   | Threshold status derived from full-size tuning rows.                                                              |
| `results/main_analysis.md`                                                | AI-generated   | Main-results summary generated from measured held-out rows.                                                       |
| `results/main_qps_thresholds.csv`                                         | AI-generated   | Threshold table generated from frozen selections and held-out rows.                                               |
| `results/main_build_memory.csv`                                           | AI-generated   | Build time and index size table generated from held-out rows.                                                     |
| `results/main_plot_points.csv`                                            | AI-generated   | Run IDs and settings behind each plotted point.                                                                   |
| `results/figures/*`                                                       | AI-generated   | Recall–QPS plots generated from held-out rows.                                                                   |
| `ai_log/conversation_2026-10-20.md`                                       | AI-generated   | Ticket 05 interaction log, including the interrupted run and resumption.                                          |
| `code/hypothesis.md`                                                      | AI-generated   | Part 3 and Part 4 predictions each committed before their result generation.                                      |
| `code/scripts/run_query_difficulty.py`                                    | AI-generated   | Per-bin held-out GloVe recall analysis using frozen index settings.                                               |
| `code/tests/test_query_difficulty.py`                                     | AI-generated   | Equal-count and deterministic-tie bin tests.                                                                      |
| `results/query_difficulty.csv`                                            | AI-generated   | Per-bin measured recall, counts, score ranges, settings, and run IDs.                                             |
| `results/query_difficulty_analysis.md`                                    | AI-generated   | Part 3 results and hypothesis assessment.                                                                         |
| `results/figures/glove_query_difficulty.*`                                | AI-generated   | Part 3 recall-by-bin figure from measured results.                                                                |
| `ai_log/conversation_2026-10-21.md`                                       | AI-generated   | Ticket 06 and 07 interaction log.                                                                                 |
| `code/annbench/experiments/cluster_imbalance.py`                          | AI-generated   | Seeded synthetic clusters with fixed shared geometry.                                                             |
| `code/scripts/run_cluster_imbalance.py`                                   | AI-generated   | Part 4 exact reference, HNSW/IVF-Flat measurements, and run-level CSV rows.                                       |
| `code/scripts/analyze_cluster_imbalance.py`                               | AI-generated   | Part 4 summary, main figure, and concise analysis.                                                                |
| `code/tests/test_cluster_imbalance.py`                                    | AI-generated   | Generator seed, invariants, and control checks.                                                                   |
| `results/cluster_imbalance_summary.csv`                                   | AI-generated   | Derived Part 4 setting table with run IDs and hashes.                                                             |
| `results/cluster_imbalance_analysis.md`                                   | AI-generated   | Part 4 mechanism, hypothesis outcome, and limitations.                                                            |
| `results/figures/cluster_imbalance.*`                                     | AI-generated   | Part 4 recall and QPS figure generated from measured rows.                                                        |
| `code/scripts/build_report.py`                                            | AI-generated   | Audits result provenance and generates the five-page PDF report.                                                  |
| `report.pdf`                                                              | AI-assisted    | Final report generated from measured CSV records and figures.                                                     |
| `ai_log/conversation_2026-10-22.md`                                       | AI-generated   | Ticket 08 interaction log.                                                                                        |

The assignment PDF is a supplied reference document, not authored here. Continue updating this table as source files are added.
