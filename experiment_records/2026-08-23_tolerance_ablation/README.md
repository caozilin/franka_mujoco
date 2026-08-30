# TaskTol benchmark records

This directory is a frozen summary of ten complete Panda training-task
benchmarks: seven earlier three-episode suites and three new ten-episode
suites. The two batches are recorded together, but use different training
datasets and must not be interpreted as a controlled cross-batch comparison.
The three new suites use datasets whose v2 and v3 training data additionally
remove static frames. It is intentionally separate from `benchmark_results/`,
which contains the raw per-frame rollouts and videos.

- `report_zh.md`: Chinese analysis and conclusions.
- `summary.csv`: one machine-readable row per experiment.

The earlier suites contain 25 tasks and three episodes per task (75 episodes);
the three new suites contain 25 tasks and ten episodes per task (250 episodes).
Unless otherwise stated, trajectory metrics include successful episodes only
and are macro-averaged so that each episode has equal weight. The report keeps
the dataset provenance explicit when presenting the combined record.

The static-timeout diagnostic marks a timeout when more than 90% of its final
100 frames have translation action below 0.5 mm and rotation action below 0.5
degrees. At 10 Hz this is the final ten seconds.

The older 40k policy suite predates server-side model metadata. Its checkpoint
identity is mapped to 40k from the corresponding launch record; newer suites
record model/checkpoint information directly in `suite.json`.
