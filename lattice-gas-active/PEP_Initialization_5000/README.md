# PEP initialization test — complete reproducible package

解压整个 ZIP。在 VS Code 中打开解压后的文件夹，再打开 `04_PEP_Initialization_5000_EN.ipynb`。按顺序运行前面的 review cells 即可；默认读取已完成结果，不启动新模拟。只复制 notebook 会缺少依赖文件。

Extract the entire ZIP and open its folder in VS Code. Run the English notebook in order with NumPy and Matplotlib. The default reviews the completed host run. Keep both `.py` files beside the notebook. Set the explicit `PROJECT_DIR = Path(r"C:\...\PEP_Initialization_5000")` if needed.

## Contents

- `RESULTS.md`: scientific outcome and stopping decision.
- `completed_run/protocol.json`, `freeze.json`: pre-execution analysis plan, source hashes and timestamp.
- `completed_run/window_means.csv`, `decision.json`: all independent-trajectory window summaries and the fixed descriptive rule.
- Sixteen trajectory folders: metadata, all sampled occupation/orientation fields, all measurements, checkpoint states and RNG state every 500 sweeps, including the initial state.
- `pep_core.py`: unchanged original simulator, with its original implementation checks.
- `initialization_test.py`: fixed experiment, verification, analysis and plotting.
- `prior_time_review.json`: the prior 500-sweep diagnostic motivating this distinct task; its historical paths need not exist here.
- `execution.log`: actual host execution log.
- `SHA256SUMS.json`: hashes of package files (except the manifest itself).

The original update implementation was associated with Soto & Golestanian, Physical Review E 89, 012706 (2014), Section II. This test uses the existing project implementation, not a newly verified replication of a published phase diagram. No attraction term, physical temperature or chemical potential is added.

The fixed budget is 16 trajectories x 5,000 sweeps x 200 attempts = 16,000,000 attempts. A trajectory is the replication unit. The four seeds per condition and two late windows support descriptive comparisons only; the range rule is not a statistical test or a convergence guarantee.

The completed result does not qualify a stationary distribution, phase boundary or expTM training dataset. Stop at this experiment's decision; do not rerun merely to obtain a preferred outcome.
