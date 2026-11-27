# PEP initialization comparison — 19 November 2026

The authorized fixed test completed all 16 trajectories at 5,000 sweeps each. **The initial-condition question remains unresolved at A=20.** A=1 late-window results are close to the analytic uniform fixed-N reference. At A=20, the last window separates the observed random and stripe trajectory-mean ranges, but the preceding window does not. The frozen rule requiring separation with the same ordering in both windows was not satisfied for either observable.

## Scope and evidence

L=20, density=0.5, A=1 and 20, random and stripe initial occupation, four independent RNG streams per condition. The total budget was 16,000,000 attempted moves. Execution took about 56 seconds on this host; this is not a portable runtime estimate or an acceleration claim.

The original `pep_core.py` is byte-identical to the source recovered from the earlier project package. Its eight implementation-check groups passed. All 16 specified conditions and 4,016 recorded occupation/orientation snapshots were present. Particle number was conserved; the two plotted observables were recomputed from every snapshot. States and RNG states were saved every 500 sweeps. Source and protocol hashes still match the pre-execution freeze. See `verification.json`, `environment.json`, `status.json` and `freeze.json` in `completed_run/`.

## Numerical result

Each number below averages four **trajectory window means**, each based on 50 correlated measurements. These are descriptive estimates, not independent-snapshot confidence intervals.

| A | Observable | Window | Random initial state | Stripe initial state | Stripe minus random |
|---|---|---|---:|---:|---:|
| 1 | S_low | 3001–4000 | 0.234038 | 0.285356 | +0.051318 |
| 1 | S_low | 4001–5000 | 0.270447 | 0.261759 | −0.008687 |
| 1 | Local-density variance | 3001–4000 | 0.009343 | 0.009595 | +0.000252 |
| 1 | Local-density variance | 4001–5000 | 0.009631 | 0.009520 | −0.000111 |
| 20 | S_low | 3001–4000 | 2.130432 | 2.025869 | −0.104563 |
| 20 | S_low | 4001–5000 | 2.686240 | 1.359777 | −1.326463 |
| 20 | Local-density variance | 3001–4000 | 0.043323 | 0.045385 | +0.002062 |
| 20 | Local-density variance | 4001–5000 | 0.047851 | 0.039739 | −0.008113 |

For A=1 the analytic uniform fixed-N means are S_low ≈ 0.250627 and local-density variance ≈ 0.0093985. Agreement in these two means is supportive of the control's behavior, not a proof that its full joint distribution has converged.

For A=20 in the last window, the S_low trajectory-mean ranges are [1.637528, 3.509237] for random and [1.216076, 1.484652] for stripe. The local-variance ranges are [0.04205648, 0.05264560] and [0.03861120, 0.04196976]. Both are disjoint in that window; both overlap in the preceding window. The small local-variance range gap in particular should not be interpreted as a significance result.

## Scientific decision

**STOP_FIXED_INITIALIZATION_TEST_COMPLETE.** The budget is complete. No adaptive extension, seed replacement, new grid, phase fitting or training is triggered.

- Established: the frozen simulator and analysis ran correctly; these sixteen finite trajectories and their window statistics are reproducible from recorded code, seeds and checkpoints. Both A=20 groups have larger late-window structure measures than the A=1 groups in this sample.
- Not established: persistent initial-condition separation under the prespecified two-window rule, independence from initialization, a stationary joint distribution, phase coexistence or a phase boundary.
- The negative range-rule result is **not** an equivalence result. In particular, it does not erase the last-window A=20 difference. Sampling fluctuations, slow dynamics and initialization effects are not distinguished by this bounded test.
- These data have not been qualified as stationary expTM training data. One density and two A values cannot validate the full activity–density map.

The next useful step is to review these limits when choosing the thesis prediction target (a defined finite-time ensemble versus a stationary ensemble), rather than automatically lengthening runs. Any substantive successor requires its own justified question and bounded authorization.

## 中文解读

这次模拟已完成，但 A=20 的初态影响仍未解决。最后 1,000 sweeps 中，随机初态和条带初态的结果有差异；前一个窗口却没有相同的分离，因此不能声称获得了稳定的两种状态，也不能声称初态影响已消失。A=1 的两个结构量接近解析对照值，是支持性检查，不能代替完整分布的验证。

保留全部结果，在这里结束这次固定测试。暂不把这些构型当成已验证的 stationary training data，也不据此绘制稳态相边界。
