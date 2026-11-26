# DLRL

DLRL runs reproducible text reinforcement learning experiments for math and code. The Hopper run ledger records the model revisions, evaluation protocol, and completed results. The accelerator launch recipes reuse the frozen GSM8K inputs and integer reward function.

- [Hopper baseline and run ledger](RUNS.md)
- [Model × algorithm launch scripts](scripts/README.md)
- [Ascend 910B2 and 910C](ascend/README.md)
- [Hygon BW1000](BW1000.md)

The accelerator smoke tests verify training execution and checkpoint export. For numerical parity, capture full-vocabulary policy logits on identical fixed continuations and identical checkpoint bytes on H200 and the candidate accelerator. The comparison reports global and worst-token relative L2, maximum absolute error, RMSE, and top-1 agreement. A limit of `0.05` gates the worst-token relative L2 at 5%. Use `0.01` for the tighter criterion. Train-to-rollout checks use the separate per-token raw log-prob capture.
