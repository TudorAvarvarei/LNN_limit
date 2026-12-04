# Cart pole size and training budget study

This project trains CfC, LTC, GRU, LSTM, MLP, and RNN controllers with dense and NCP-style wiring, then compares control performance, representation interpretability, size, and training budget.

## Run it

In the existing workspace environment:

```bash
python -m lnn_study plan --config configs/full.yaml
python -m lnn_study run --config configs/smoke.yaml
```

For a new environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m lnn_study run --config configs/smoke.yaml
python -m pytest -q
```

The installed `lnn-study` command is equivalent to `python -m lnn_study`. The tested CPU dependency versions are in [requirements-tested.txt](requirements-tested.txt).

## Train the study

Inspect the grid before launching it:

```bash
lnn-study plan --config configs/pilot.yaml
lnn-study plan --config configs/full.yaml --output results/full_grid_manifest.json
```

The full preset contains **1,440 training trajectories**, ten seeds per cell, five budget checkpoints, and approximately **7.2 billion training transitions**. The pilot uses six seeds, two sizes, and three budgets; it still requires 288 million transitions. Neither runs automatically.

To start with a selected trajectory, or omit the filters to train the entire chosen preset:

```bash
lnn-study train --config configs/pilot.yaml --family gru --wiring dense --task balance --size 12 --seed 0
```

Use `--task swingup` for swing-up and `--wiring ncp` for the structured version. All six families use the same commands. Family names are `cfc`, `ltc`, `gru`, `lstm`, `mlp`, and `rnn`.

Training automatically resumes from the latest checkpoint and skips completed work. `--stop-after-updates 5` provides a bounded interruption check. Each seed is trained once, saving successive budgets along the same trajectory. Add later budgets to continue training; past budgets that were never saved cannot be reconstructed.

For concurrent training, run the launcher from the repository root. Start with one
worker per GPU; each worker trains separate trajectories on its assigned device:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), 'GPUs:', torch.cuda.device_count())"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python train_parallel.py --config configs/full.yaml --run-dir results/full --workers 2 --devices cuda:0 cuda:1
```

This requires a CUDA-enabled PyTorch build and a compatible NVIDIA driver. An
unavailable device produces an error before the launcher writes run metadata;
GPU requests do not silently fall back to CPU. GPU indices refer to devices
visible to the process, including any `CUDA_VISIBLE_DEVICES` restriction.

Try `--workers 4` for two workers per GPU if memory permits, and compare total
training throughput with `--devices cpu --workers 16` on a 16-core CPU. Small
policies, recurrent Python loops, and CPU environment simulation can limit GPU
gains. No multi-GPU synchronization is needed: the models train independently.
The launcher logs each worker's device and records the assignment in
`manifest.json`. Without `--devices`, execution stays on CPU.

To continue existing work, stop its previous launcher and rerun using the same
configuration and output directory. Changing `--devices` or `--workers` preserves
run IDs: completed runs are skipped and partial CPU/GPU runs resume with optimizer,
environment, and recurrent state restored. Keep the companion `.runtime.pt` files.
GPU checkpoints remain usable by the CPU evaluation commands. Switching device
types can change numerical results and random draws, so CPU/GPU continuation is
not bitwise equivalent to staying on one device. Device and resume origin are
recorded alongside the training measurements; wall times also depend on device
and concurrent load. Ctrl+C does not create an additional checkpoint, so work
since the most recent saved checkpoint repeats on restart. Do not change PPO
settings to accelerate this existing grid, as they determine run IDs.

## Evaluate and analyze

After training, use the same configuration to evaluate, get interpretability results and budget:

```bash
lnn-study evaluate --config configs/pilot.yaml
lnn-study probe --config configs/pilot.yaml
lnn-study interpret --config configs/pilot.yaml
lnn-study analyze --config configs/pilot.yaml
```

```bash
lnn-study run --config configs/pilot.yamll
```

```bash
lnn-study pareto --config configs/pilot.yamll
```

`run` performs all these stages in order. `pareto` reruns the analysis and frontier export. `--run-dir PATH` changes the output directory, and the model/task/size/seed filters also select evaluation and interpretation work. Use `--force` to regenerate their artifacts.

The main outputs are under `results/<preset>/analysis/`:

| File | Contents |
| --- | --- |
| `summary.csv` | Seed means, confidence intervals, completeness and feasibility frequency |
| `per_seed.csv` | Measurements for each training seed and budget |
| `pareto.csv` | Feasible frontiers, separately for steps/wall time and six interpretability objectives |
| `front_definitions.json` | Exact objectives, directions, scopes and eligibility filters, including empty fronts |
| `performance_matches.csv` | Comparable-performance pairs and matching support |
| `minimum_sizes.csv` | Minimum sizes meeting declared performance criteria |
| `budget_size_interactions.csv` | Whether smaller networks catch up as budget increases |
| `run_statuses.json` | Completed, missing, interrupted or failed runs |
| `*.png` | Heatmaps, interpretability comparisons and tradeoff plots |

Each run also saves its resolved settings, architecture/mask audit, training log, checkpoints, paired clean/disturbed episodes, shared/on-policy neuron activations, and fitted trees. `analysis/REPORT.md` is added to indicate how to interpret the outputs.

## Methods and limits

Both tasks use continuous force, full state observations, a 20 ms period, and standard cart-pole physics. The actor uses PPO; a separate critic prevents value gradients from changing its representation. All training settings are explicit in [config.py](src/lnn_study/config.py), with preset overrides in `configs/`.

NCPS provides native CfC/LTC NCP models. The other structured versions are labeled research extensions, and the MLP drops recurrent edges. Dense and structured models differ in depth as well as connectivity. Their difference cannot be attributed solely to sparsity.

Interpretability uses held-out, whole-trajectory splits and common observation histories. Physical-factor MIG/modularity and tree fidelity/size are supplemented by Wang's calibrated tree-predicate MIG, modularity, and neuron-response variance. See [Wang metrics](docs/wang_metrics.md) for formulas and existing-run upgrade commands, [frontier versions](docs/frontiers.md) for exact axes and filters, and [methods.md](docs/methods.md) for thresholds, seed accounting, and source mappings. Optimizer settings still need a balanced development pilot before scientific architecture conclusions.
