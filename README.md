# MAS Assignment 3 - Task B (LBF in ir-sim)

Quick overview for the group (Jon, Christian, Youssef, Norliny, and me) so we can work in parallel and finish both the code and report by Dec 17.

We are implementing Field-Informed GNN-DQN for Level-Based Foraging on the `cave.png` map in `ir-sim`, comparing it against IDQN and a simple rule-based heuristic, and scaling the number of robots from N = 2 to 12.

Keep `contract/` and `configs/default.yaml` unchanged unless we all agree, since every folder imports from them.

## Work Split

| Member | Folder | Code | Experiments | Report |
| --- | --- | --- | --- | --- |
| Christian | `task1_map_env/` | `map_loader.py`, `env.py`, `test_task1.py` | Map check & sim speed vs. `mdownsample` | Sec 1-2: Setup, `ir-sim` & `cave.png` |
| Ajay | `task2_lbf_rules/` | `lbf_rules.py`, `observations.py`, `heuristics.py`, `test_task2.py` | Reward shaping vs. sparse + heuristic baseline | Sec 3: LBF rules, POSG obs & heuristic |
| TBD | `task3_gnn_model/` | `networks.py`, `replay_buffer.py`, `test_task3.py` | IDQN vs. GNN-DQN (1-hop, 2-hop, intent bit) at N=4 | Sec 4: Model architecture & equations |
| TBD | `task4_training/` | `trainer.py`, `train.py`, `test_task4.py` | Multi-seed training (N=2..10) & KL reg ablation | Sec 5: Training & non-stationarity |
| TBD | `task5_eval_viz/` | `evaluate.py`, `render_demo.py`, `test_task5.py` | Scaling N=2..12, zero-shot (4->12), `cave` vs. `empty`, GIFs | Sec 6-7: Scaling results & discussion |

## Setup

If uv is not installed, it can be installed using pip:

```powershell
python -m pip install uv
```

Then uv is used to setup the virtual environment:

```powershell
uv sync
uv run pytest -v
```

To run tests for a single folder:

```powershell
uv run pytest task2_lbf_rules -v
```

If you are training on a dedicated graphics card, install the CUDA 12.8 PyTorch build:

```powershell
uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu128
```
