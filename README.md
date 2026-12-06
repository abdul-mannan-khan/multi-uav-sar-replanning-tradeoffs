# Sparse warm-start replanning for multi-UAV search and rescue

Code, raw results, analysis scripts and preregistrations for the article

> A. M. Khan, A. Nouman and B. Jamil, "Sparse Warm-Start Replanning for Multi-UAV Search and Rescue Under a
> Coverage-Movement Trade-Off," submitted to IEEE Access, 2026.

A team of UAVs hovers over a search area. When a survivor is reported, a UAV is lost or a no-fly zone is declared, the
team must be redeployed. The sparse warm start (SWS-R) keeps the current plan, moves positions out of new no-fly
zones, and relocates one UAV at a time where the coverage gain outweighs the flight distance. The repository also
holds the 22 replanners it is benchmarked against.

## Contents

| Path | Contents |
|---|---|
| `sar_coverage_planner/` | Planner package: scenario and sensing model, solvers, SWS-R (`sparse_ws.py`), baselines, deconfliction, mission loop (`agent/`) |
| `experiments/ras/` | Experiments R1 to R19 and R21 and the analysis (`analyze.py` and `analyze_r*.py`) |
| `experiments/shared/` | Scenario generator and helpers shared by the experiments |
| `results/ras/` | Raw result files with their scenario seeds |
| `sim/airsim/` | PX4 software-in-the-loop flights in AirSim: scripts, settings, logs, terrain maps |
| `sim/hil/` | Hardware-in-the-loop comparison on a Pixhawk 6C (R20): scripts and logs |
| `infra/vastai/ras/` | Scripts that ran the experiments on rented compute |
| `docs/preregistrations/` | Preregistration documents and their dates (`DATES.md`) |
| `paper/access/generated/` | Numbers and tables of the article, as written by the analysis |
| `paper/access/PROVENANCE.md` | The result file behind every number, table and figure |

## Reproducing the numbers of the article

Python 3.12 with NumPy 1.26 and SciPy 1.11 was used.

```
pip install numpy scipy
python3 experiments/ras/analyze.py        # run from the repository root; needs about 4 GB of memory
```

This reads `results/ras/` and the flight logs and rewrites `paper/access/generated/results_macros.tex` (12,363 values),
the tables and `paper/access/PROVENANCE.md`. The committed files are the output of this command.

## Re-running experiments

Each experiment is one script in `experiments/ras/`, for example

```
python3 experiments/ras/r19_sws.py --help
```

The flights need AirSim and PX4 v1.14.3. The Docker images `abdulmannan617/sar-airsim` (urban environment, PX4 and
the flight stack) and `abdulmannan617/airsim-landscape-mountains` (mountain environment) hold them.

## Notes

- `results/ras/superseded/` holds runs that were replaced and are not used by the analysis.
- The trained policy files of the learned-placement comparisons (R4, and R21 with an admissibility mask) are not included; their result files and the R21 learning curves are. R21 needs `stable-baselines3` and `sb3-contrib` 2.9.0.
- The label "CFDE" in code and result files denotes the two-run differential evolution with re-seeding.

## License

MIT, see `LICENSE`.
