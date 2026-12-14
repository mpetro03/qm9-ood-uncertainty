# Setup on the Tufts cluster

```bash
cd /cluster/home/mpetro03/sokolovlab
git clone git@github.com:mpetro03/qm9-ood-uncertainty.git && cd qm9-ood-uncertainty
cp config.example.sh config.sh            # edit paths if needed
mkdir -p logs                              # Slurm writes logs/ before the job starts

module load miniforge                      # or whatever `module avail conda` shows
conda env create -p /cluster/home/mpetro03/sokolovlab/envs/qm9ood -f env/environment.yml
conda activate /cluster/home/mpetro03/sokolovlab/envs/qm9ood

# GPU stack (only needed for the GNN step). Pick the CUDA build the A100 nodes' driver supports:
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install torch_geometric
# radius_graph (SchNet/ViSNet/PaiNN) needs torch-cluster; wheel must match torch + CUDA:
pip install torch_cluster -f https://data.pyg.org/whl/torch-$(python -c "import torch;print(torch.__version__.split('+')[0])")+cu124.html
python -m pytest -q tests
```

## QM9 download: two traps

1. **RDKit must be importable on the first download.** PyG only parses the raw
   SDF, and stores SMILES, when RDKit is installed. Without it PyG silently
   downloads a pre-processed copy with no SMILES, and the scaffold split
   cannot be built. `scripts/01_prepare_qm9.py` refuses that copy; if it
   complains, delete `data/qm9_pyg/` and re-run.
2. **Compute nodes may be offline.** Run `python scripts/01_prepare_qm9.py`
   once on a login node; `jobs/01_prepare.sh` then finds the processed copy.

## Slurm names to check

`#SBATCH --partition` and `--gres` lines assume CPU partition `batch` and GPU
partition `gpu` with `gpu:a100:1`. Check with `sinfo -o "%P %G %l"` and edit, or
override at submit time: `sbatch -p preempt jobs/02_baselines.sh`.
