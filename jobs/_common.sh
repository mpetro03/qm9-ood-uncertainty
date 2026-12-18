# Sourced by jobs/*.sh: load config, activate env, cd to repo.
set -euo pipefail
REPO_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$REPO_DIR/config.sh"
source /cluster/home/mpetro03/miniconda3/etc/profile.d/conda.sh
# (conda.sh above already sets up conda)
conda activate "$CONDA_ENV"
cd "$PROJECT_DIR"
mkdir -p logs
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-none} $(date)"
