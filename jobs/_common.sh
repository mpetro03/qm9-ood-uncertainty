# Sourced by jobs/*.sh: load config, activate env, cd to repo.
set -euo pipefail
REPO_DIR=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$REPO_DIR/config.sh"
module load "$CONDA_MODULE" 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
cd "$PROJECT_DIR"
mkdir -p logs
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-none} $(date)"
