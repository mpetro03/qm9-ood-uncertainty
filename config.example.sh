# Copy to config.sh (git-ignored) and edit. Sourced by every jobs/*.sh script.

# Repo checkout on the cluster (group dir: home quota is small)
export PROJECT_DIR=/cluster/home/mpetro03/sokolovlab/qm9-ood-uncertainty

# Conda env created from env/environment.yml
export CONDA_ENV=/cluster/home/mpetro03/sokolovlab/envs/qm9ood

# Where QM9 and the derived tables live (a few GB with features)
export DATA_DIR=$PROJECT_DIR/data

# Module that provides conda on the cluster (check `module avail` names)
export CONDA_MODULE=miniforge
