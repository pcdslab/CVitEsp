#!/bin/bash

# Example of running python script in a batch mode

#SBATCH -J CSeg1dInter
#SBATCH --nodes=1       
#SBATCH --gpus=2
#SBATCH -o CSeg1dInter.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=ppara014@fiu.edu

# Load software
# module load python-3.8.12-gcc-9.4.0-qgrxbxo
# module load cuda-11.6.0-gcc-9.4.0-system

export PATH="/lclhome/ppara014/miniconda3/bin:$PATH"
source activate fiuenv310



# Run python script
# RUNPATH=/disk/dragon-storage/homes/umohamma/notebooks_and_exps/
# cd $RUNPATH

srun python3 /lclhome/ppara014/Journal_Paper_EXP/InterpretabiltyFinal/FiringPowerEEGSuperImposedCVitSeg1D.py
# srun python3 /disk/dragon-storage/homes/ppara014/slurm_notebooks/train_paras_BM05_two_stages.py
# srun python3 /disk/dragon-storage/homes/ppara014/slurm_notebooks/train_paras_BM05-three_stages.py
# srun python3 /disk/dragon-storage/homes/ppara014/slurm_notebooks/train_paras_BM05-full-model.py
