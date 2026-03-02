#!/bin/bash
#SBATCH -N 1                          # allocate 1 compute node
#SBATCH -n 1                          # total number of tasks
#SBATCH --mem=128g                     # allocate 128 GB of memory
#SBATCH -J "qwen3VL"              # name of the job
#SBATCH -o qwen3VL%j.out         # name of the output file
#SBATCH -e qwen3VL%j.err         # name of the error file
#SBATCH -p short                      # partition to submit to
#SBATCH -t 10:00:00                   # time limit of 12 hours
#SBATCH --gres=gpu:H200:1             # request 1 H200 GPU

cd $SLURM_SUBMIT_DIR/../..

module load python/3.10.2/mqmlxcf
module load cuda/12.4.0/3mdaov5

python -m venv env
source env/bin/activate

module load ffmpeg/6.1.1/cup2q2r

pip install --upgrade pip
pip install torch torchvision torchaudio
pip install transformers accelerate bitsandbytes
pip install decord
pip install "qwen-vl-utils[decord]"
pip install pillow numpy requests
pip install huggingface_hub
pip install transformers


python -m bodycam_vqa_pipeline.qwen_vlm_summary_baseline.qwen_baseline