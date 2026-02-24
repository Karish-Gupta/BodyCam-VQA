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

# Export FFmpeg paths for torchcodec
export LD_LIBRARY_PATH=$FFMPEG_HOME/lib:$LD_LIBRARY_PATH
export PKG_CONFIG_PATH=$FFMPEG_HOME/lib/pkgconfig:$PKG_CONFIG_PATH

pip install --upgrade pip
pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
pip install "triton>=3.3.0"
pip install ffmpeg-python
pip install --upgrade -q accelerate bitsandbytes
pip install transformers
pip install huggingface-hub
pip install -q av
pip install pillow
pip install torchvision==0.23.0
pip install torchaudio==2.8.0
pip install protobuf
pip install sentencepiece
pip install decord==0.6.0
pip install google-genai
pip install openai
pip install python-dotenv
pip install qwen-vl-utils


python -m pipeline.evaluation.inference