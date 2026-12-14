#!/bin/bash
#SBATCH --partition=YOUR_PARTITION
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=12:00:00

cd "$(dirname "$0")/.."
# source /path/to/your/venv/bin/activate
export OPENAI_API_KEY=dummy
export HF_HOME=/path/to/huggingface/cache
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TMPDIR="${TMPDIR:-/tmp}"

python -m pip install faiss-cpu

python c5_task_evaluation/run_evalution.py \
    --pipeline retrieval \
    --dataset qald10_quest \
    --subset test \
    --dataset_file dataset/TRQA/wiki2/test/queries_wiki2_test.jsonl \
    --qrel_file dataset/TRQA/wiki2/test/trec_qrels_wiki2_test.txt \
    --retriever spladepp \
    --index_dir corpus_datasets/corpus \
    --corpus_path /path/to/corpus_wikipedia_en-20251001_rewritten_partial.jsonl \
    --retrieval_eval_ks 3 10 100 1000 \
    --run spladepp_wiki2_partial
