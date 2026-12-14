#!/bin/bash
#SBATCH --partition=YOUR_PARTITION
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gres=gpu:2
#SBATCH --mem=16G
#SBATCH --time=12:00:00

cd "$(dirname "$0")/.."
# source /path/to/your/venv/bin/activate
export OPENAI_API_KEY=dummy
export HF_HOME=/path/to/huggingface/cache
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TMPDIR="${TMPDIR:-/tmp}"
export CAR_STATS_FILE="$SLURM_SUBMIT_DIR/car_stats_${SLURM_JOB_ID}.jsonl"

python c5_task_evaluation/run_evalution.py \
    --pipeline generation \
    --dataset qald10_quest \
    --subset test \
    --dataset_file dataset/TRQA/wiki2/test/queries_wiki2_test.jsonl \
    --qrel_file dataset/TRQA/wiki2/test/trec_qrels_wiki2_test.txt \
    --retriever spladepp \
    --generation_method deep_research \
    --deep_research_model search_r1 \
    --index_dir corpus_datasets/corpus \
    --corpus_path /path/to/corpus_wikipedia_en-20251001_rewritten_partial.jsonl \
    --retrieval_eval_ks 3 10 100 1000 \
    --retrieval_topk 0 \
    --ambiguity_aware 1 \
    --ambi_strength 0.4 \
    --max_iter 5 \
    --devices 0 \
    --num_workers 1 \
    --run search_r1_spladepp_wiki2_car_ambi_0_4_v2 
