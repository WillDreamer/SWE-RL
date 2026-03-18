export OPENAI_API_KEY='none'
export OPENAI_API_BASE='http://localhost:8001/v1'

python src/r2egym/agenthub/run/edit.py runagent_multiple \
  --traj_dir "./results/qwen-0.5b-memory-test" \
  --max_workers 1 \
  --start_idx 0 \
  --k 1 \
  --dataset "/data1/whx/SWE-Master/SWE-Bench-Verified" \
  --split "test" \
  --llm_name 'openai/Qwen/Qwen2.5-Coder-0.5B' \
  --use_fn_calling True \
  --exp_name debug-memory \
  --temperature 1.0 \
  --max_steps 20 \
  --max_steps_absolute 20 \
  --backend "docker" \
  --prepull_images False \
  --scaffold "openhands" \
  --use_lsp False \
  --used_yaml "./src/r2egym/agenthub/config/openhands/openhands_sp_fn_calling_memory.yaml" \
  --enable_compression True \
  --summary_window 10 \
  --keep_recent 5 \
  --compression_trigger_step 15 \
  --use_single_turn_summary False \
  --memory_output_path "/data1/whx/SWE-Master/R2E-Gym/results/qwen-0.5b-memory-test/memory_cache"
