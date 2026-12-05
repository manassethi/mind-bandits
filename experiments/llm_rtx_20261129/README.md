# Newer-LLM replication and model expansion

This campaign is complete: four models, six conditions per model, 88 agent configurations, and 1,320,000 action rounds. No SAE experiments are added. The snapshot preserves all 38,490 parsing failures and every fallback action.

## Models and execution

| Model | Immutable revision |
|---|---|
| [Gemma-4-12B-IT](https://huggingface.co/google/gemma-4-12B-it) | `43c9d014b231474fa7212dbb48a762566c2b255d` |
| [Gemma-4-31B-IT](https://huggingface.co/google/gemma-4-31B-it) | `842da3794eaa0b77d5f08bae87a17459d91ff475` |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` |

Gemma uses instruction-tuned `-it` checkpoints; the unsuffixed models lack the required chat templates. The runs used one RTX PRO 6000 Blackwell Server Edition per job, bfloat16 without quantization, vLLM 0.32.0, PyTorch 2.13.0/CUDA 13.0, and Transformers 5.19.0. The [protocol](protocol.json) records fixed pools, checksums, settings, and the historical allocation. Its `remote_root` is provenance, not a required directory on another computer.

There are thirty independent pools at each of K=5/10 and 500 rounds. Six conditions test the original prompt, temperature zero, shuffled order, anonymous titles, one initial pull per arm, and always-displayed statistics. All except the last have no-tool and optional-tool partners. One generation seed is used per condition. The original frozen simulator bank supplies population-average rates and paired reward uniforms.

## Saved results

- [All model/condition results](../../results/llm_rtx_20261129/README.md)
- [Audit, paired vectors, diagnostics, and prior results](../../results/llm_rtx_20261129/detailed_analysis/summary.json)
- [Agent contrasts](../../results/llm_rtx_20261129/detailed_analysis/contrasts.csv)
- [Headline-prior contrasts](../../results/llm_rtx_20261129/detailed_analysis/prior_contrasts.csv)

No newer-agent contrast survives its complete exploratory posterior-mean, optional-tool, ablation, or original cross-model Holm family. Unresolved evidence does not establish equivalence. Qwen3.8's original tool-enabled settings have 18–25% fallback rates. More than 99% of its failed single-call decisions consume all 160 tokens; stop reasons were not retained. Neither dropping failures nor assuming that a longer budget would help provides a valid counterfactual.

## Audit and plot without model inference

Run from the repository root using the core environment:

```bash
# Retrieve the original paired probability bank and saved action arrays.
git lfs pull --include="results/q4/envs.npz,results/llm_rtx_20261129/q4_ablation/**/decisions.npz"
# Reconstruct rewards/regrets; run fixed exploratory CPU headline-prior controls.
.venv/bin/python -m scripts.final_validation.q4_rtx_report
# Plot paired contrasts, tool/fallback behavior, learning curves, and priors.
.venv/bin/python -m scripts.final_validation.q4_rtx_figures
```

The audit validates revisions, actual hardware/account, uninterrupted trajectories, inference-source hashes, and shared environments. It then uses the existing rank-to-rate map at strengths 10/100/1,000, with same-strength flat priors and fifty within-pool shuffled controls. All strengths and 48 exploratory comparisons are retained. Shuffles are averaged within a pool and do not increase the replication count.

Plotting alone uses the committed detailed summary without raw LFS arrays. The audit targets the published `results/llm_rtx_20261129` snapshot. Recomputed provenance can contain the new checkout's script path while scientific values remain unchanged.

## Run the pinned agents again

Use a compatible CUDA environment and enough GPU memory; the saved runs used a 96-GB-class RTX card. Authenticate through Hugging Face or set your own `HF_TOKEN`. Credentials are never committed. Keep the core and vLLM environments separate as described in the root README.

These Bash commands write a fresh output directory:

```bash
export FINAL_OUT=results/reproduction_rtx

for model_index in 0 1 2 3; do
  # Download the exact weights and check ordinary/tool-follow-up templates.
  .venv-vllm/bin/python -m scripts.final_validation.rtx_engine download --model-index "$model_index"
  # Test GPU loading, article choices, tool follow-ups, and prior rankings.
  .venv-vllm/bin/python -m scripts.final_validation.rtx_engine smoke --model-index "$model_index"

  mapfile -t model_spec < <(.venv-vllm/bin/python -c \
    'import json,sys; s=json.load(open("experiments/llm_rtx_20261129/protocol.json"))["models"][int(sys.argv[1])]; print(s["model"]); print(s["revision"])' "$model_index")
  # Original first, then the five controlled ablations.
  for condition in 5 0 1 2 3 4; do
    .venv-vllm/bin/python -m scripts.final_validation.q4_rtx \
      --model "${model_spec[0]}" --revision "${model_spec[1]}" \
      --index "$condition" --runs 30 --horizon 500
  done
done
```

Indices are `0=temperature0`, `1=shuffle`, `2=anonymous`, `3=warmup`, `4=always_stats`, and `5=original`. These pinned runners expect an RTX GPU. Run each smoke check successfully before the corresponding full conditions. Execute in a GPU allocation, not a login node. This example runs models sequentially.

Each condition saves its summary, decisions, provenance, and sampled transcripts. Restarting a checkpoint restarts the inference RNG; distinguish resumed trajectories from the uninterrupted published runs. Scheduler scripts and execution logs are not distributed.
