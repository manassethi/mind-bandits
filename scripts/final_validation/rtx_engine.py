"""Pinned, text-only serving and smoke checks for the November 29 LLM campaign."""

import argparse
import importlib.metadata
import json
import os
import platform
from pathlib import Path

from scripts.final_validation.common import fingerprint, write_json

MANIFEST = Path("experiments/llm_rtx_20261129/protocol.json")
SERVING = {
    "dtype": "bfloat16", "max_model_len": 4096,
    "gpu_memory_utilization": 0.88, "tensor_parallel_size": 1,
    "max_num_seqs": 64, "max_num_batched_tokens": 8192,
    "language_model_only": True, "seed": 0,
    "generation_config": "vllm",
}
CHAT_KWARGS = {"enable_thinking": False}


def model_spec(index):
    return json.loads(MANIFEST.read_text())["models"][index]


def vllm_engine(model, max_tokens, temperature, tp=1, chat_template_kwargs=None, revision=None):
    """Use unquantized weights, fixed sampling defaults, and no hidden reasoning."""
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import LLM, SamplingParams

    if tp != 1 or not revision:
        raise ValueError("This campaign requires one GPU and an immutable model revision")
    llm = LLM(model=model, revision=revision, tokenizer_revision=revision, **SERVING)
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens,
                            top_p=1.0, top_k=-1, repetition_penalty=1.0)

    def generate(conversations):
        outputs = llm.chat(conversations, params, use_tqdm=False,
                           chat_template_kwargs=CHAT_KWARGS)
        if len(outputs) != len(conversations):
            raise RuntimeError("Serving returned the wrong number of responses")
        return [(o.outputs[0].text, len(o.prompt_token_ids), len(o.outputs[0].token_ids))
                for o in outputs]
    return generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("download", "smoke"))
    parser.add_argument("--model-index", type=int, choices=range(4), required=True)
    args = parser.parse_args()
    spec = model_spec(args.model_index)
    root = Path(os.environ["FINAL_OUT"])
    name = spec["model"].split("/")[-1]
    if args.stage == "download":
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        path = snapshot_download(spec["model"], revision=spec["revision"], max_workers=4)
        tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"],
                                                  local_files_only=True)
        # Exercise both prompt shapes before reserving an RTX device.
        messages = [{"role": "system", "content": "Choose an article."},
                    {"role": "user", "content": "[1] A headline. Reply Choice: 1."}]
        for turns in (messages, messages + [{"role": "assistant", "content": "CALL_TOOL"},
                                           {"role": "user", "content": "Posterior mean: 2%. Choose an article."}]):
            encoded = tokenizer.apply_chat_template(turns, add_generation_prompt=True,
                                                      tokenize=True, **CHAT_KWARGS)
            if not encoded:
                raise RuntimeError("Model chat template returned an empty prompt")
        write_json(root / "downloads" / f"{name}.json", {**spec, "snapshot_path": path,
                                                         "chat_templates_checked": True})
        print("Downloaded", spec["model"], spec["revision"], flush=True)
        return

    import numpy as np
    import torch
    from src.agents.llm_agent import AgentRun, parse_choice, parse_ranking, prior_prompt, tool_output

    generate = vllm_engine(spec["model"], max_tokens=160, temperature=1.0,
                           revision=spec["revision"])
    heads = json.loads(Path("results/q4/envs.json").read_text())
    environments = np.load("results/q4/envs.npz")
    conversations, kinds, sizes = [], [], []
    for k in (5, 10):
        for pool in (0, 1):
            titles = [a["title"] for a in heads[f"K{k}"][pool]]
            agent = AgentRun(titles, environments[f"K{k}_mu"][pool],
                             environments[f"K{k}_uniforms"][pool, :500], True, pool)
            for with_stats in (False, True):
                messages = agent.base_messages(0)
                if with_stats:
                    messages += [{"role": "assistant", "content": "CALL_TOOL"},
                                 {"role": "user", "content": tool_output(agent.shows, agent.clicks, agent.rng)}]
                conversations.append(messages)
                kinds.append("statistics_choice" if with_stats else "choice_or_tool")
                sizes.append(k)
            conversations.append([{"role": "user", "content": prior_prompt(titles)}])
            kinds.append("ranking")
            sizes.append(k)
    responses = generate(conversations)
    records = []
    for kind, k, (text, pt, ct) in zip(kinds, sizes, responses):
        valid = (parse_ranking(text, k) is not None if kind == "ranking" else
                 parse_choice(text, k) is not None or (kind == "choice_or_tool" and "CALL_TOOL" in text))
        records.append({"kind": kind, "K": k, "text": text, "valid": valid,
                        "prompt_tokens": pt, "completion_tokens": ct})
    # This is a serving/protocol gate, not a selection on click performance.
    choice_valid = sum(r["valid"] for r in records if r["kind"] != "ranking")
    ranking_valid = sum(r["valid"] for r in records if r["kind"] == "ranking")
    gpu = torch.cuda.get_device_properties(0)
    hardware = {"hostname": platform.node(), "gpu": torch.cuda.get_device_name(0),
                "gpu_memory_bytes": gpu.total_memory, "capability": list(torch.cuda.get_device_capability())}
    if "RTX" not in hardware["gpu"].upper():
        raise RuntimeError(f"Expected an RTX GPU, received {hardware['gpu']}")
    passed = choice_valid >= 6 and ranking_valid >= 1
    report = {"model": spec, "passed": passed, "hardware": hardware,
              "choices_valid_of_8": choice_valid, "rankings_valid_of_4": ranking_valid,
              "versions": {name: importlib.metadata.version(name) for name in
                           ("torch", "transformers", "vllm", "huggingface-hub")},
              "serving": SERVING, "chat_template_kwargs": CHAT_KWARGS,
              "responses": records,
              "provenance": fingerprint(spec, [Path(__file__), MANIFEST,
                  Path("results/q4/envs.npz"), Path("results/q4/envs.json"),
                  Path("src/agents/llm_agent.py")])}
    write_json(root / "smoke" / f"{name}.json", report)
    print(json.dumps({"model": name, "passed": passed, "hardware": hardware,
                      "choices_valid_of_8": choice_valid, "rankings_valid_of_4": ranking_valid}), flush=True)
    if not passed:
        raise RuntimeError("Smoke check did not pass; dependent experiments must stay blocked")


if __name__ == "__main__":
    main()
