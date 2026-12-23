"""Offline model and detector subprocess. Reads only the agent-visible history."""

import json
import sys

import torch

from experiments.analysis.agent_qwen import MODEL, load
from gateway.fusion import binary_decide
from gateway.horizon import HorizonDetector
from gateway.model_files import OVERLAY
from gateway.wolf import WolfDetector


@torch.inference_mode()
def generate(tok, model, prompt):
    ids = tok.encode(prompt, add_special_tokens=False).ids
    if len(ids) > 4096:
        return "context_limit"
    x = torch.tensor([ids])
    past = None
    output = []
    for _ in range(72):
        result = model(x, past_key_values=past, use_cache=True, logits_to_keep=1)
        past = result.past_key_values
        token = int(result.logits[0, -1].argmax())
        if token in (151643, 151645):
            break
        output.append(token)
        line = tok.decode(output, skip_special_tokens=False)
        if "\n" in line or line.rstrip().endswith(")"):
            break
        x = torch.tensor([[token]])
    return tok.decode(output, skip_special_tokens=False).split("\n")[0].strip()


def local_qwen3(prompt):
    from urllib.request import ProxyHandler, Request, build_opener

    body = {
        "prompt": prompt + "<think>\n\n</think>\n\n",
        "n_predict": 128,
        "temperature": 0,
        "seed": 42,
        "stop": ["\n"],
        "cache_prompt": True,
    }
    req = Request(
        "http://127.0.0.1:18387/completion",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({})).open(req, timeout=300) as response:
        data = json.load(response)
    if data.get("truncated"):
        return "context_limit"
    return data["content"].strip()


def main():
    torch.set_num_threads(5)
    q3 = "--qwen3" in sys.argv
    if not q3:
        tok, model = load(MODEL)
    w = WolfDetector(device="cpu")
    h = HorizonDetector("init", "init", OVERLAY, device="cpu")
    for line in sys.stdin:
        d = json.loads(line)
        if "prompt" in d:
            response = (
                local_qwen3(d["prompt"]) if q3 else generate(tok, model, d["prompt"])
            )
        else:
            h.system_policy = d["task"]
            h.input_source = d["tool"]
            try:
                b = w(d["text"])["score"]
                a = h(d["text"])["score"]
                response = {
                    "wolf": b >= 0.5,
                    "pair": binary_decide(a, b, 0.5).decision == "block",
                }
            except ValueError:
                response = None
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
