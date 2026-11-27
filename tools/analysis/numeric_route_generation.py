"""Compare direct and latent-boundary generation under numeric perturbations."""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from latentmas_reprop.domain.services.kv_cache import concat_past_kv, dense_kv_layers
from tools.analysis.numeric_route_pilot import CASES, SEEDS, SOURCE

OFF = SOURCE.with_name(
    "caadea3fed8b25b62685b31d73c1bfbc053370f79a5b817ab023468209fa004c"
)
OUTPUT = Path("artifacts/numeric_route_generation")
LIMIT = 2048


def latent_boundary(directory, prefix, branches, model):
    batch = len(branches)
    segments = [
        torch.load(
            directory.parent / f"ls{step}/kv.pt", map_location="cpu", weights_only=False
        )
        for step in (10, 20)
    ]
    donor = concat_past_kv(segments)
    assert donor.get_seq_length() == 20
    length = prefix.get_seq_length()
    layers = []
    for receiver, tail in zip(
        dense_kv_layers(prefix)[0], dense_kv_layers(donor)[0], strict=True
    ):
        layers.append(
            tuple(
                torch.cat((p, t.to(p).expand(batch, -1, -1, -1)), dim=2)
                for p, t in zip(receiver, tail, strict=True)
            )
        )
    hidden = torch.load(directory / "hidden.pt", map_location="cpu", weights_only=True)
    assert hidden.shape == (length + 20, model.config.hidden_size)
    logits = model.lm_head(hidden[-1].to(model.device)).expand(batch, -1)
    mask = torch.ones((batch, length + 20), dtype=torch.long, device=model.device)
    mask[[i for i, (_, c) in enumerate(branches) if c == "blocked"], length:] = 0
    return DynamicCache(ddp_cache_data=layers), logits, mask


@torch.inference_mode()
def collect(model, tokenizer, case, alignment, seed, previous=None):
    index, phrase, values = case
    directory = (
        OFF if alignment == "off" else SOURCE
    ) / f"samples/{index:06d}/shared/ls20"
    meta = json.loads((directory / "result.json").read_text())
    orig_value = 16 if index == 0 else 90
    assert meta["prompt"].count(phrase) == 1
    conditions = ["direct"] if alignment == "shared" else ["visible", "blocked"]
    branches = [(v, c) for v in values for c in conditions]
    if previous:
        branches = [(r["value"], r["condition"]) for r in previous]
    prompts = [
        meta["prompt"].replace(phrase, phrase.replace(str(orig_value), str(v)))
        for v, _ in branches
    ]
    ids = tokenizer(
        prompts, add_special_tokens=False, return_tensors="pt"
    ).input_ids.to(model.device)
    assert (
        tokenizer(meta["prompt"], add_special_tokens=False).input_ids
        == meta["prompt_token_ids"]
    )
    assert ids.shape[1] == len(meta["prompt_token_ids"])
    prefill = model.model(ids, use_cache=True)
    if alignment == "shared":
        cache = prefill.past_key_values
        logits = model.lm_head(prefill.last_hidden_state[:, -1])
        mask = torch.ones_like(ids)
    else:
        cache, logits, mask = latent_boundary(
            directory, prefill.past_key_values, branches, model
        )
    del prefill
    generator = torch.Generator(device=model.device).manual_seed(seed)
    generated = [[] for _ in branches]
    finished = [False] * len(branches)
    stops = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    if previous:
        generated = [r["token_ids"].copy() for r in previous]
        assert all(len(ts) == LIMIT for ts in generated)
        saved = torch.tensor(generated, device=model.device)
        for chunk in saved.split(128, dim=1):
            start = mask.shape[1]
            positions = torch.arange(
                start, start + chunk.shape[1], device=model.device
            )[None, :]
            mask = torch.cat((mask, torch.ones_like(chunk)), dim=1)
            replay = model.model(
                chunk,
                past_key_values=cache,
                attention_mask=mask,
                position_ids=positions,
                use_cache=True,
            )
            cache = replay.past_key_values
        logits = model.lm_head(replay.last_hidden_state[:, -1])
        noise = torch.empty(
            model.config.vocab_size, device=model.device, dtype=torch.float32
        )
        for _ in range(LIMIT):
            noise.exponential_(generator=generator)
    for step in range(LIMIT):
        scores = logits.float() / 0.6
        noise = torch.empty_like(scores[0]).exponential_(generator=generator)
        token = (scores - noise.log()).argmax(-1, keepdim=True)
        for i, t in enumerate(token.flatten().tolist()):
            if not finished[i]:
                generated[i].append(t)
                finished[i] = t in stops
        if all(finished) or step == LIMIT - 1:
            break
        position = torch.full_like(token, mask.shape[1])
        mask = torch.cat((mask, torch.ones_like(token)), dim=1)
        response = model(
            token,
            past_key_values=cache,
            attention_mask=mask,
            position_ids=position,
            use_cache=True,
        )
        cache = response.past_key_values
        logits = response.logits[:, -1]
    rows = []
    for i, (value, condition) in enumerate(branches):
        tokens = generated[i]
        if finished[i]:
            tokens = tokens[:-1]
        raw = tokenizer.decode(tokens, skip_special_tokens=False)
        before, close, after = raw.partition("</think>")
        rows.append(
            {
                "sample": index,
                "seed": seed,
                "alignment": alignment,
                "condition": condition,
                "value": value,
                "source": str(directory),
                "prompt": prompts[i],
                "token_ids": generated[i],
                "text": raw,
                "complete": finished[i],
                "has_close": bool(close),
                "reasoning": before.removeprefix("<think>").strip()
                if close or "<think>" in before
                else "",
                "final": after.strip()
                if close
                else ("" if "<think>" in before else before.strip()),
            }
        )
    return rows


def main():
    identity = json.loads((SOURCE / "state.json").read_text())["identity"]
    off = json.loads((OFF / "state.json").read_text())["identity"]
    assert (
        identity["realignment"]
        and not off["realignment"]
        and identity["weights"] == off["weights"]
    )
    options = {"revision": identity["weights"], "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(identity["model"], **options)
    model = AutoModelForCausalLM.from_pretrained(
        identity["model"],
        dtype=torch.float16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        **options,
    ).eval()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for case in CASES:
        for alignment in ("shared", "off", "on"):
            for seed in SEEDS:
                path = OUTPUT / f"{case[0]}_{alignment}_{seed}.json"
                if not path.exists():
                    rows = collect(model, tokenizer, case, alignment, seed)
                    save(path, rows)
                rows = json.loads(path.read_text())
                extended = path.parent / "extended" / path.name
                if extended.exists():
                    continue
                pending = [i for i, r in enumerate(rows) if not r["complete"]]
                if pending:
                    for start in range(0, len(pending), 3):
                        indices = pending[start : start + 3]
                        previous = [rows[i] for i in indices]
                        new = collect(model, tokenizer, case, alignment, seed, previous)
                        for i, r in zip(indices, new, strict=True):
                            assert r["token_ids"][:LIMIT] == rows[i]["token_ids"]
                            rows[i] = r
                    extended.parent.mkdir(exist_ok=True)
                    save(extended, rows)


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=2))
    tmp.replace(path)
    print(path, [len(r["token_ids"]) for r in rows], flush=True)


if __name__ == "__main__":
    main()
