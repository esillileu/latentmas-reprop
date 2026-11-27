"""Read a fixed original latent trajectory against four numeric prompt variants."""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from latentmas_reprop.domain.services.kv_cache import concat_past_kv, dense_kv_layers

SOURCE = Path(
    "storage/experiments/intervention_continuation/gsm8k/Qwen3-14B/"
    "456d07b81dcf811a23fe1300bb96d68b6e663bc7f02117c12150d1c90c03f984"
)
OFF = SOURCE.with_name(
    "caadea3fed8b25b62685b31d73c1bfbc053370f79a5b817ab023468209fa004c"
)
OUTPUT = Path("artifacts/numeric_route_pilot")
CASES = [(0, "16 eggs", [12, 16, 21, 27]), (12, "$90 to plant", [45, 60, 75, 90])]
SEEDS = [41, 42, 43]
LIMIT = 768


@torch.inference_mode()
def collect(model, tokenizer, index, phrase, values, seed, alignment):
    source = OFF if alignment == "off" else SOURCE
    directory = source / f"samples/{index:06d}/shared/ls20"
    metadata = json.loads((directory / "result.json").read_text())
    original = metadata["prompt"]
    assert original.count(phrase) == 1
    original_value = 16 if index == 0 else 90
    conditions = (
        ["visible", "blocked"]
        if alignment in ("on", "off")
        else ["direct" if alignment == "shared" else alignment]
    )
    prompts = [
        original.replace(phrase, phrase.replace(str(original_value), str(value)))
        for value in values
        for _ in conditions
    ]
    ids = tokenizer(prompts, add_special_tokens=False, return_tensors="pt").input_ids
    assert (
        ids[len(conditions) * values.index(original_value)].tolist()
        == metadata["prompt_token_ids"]
    )
    suffix = []
    if alignment == "dots":
        (dot,) = tokenizer.encode(".", add_special_tokens=False)
        (opening,) = tokenizer.encode("<think>", add_special_tokens=False)
        suffix = [opening] + [dot] * metadata["latent_steps"]
        assert metadata["latent_steps"] == 20
        assert tokenizer.decode(suffix) == "<think>" + "." * 20
        ids = torch.cat((ids, torch.tensor(suffix).expand(len(prompts), -1)), dim=1)
    zero_inputs = alignment in ("zero", "zero_with_think")
    audit = {}
    if alignment == "zero_with_think":
        (opening,) = tokenizer.encode("<think>", add_special_tokens=False)
        ids = torch.cat((ids, torch.full_like(ids[:, :1], opening)), dim=1)
    length = ids.shape[1]
    if zero_inputs:
        prompt_vectors = model.get_input_embeddings()(ids.to(model.device))
        count = metadata["latent_steps"]
        assert count == 20
        zeros = prompt_vectors.new_zeros(
            (len(prompts), count, model.config.hidden_size)
        )
        assert zeros.count_nonzero().item() == 0
        vectors = torch.cat((prompt_vectors, zeros), dim=1)
        receiver = model.model(inputs_embeds=vectors, use_cache=True).past_key_values
        assert receiver.get_seq_length() == length + count
        last_v = receiver.layers[-1].values[..., length:, :]
        audit = {
            "zero_positions": count,
            "input_abs_max": 0.0,
            "width": zeros.shape[-1],
            "opening_think": alignment == "zero_with_think",
            "closing_token": tokenizer.convert_tokens_to_ids("</think>"),
            "last_layer_value_abs_max": last_v.abs().amax(dim=(1, 2, 3)).tolist(),
        }
    else:
        receiver = model.model(ids.to(model.device), use_cache=True).past_key_values
    if alignment not in ("on", "off"):
        cache = receiver
        mask = torch.ones(
            (len(prompts), cache.get_seq_length()),
            dtype=torch.long,
            device=model.device,
        )
    else:
        segments = [
            torch.load(
                directory.parent / f"ls{step}" / "kv.pt",
                map_location="cpu",
                weights_only=False,
            )
            for step in (10, 20)
        ]
        donor = concat_past_kv(segments)
        pairs, _ = dense_kv_layers(donor)
        assert donor.get_seq_length() == 20
        layers = []
        for layer, donor_pair in zip(receiver.layers, pairs, strict=True):
            combined = []
            for prefix, saved in zip(
                (layer.keys, layer.values), donor_pair, strict=True
            ):
                tail = saved.to(prefix).expand(len(prompts), -1, -1, -1)
                combined.append(torch.cat((prefix, tail), dim=2))
            layers.append(tuple(combined))
        cache = DynamicCache(ddp_cache_data=layers)
        del layers
        mask = torch.ones(
            len(prompts), length + 20, device=model.device, dtype=torch.long
        )
        mask[1::2, length:] = 0
    del receiver
    prefix_length = mask.shape[1]
    query = torch.full_like(mask[:, :1], tokenizer.convert_tokens_to_ids("</think>"))
    generator = torch.Generator(device=model.device).manual_seed(seed)
    outputs = [[] for _ in prompts]
    done = [False] * len(prompts)
    stops = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    for step in range(LIMIT):
        mask = torch.cat((mask, torch.ones_like(query)), dim=1)
        position = torch.full_like(query, prefix_length + step)
        response = model(
            query,
            past_key_values=cache,
            attention_mask=mask,
            position_ids=position,
            use_cache=True,
        )
        cache = response.past_key_values
        logits = response.logits[:, -1].float() / 0.6
        # One exponential race per token step, shared across paired branches.
        noise = torch.empty_like(logits[0]).exponential_(generator=generator)
        query = (logits - noise.log()).argmax(-1, keepdim=True)
        for row, token in enumerate(query.flatten().tolist()):
            if not done[row]:
                outputs[row].append(token)
                done[row] = token in stops
        if all(done):
            break
    return [
        {
            "sample": index,
            "value": values[i // len(conditions)],
            "condition": conditions[i % len(conditions)],
            "seed": seed,
            "source": str(directory),
            "prompt": prompts[i],
            **(
                {
                    "prefill_suffix_ids": [
                        *suffix,
                        tokenizer.convert_tokens_to_ids("</think>"),
                    ]
                }
                if suffix
                else {}
            ),
            **(
                {
                    "zero_prefill": {
                        **audit,
                        "last_layer_value_abs_max": audit["last_layer_value_abs_max"][
                            i
                        ],
                    }
                }
                if zero_inputs
                else {}
            ),
            "token_ids": tokens,
            "text": tokenizer.decode(tokens, skip_special_tokens=True),
            "complete": done[i],
        }
        for i, tokens in enumerate(outputs)
    ]


def main():
    identity = json.loads((SOURCE / "state.json").read_text())["identity"]
    options = {"revision": identity["weights"], "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(identity["model"], **options)
    model = AutoModelForCausalLM.from_pretrained(
        identity["model"],
        dtype=torch.float16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        **options,
    ).eval()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for index, phrase, values in CASES:
        for seed in SEEDS:
            for alignment in ("on", "off", "shared", "dots", "zero", "zero_with_think"):
                prefix = "" if alignment == "on" else f"{alignment}_"
                path = OUTPUT / f"{prefix}{index}_{seed}.json"
                if alignment in ("dots", "zero", "zero_with_think"):
                    path = OUTPUT / alignment / f"{index}_{seed}.json"
                    path.parent.mkdir(exist_ok=True)
                if path.exists():
                    continue
                records = collect(
                    model, tokenizer, index, phrase, values, seed, alignment
                )
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(records, indent=2))
                tmp.replace(path)
                print(path, [len(row["token_ids"]) for row in records], flush=True)


if __name__ == "__main__":
    main()
