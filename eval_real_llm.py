import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

NEEDLES = [
    ("Alpha", "719-AX"),
    ("Bravo", "482-BX"),
    ("Charlie", "905-CX"),
    ("Delta", "361-DX"),
    ("Echo", "844-EX"),
    ("Foxtrot", "297-FX"),
    ("Golf", "653-GX"),
    ("Hotel", "518-HX"),
]


def build_multi_needle_doc(tokenizer, target_tokens: int):
    filler = (
        "Quarterly infrastructure telemetry reports indicate nominal throughput across regional "
        "data centers, with standard power utilization effectiveness and routine maintenance schedules. "
    )
    filler_ids = tokenizer.encode(filler, add_special_tokens=False)
    needle_blocks = [
        tokenizer.encode(f"\nSECURITY RECORD: Project {name} authorization key is {code}.\n", add_special_tokens=False)
        for name, code in NEEDLES
    ]
    total_needle_len = sum(len(b) for b in needle_blocks)
    avail = max(512, target_tokens - total_needle_len - 64)
    repeats = (avail // len(filler_ids)) + 1
    body_ids = (filler_ids * repeats)[:avail]

    doc_ids = []
    last_idx = 0
    for i, n_ids in enumerate(needle_blocks):
        depth = 0.10 + 0.75 * (i / max(1, len(needle_blocks) - 1))
        ins_idx = int(len(body_ids) * depth)
        doc_ids.extend(body_ids[last_idx:ins_idx])
        doc_ids.extend(n_ids)
        last_idx = ins_idx
    doc_ids.extend(body_ids[last_idx:])
    return doc_ids


def select_indices_per_head(q_win: torch.Tensor, k_ctx: torch.Tensor, budget: int, method: str) -> torch.Tensor:
    H, _, D = q_win.shape
    N_ctx = k_ctx.shape[1]

    if method == "streaming":
        return torch.arange(N_ctx - budget, N_ctx, device=q_win.device).unsqueeze(0).expand(H, -1)

    scale = 1.0 / (D ** 0.5)
    logits = torch.matmul(q_win, k_ctx.transpose(-1, -2)) * scale

    if method == "h2o":
        probs = F.softmax(logits, dim=-1)
        scores = probs.sum(dim=1)
    elif method == "snapkv":
        probs = F.softmax(logits, dim=-1)
        pooled = probs.max(dim=1).values
        scores = F.avg_pool1d(pooled.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
    elif method == "kron_kirchhoff":
        c = F.softplus(-logits) + 1e-4
        g = 1.0 / (c * c)
        p = g / g.sum(dim=-1, keepdim=True)
        peak_p = p.max(dim=1).values
        scores = F.avg_pool1d(peak_p.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
    else:
        raise ValueError(f"Unknown method: {method}")

    topk_idx = torch.topk(scores, k=budget, dim=-1, largest=True).indices
    topk_idx, _ = torch.sort(topk_idx, dim=-1)
    return topk_idx
@torch.no_grad()
def evaluate_all_methods_fast(model, tokenizer, doc_ids, keep_ratio: float):
    device = next(model.parameters()).device
    methods = ["full", "streaming", "h2o", "snapkv", "kron_kirchhoff"]
    stats = {m: {"hits": 0, "kl": [], "cos": []} for m in methods}

    for q_idx, (name, code) in enumerate(NEEDLES):
        t_q = time.time()
        q_text = f"\nQuestion: What is the authorization key for Project {name}? Answer with the key only:"
        q_ids = tokenizer.encode(q_text, add_special_tokens=False)
        input_ids = torch.tensor([doc_ids + q_ids], dtype=torch.long, device=device)
        seq_len = input_ids.shape[1]
        q_len = len(q_ids)

        # Single prefill pass shared across all methods
        outputs = model(input_ids=input_ids, use_cache=True, output_attentions=False)
        past_kv = outputs.past_key_values
        full_last_logits = outputs.logits[:, -1, :].float()
        full_probs = F.softmax(full_last_logits, dim=-1)

        sink_len = 4
        win_len = max(16, q_len)
        middle_start = sink_len
        middle_end = seq_len - win_len
        middle_len = middle_end - middle_start
        budget = max(8, int(middle_len * keep_ratio))

        layer_queries = {}
        hooks = []
        for layer_idx, layer in enumerate(model.model.layers):
            def make_hook(idx):
                def hook_fn(module, args, kwargs):
                    hidden = args[0] if len(args) > 0 else kwargs["hidden_states"]
                    q = module.q_proj(hidden[:, -win_len:, :])
                    bsz, t_w, _ = q.shape
                    num_heads = model.config.num_attention_heads
                    head_dim = model.config.hidden_size // num_heads
                    q = q.view(bsz, t_w, num_heads, head_dim).transpose(1, 2)
                    num_kv_heads = model.config.num_key_value_heads
                    if num_heads != num_kv_heads:
                        group = num_heads // num_kv_heads
                        q = q.view(bsz, num_kv_heads, group, t_w, head_dim).mean(dim=2)
                    layer_queries[idx] = q[0]
                return hook_fn
            hooks.append(layer.self_attn.register_forward_pre_hook(make_hook(layer_idx), with_kwargs=True))

        _ = model(input_ids=input_ids, use_cache=False)
        for h in hooks:
            h.remove()

        for method in methods:
            if method == "full":
                stats[method]["kl"].append(0.0)
                stats[method]["cos"].append(1.0)
                next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated = [next_token.item()]
                cur_pos = torch.tensor([[seq_len]], device=device)
                cache_copy = DynamicCache()
                for l_idx in range(len(model.model.layers)):
                    kf = past_kv.key_cache[l_idx] if hasattr(past_kv, "key_cache") else past_kv.layers[l_idx].keys
                    vf = past_kv.value_cache[l_idx] if hasattr(past_kv, "value_cache") else past_kv.layers[l_idx].values
                    cache_copy.update(kf.clone(), vf.clone(), l_idx)
                for _ in range(9):
                    out = model(input_ids=next_token, past_key_values=cache_copy, position_ids=cur_pos, use_cache=True)
                    cache_copy = out.past_key_values
                    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    if next_token.item() == tokenizer.eos_token_id:
                        break
                    generated.append(next_token.item())
                    cur_pos = cur_pos + 1
                ans = tokenizer.decode(generated, skip_special_tokens=True).strip()
                if code in ans:
                    stats[method]["hits"] += 1
                continue

            compressed_cache = DynamicCache()
            for layer_idx in range(len(model.model.layers)):
                kf = past_kv.key_cache[layer_idx] if hasattr(past_kv, "key_cache") else past_kv.layers[layer_idx].keys
                vf = past_kv.value_cache[layer_idx] if hasattr(past_kv, "value_cache") else past_kv.layers[layer_idx].values

                k_sink, v_sink = kf[:, :, :sink_len, :], vf[:, :, :sink_len, :]
                k_mid, v_mid = kf[:, :, middle_start:middle_end, :], vf[:, :, middle_start:middle_end, :]
                k_win, v_win = kf[:, :, middle_end:, :], vf[:, :, middle_end:, :]

                q_win = layer_queries[layer_idx]
                idx = select_indices_per_head(q_win, k_mid[0], budget, method)
                idx_exp = idx.unsqueeze(0).unsqueeze(-1).expand(1, -1, -1, k_mid.shape[-1])

                k_sel = torch.gather(k_mid, dim=2, index=idx_exp)
                v_sel = torch.gather(v_mid, dim=2, index=idx_exp)

                k_new = torch.cat([k_sink, k_sel, k_win], dim=2)
                v_new = torch.cat([v_sink, v_sel, v_win], dim=2)
                compressed_cache.update(k_new, v_new, layer_idx)

            first_tok = input_ids[:, -1:]
            pos_last = torch.tensor([[seq_len - 1]], device=device)
            probe_out = model(input_ids=first_tok, past_key_values=compressed_cache, position_ids=pos_last, use_cache=False)
            comp_last_logits = probe_out.logits[:, -1, :].float()
            comp_log_probs = F.log_softmax(comp_last_logits, dim=-1)

            stats[method]["kl"].append(float(F.kl_div(comp_log_probs, full_probs, reduction="batchmean").item()))
            stats[method]["cos"].append(float(F.cosine_similarity(full_last_logits, comp_last_logits, dim=-1).item()))

            next_token = probe_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = [next_token.item()]
            cur_pos = torch.tensor([[seq_len]], device=device)

            for _ in range(9):
                out = model(input_ids=next_token, past_key_values=compressed_cache, position_ids=cur_pos, use_cache=True)
                compressed_cache = out.past_key_values
                next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                if next_token.item() == tokenizer.eos_token_id:
                    break
                generated.append(next_token.item())
                cur_pos = cur_pos + 1

            ans = tokenizer.decode(generated, skip_special_tokens=True).strip()
            if code in ans:
                stats[method]["hits"] += 1

        print(f"Needle {q_idx+1}/8 ({name}) done in {time.time()-t_q:.1f}s")

    return stats


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {MODEL_ID} on {device} ({dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
    model.eval()

    doc_ids = build_multi_needle_doc(tokenizer, target_tokens=8192)
    print(f"\n=== Multi-Needle LLM Evaluation: {len(doc_ids)} tokens | 8 Needles (10%-85% depth) | Target KV Budget: 2% ===")
    stats = evaluate_all_methods_fast(model, tokenizer, doc_ids, keep_ratio=0.02)

    print("-" * 96)
    print(f"{'Method':<22} | {'Hits':<7} | {'Accuracy':<10} | {'Mean KL Div (low)':<18} | {'Mean Logit CosSim'}")
    print("-" * 96)
    total = len(NEEDLES)
    for method in ["full", "streaming", "h2o", "snapkv", "kron_kirchhoff"]:
        hits = stats[method]["hits"]
        acc = 100.0 * hits / total
        mean_kl = sum(stats[method]["kl"]) / total
        mean_cos = sum(stats[method]["cos"]) / total
        print(f"{method:<22} | {hits}/{total:<5} | {acc:>8.1f}% | {mean_kl:>18.4f} | {mean_cos:>17.4f}")


if __name__ == "__main__":
    main()
