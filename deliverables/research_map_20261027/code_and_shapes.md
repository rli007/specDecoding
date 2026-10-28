# Code and tensor-shape atlas

These are exact excerpts from the source files present on October 27, 2026. The associated manifest records line ranges, whole-file hashes and excerpt hashes. They explain the current implementation; historical reproducibility requires each run’s recorded source snapshot. No code below was executed as an experiment.

Notation: B=request batch; N=physical verification rows including the root; k=chain guesses (N=k+1); C=live context; S=allocated cache slots; K=EAGLE frontier width; D=expansions; P=carry rows. See [the shape table](current_testbench.md#symbols-and-actual-shapes).

| Section | Related ledger entries |
| --- | --- |
| [Ordinary autoregression and chain SD](#chain) | [E01](experiment_ledger.md#e01), [E07](experiment_ledger.md#e07), [E16](experiment_ledger.md#e16), [E17](experiment_ledger.md#e17), [E23](experiment_ledger.md#e23), [E24](experiment_ledger.md#e24), [E25](experiment_ledger.md#e25) |
| [Medusa proposal heads and tree buffers](#medusa) | [E02](experiment_ledger.md#e02) |
| [Medusa head and target compiler costs](#medusa_cost) | [E04](experiment_ledger.md#e04), [E05](experiment_ledger.md#e05), [E06](experiment_ledger.md#e06) |
| [Official EAGLE and follow-up baselines](#eagle_legacy) | [E08](experiment_ledger.md#e08), [E09](experiment_ledger.md#e09) |
| [Historical draft breadth and fixed-k sweeps](#legacy_sweep) | [E12](experiment_ledger.md#e12), [E13](experiment_ledger.md#e13), [E14](experiment_ledger.md#e14), [E15](experiment_ledger.md#e15), [E22](experiment_ledger.md#e22) |
| [Conventional tree SD and explicit masks](#tree) | [E18](experiment_ledger.md#e18) |
| [Adaptive stopping policies](#stopping) | [E20](experiment_ledger.md#e20) |
| [EAGLE-3 carry, frontier, oracle replay and quantization](#eagle) | [E21](experiment_ledger.md#e21) |
| [Export, quantize, tile, schedule and extrapolate](#compiler) | [E03](experiment_ledger.md#e03), [E10](experiment_ledger.md#e10), [E11](experiment_ledger.md#e11), [E19](experiment_ledger.md#e19), [E31](experiment_ledger.md#e31), [E48](experiment_ledger.md#e48), [E49](experiment_ledger.md#e49) |
| [Controlled September 29 overrides and provenance](#controlled) | [E36](experiment_ledger.md#e36), [E37](experiment_ledger.md#e37) |
| [Token-axis scale coupling and boundary replay](#scale) | [E26](experiment_ledger.md#e26), [E27](experiment_ledger.md#e27) |
| [Per-layer activation repair and saved precision pairs](#layer_precision) | [E28](experiment_ledger.md#e28), [E29](experiment_ledger.md#e29) |
| [Ideal dense-weight roofline](#roofline) | [E30](experiment_ledger.md#e30) |
| [Canonical scale-state sharing across tree branches](#scale_state) | [E32](experiment_ledger.md#e32) |
| [Precision diversity and persistent cache effects](#precision_memory) | [E33](experiment_ledger.md#e33), [E34](experiment_ledger.md#e34) |
| [Commit-time refinement rollouts](#refinement) | [E35](experiment_ledger.md#e35) |
| [Existing GEMV detection and systolic weight-reuse timing](#dispatch) | [E38](experiment_ledger.md#e38) |
| [Lookup augmentation, deeper search and reserved spines](#spare) | [E39](experiment_ledger.md#e39), [E40](experiment_ledger.md#e40) |
| [Shared-backbone forecast rows and Jacobi](#shared) | [E41](experiment_ledger.md#e41), [E42](experiment_ledger.md#e42) |
| [Endpoint grids and shared-target future-feature banks](#future) | [E43](experiment_ledger.md#e43), [E44](experiment_ledger.md#e44) |
| [Saved-trace acceptance and branch audits](#audit) | [E45](experiment_ledger.md#e45), [E46](experiment_ledger.md#e46), [E47](experiment_ledger.md#e47) |
| [HLS matrix-vector datapath and existing weight reuse](#hardware) | Proposed X05–X06; hardware reading |

<a id="chain"></a>
## Ordinary autoregression and chain SD

Input IDs have shape [B,C]; a verification call consumes [B,k+1] = pending root plus k guesses. Its logits are [B,k+1,V]. Acceptance compares the contiguous prefix, not the count of arbitrary matching positions. The legacy numerical runner rebuilds the committed prefix cache; its GPU wall time is therefore not the incremental deployment model. Later replay records k−1 serial draft calls and one-/two-row catch-up explicitly.

**Pending root and verification block.** [stripped_down_llama_assisted_decoder.py:279](/Users/rli7/Desktop/specDecoding/decoders/stripped_down_llama_assisted_decoder.py:279)

```python
    # the same semantics by rebuilding the prefix cache up to the token before
    # the verification block.
    prefix_ids = generated[:, :-1]
    verify_ids = torch.cat([generated[:, -1:], draft_tokens], dim=-1)

    past_key_values = None
    if prefix_ids.shape[-1] > 0:
        _, past_key_values = model_forward(target_model, prefix_ids, past_key_values=None)

    logits, _ = model_forward(target_model, verify_ids, past_key_values=past_key_values)

    selected_tokens: list[torch.Tensor] = []
    processed_logits: list[torch.Tensor] = []
    for index in range(logits.shape[1]):
        decision_logits = logits[:, index : index + 1, :]
        current_length = generated.shape[-1] + index
```

**Residual-boundary budget.** [standard_sd_search.py:32](/Users/rli7/Desktop/specDecoding/tools/standard_sd_search.py:32)

```python
def cap_budget(requested, prefix_length, remaining, residual=128):
    """Target verify inputs are [pending last committed token, k guesses].

    Only the pending committed token may finish a residual chunk. Unverified
    guesses must not trigger an irreversible fold. Thus two normal steps can
    be required around a chunk boundary; accepted tokens are never discarded.
    """
    cap = max(0, remaining - 1)
    if residual:
        slots = residual - ((prefix_length - 1) % residual)
        cap = min(cap, max(0, slots - 2))
    return min(int(requested), cap)
```

**Accepted tokens and physical call accounting.** [standard_sd_search.py:74](/Users/rli7/Desktop/specDecoding/tools/standard_sd_search.py:74)

```python
        proposed = choose_budget(policy, record["draft_confidence"][offset], state)
        k = cap_budget(proposed, prefix, len(target) - offset, residual)
        accepted = 0
        while accepted < k and predictions[offset + accepted] == target[offset + accepted]:
            accepted += 1
        appended = accepted + 1
        final = offset + appended >= len(target)
        # Draft first token comes from carried logits. Generate the remaining
        # k-1 guesses, then process correction, or last guess + bonus, to carry
        # logits into the next step. Initial prompt prefill is excluded.
        decode_calls = max(0, k - 1)
        catchup_width = 0 if final else (2 if k and accepted == k else 1)
        # A two-token catch-up crossing a fold boundary must run sequentially.
        sequential_catchup = bool(
            catchup_width == 2 and record.get("draft_residual_length")
            and (prefix + accepted - 1) % record["draft_residual_length"]
            == record["draft_residual_length"] - 1
        )
        rows.append({
            "offset": offset, "prefix_length": prefix, "requested": proposed,
            "k": k, "accepted": accepted, "appended": appended,
            "target_positions": k + 1, "draft_decode_calls": decode_calls,
            "draft_catchup_width": catchup_width,
            "sequential_catchup": sequential_catchup,
        })
        update_state(policy, state, k, accepted)
        offset += appended
    return rows
```

<a id="medusa"></a>
## Medusa proposal heads and tree buffers

The tree contains one root plus the chosen paths. The Boolean tree attention buffer is [N,N]; runtime attention also includes the committed prefix. Logical positions follow depth, while retrieval indexes select root-to-leaf paths. Five Medusa heads transform target hidden state into five vocabulary predictions; choosing a larger tree does not necessarily mean recomputing every head on every verified row.

**Tree length and ancestor visibility.** [medusa_speculative_decoder.py:493](/Users/rli7/Desktop/specDecoding/decoders/medusa_speculative_decoder.py:493)

```python
    sorted_choices = _validate_tree_choices(medusa_choices, top_k)
    tree_len = len(sorted_choices) + 1

    depth_counts: list[int] = []
    for path in sorted_choices:
        depth = len(path)
        while len(depth_counts) < depth:
            depth_counts.append(0)
        depth_counts[depth - 1] += 1

    attention_mask = torch.eye(tree_len, dtype=torch.bool)
    attention_mask[:, 0] = True
    start = 0
    for depth, count in enumerate(depth_counts, start=1):
        for offset in range(count):
            path = sorted_choices[start + offset]
            ancestor_indices = [sorted_choices.index(path[:prefix_len]) + 1 for prefix_len in range(1, depth)]
            if ancestor_indices:
                attention_mask[start + offset + 1, ancestor_indices] = True
        start += count
```

**Candidate construction from head logits.** [medusa_speculative_decoder.py:863](/Users/rli7/Desktop/specDecoding/decoders/medusa_speculative_decoder.py:863)

```python
def generate_medusa_candidates(
    target_logits: torch.Tensor,
    medusa_logits: torch.Tensor,
    buffers: MedusaBuffers,
    acceptance_mode: AcceptanceMode = "greedy",
    temperature: float = 0.0,
    posterior_threshold: float = 0.09,
    posterior_alpha: float = 0.3,
    top_p: float = 0.8,
) -> MedusaCandidates:
    """Use target next-token logits and Medusa top-k heads to build paths."""
    if target_logits.shape[0] != 1:
        raise ValueError("This traceable Medusa decoder currently supports batch size 1.")

    num_heads = medusa_logits.shape[0]
    max_depth = int(buffers.position_ids.max().item())
    if max_depth > num_heads:
        raise ValueError(f"Medusa choices require depth {max_depth}, but only {num_heads} heads were provided.")

    top_k = min(buffers.top_k, medusa_logits.shape[-1])
    if top_k != buffers.top_k:
```

<a id="medusa_cost"></a>
## Medusa head and target compiler costs

The P=1 head probe explicitly uses [1,1,H]. This differs from charging heads on [1,N,H]. A target verification graph uses N physical token rows; the independent head schedule is added once according to the actual proposal protocol. The full-model baseline and partial sweeps are distinguished in the ledger.

**Fixed P=1 proposal-head graph.** [run_voyager_medusa_p1_latency.py:290](/Users/rli7/Desktop/specDecoding/tools/run_voyager_medusa_p1_latency.py:290)

```python
def compile_heads_p1(voyager_bench, heads: MedusaHeadStack, config):
    """Compile all prediction heads once on a [1,1,H] BF16 input."""
    hidden_size = heads.heads[0][0].linear.in_features
    example_args = (torch.randn(1, 1, hidden_size, dtype=torch.bfloat16),)
    graph = voyager_bench.export_model(heads, example_args)
    quantizer = voyager_bench.build_quantizer(config)
    graph = voyager_bench.prepare_pt2e(graph, quantizer, example_args)
    for _ in range(2):
        graph(*example_args)
    voyager_bench.convert_pt2e(graph, None)
    voyager_bench.transform(
        graph,
        example_args,
        patterns=voyager_bench.FUSION_PIPELINE,
        config=config.acc_config,
        layout_policy="systolic",
```

**Checkpoint head construction.** [voyager_milestone3_medusa_heads.py:118](/Users/rli7/Desktop/specDecoding/tools/voyager_milestone3_medusa_heads.py:118)

```python
def load_heads(args: argparse.Namespace, dtype: torch.dtype) -> MedusaHeadStack:
    heads = MedusaHeadStack(
        hidden_size=args.hidden_size,
        vocab_size=args.vocab_size,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
    )
    if not args.random_weights:
        checkpoint_path = _resolve_medusa_head_file(args.heads_path)
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        missing, unexpected = _load_state_dict_best_effort(heads, state_dict)
        if missing or unexpected:
            print(f"non-strict head load: missing={len(missing)} unexpected={len(unexpected)}")
    return heads.to(dtype=dtype).eval()
```

<a id="eagle_legacy"></a>
## Official EAGLE and follow-up baselines

Official numerical traces supply accepted tokens and call shapes. The drafter graph is separate from the target: its carry rows represent committed features, and frontier rows represent siblings. A verification tree is not the same as the number of serial drafter invocations. Summarizers join those traces with separate target/drafter schedules; they are not GPU timing measurements.

**Official decoding entry.** [run_official_eagle_mtbench.py:99](/Users/rli7/Desktop/specDecoding/tools/run_official_eagle_mtbench.py:99)

```python
def official_eagle_generate(
    model,
    tokenizer,
    variant: str,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> tuple[torch.Tensor, list[int], float]:
    prompt_length = int(input_ids.shape[-1])
    previous_length = prompt_length
    counted_length = prompt_length
    appended_widths: list[int] = []
    final_ids = input_ids
    started = time.perf_counter()

    kwargs: dict[str, Any] = {"temperature": 0.0}
    if variant == "eagle1":
        kwargs["max_steps"] = max_new_tokens
    else:
        kwargs.update(
            max_new_tokens=max_new_tokens,
```

**Recovering acceptance/call counts.** [summarize_voyager_eagle1.py:130](/Users/rli7/Desktop/specDecoding/tools/summarize_voyager_eagle1.py:130)

```python
def aggregate_eagle_trace(path: Path) -> dict[str, Any]:
    turns = read_jsonl(path)
    steps = [step for turn in turns for step in turn["trace"]]
    if not steps:
        raise ValueError(f"No EAGLE steps found in {path}")

    frontier_sequences = Counter(
        tuple(int(width) for width in step["draft_forward_positions"][1:])
        for step in steps
    )
    if len(frontier_sequences) != 1:
        raise ValueError(f"Expected one static frontier sequence, found {frontier_sequences}")
    frontier_widths = list(next(iter(frontier_sequences)))

    # A carry update is needed before the next step, not after the final step
    # of a turn.  Its width equals the number of feature/token pairs appended
    # by the preceding step.
    carry_widths = [
        int(step["tokens_per_step"])
        for turn in turns
```

**Adapter forward and projected output rows.** [voyager_eagle3_drafter_sweep.py:88](/Users/rli7/Desktop/specDecoding/tools/voyager_eagle3_drafter_sweep.py:88)

```python
    def forward(
        self,
        input_embeds,
        hidden_states,
        attention_mask,
        position_embeddings,
        past_key_values,
        cache_position,
    ):
        residual = hidden_states
        attention_input = torch.cat(
            (self.input_norm(input_embeds), self.hidden_norm(hidden_states)), dim=-1
        )
        hidden_states = self.self_attn(
            attention_input,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            past_key_values=past_key_values,
            cache_position=cache_position,
        )[0]
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + hidden_states
```

<a id="legacy_sweep"></a>
## Historical draft breadth and fixed-k sweeps

Each answer trace contains a sequence of rounds with a requested k and actual committed count. Costs are functions of the verification row count N and the draft graph shape, with interpolation for uncompiled widths. A one-/two-layer affine estimate separates layer work from the final norm/head. Model vocabulary and GQA differences remain part of the shape.

**Affine layers and draft cost.** [summarize_llama2_draft_sweep.py:58](/Users/rli7/Desktop/specDecoding/tools/summarize_llama2_draft_sweep.py:58)

```python
def affine_ms(l1_path: Path, l2_path: Path, layers: int, width: int = 1) -> float:
    def lookup(path: Path) -> float:
        matches = [row for row in rows(path) if int(row["size"]) == width]
        if len(matches) != 1:
            raise ValueError(f"Expected one N={width} row in {path}")
        return float(matches[0]["ms"])

    l1, l2 = lookup(l1_path), lookup(l2_path)
    return l1 + (layers - 1) * (l2 - l1)


def draft_costs() -> dict[str, dict[str, float]]:
    costs: dict[str, dict[str, float]] = {}
    for key, draft in DRAFTS.items():
        costs[key] = {}
        for precision in PRECISIONS:
            base = OUT / key / precision
            costs[key][precision] = affine_ms(
                base / "L1" / "decode_sweep.csv",
                base / "L2" / "decode_sweep.csv",
                int(draft["layers"]),
            )
    return costs
```

**Reading the observed rounds.** [summarize_qwama_k_sweep.py:54](/Users/rli7/Desktop/specDecoding/tools/summarize_qwama_k_sweep.py:54)

```python
def acceptance(log_root: Path, question_set: str, k: int) -> dict[str, Any]:
    folder = log_root / f"qwama_llama31_8b_{question_set}_k{k}"
    steps_path = folder / "answers.steps.csv"
    components_path = folder / "answers.components.csv"
    config_path = folder / "answers.run_config.json"
    steps = read_csv(steps_path)
    components = read_csv(components_path)
    config = json.loads(config_path.read_text())["args"]
    if config["target_model"] != TARGET or config["assistant_model"] != DRAFT:
        raise ValueError(f"model mismatch in {config_path}")
    if config["mode"] != "greedy" or config["assistant_schedule"] != "constant":
        raise ValueError(f"non-greedy or non-constant source in {config_path}")
    if int(config["num_assistant_tokens"]) != k:
        raise ValueError(f"K mismatch in {config_path}")

    width_histogram = Counter(int(row["draft_calls"]) + 1 for row in steps)
    component_histogram = Counter(
        int(row["input_positions"])
        for row in components
        if row["component"] == "target_verify"
    )
    if width_histogram != component_histogram:
        raise ValueError(f"target width mismatch for {question_set}/K={k}")
```

<a id="tree"></a>
## Conventional tree SD and explicit masks

Paths are tuples of child ranks, not token IDs. The replay follows the observed target-rank sequence until the required path is absent. Runtime tensors include input_ids[1,N], position_ids[1,N], cache_position[N] and mask[1,1,N,S]. Cache slots are contiguous physical storage, but rotary positions use logical depth; conflating them changes semantics.

**Nodes, depth and frontier widths.** [standard_sd_tree_search.py:101](/Users/rli7/Desktop/specDecoding/tools/standard_sd_tree_search.py:101)

```python
def shape_info(paths):
    available = set(paths)
    internal = {p[:-1] for p in paths if len(p) > 1}
    frontiers = Counter(len(p) for p in internal)
    branching = Counter(p[:-1] for p in paths)
    return {"nodes": len(paths), "depth": max(map(len, paths), default=0),
            "internal": internal, "frontier_widths": tuple(frontiers[d] for d in sorted(frontiers)),
            "branching_parents": sum(width > 1 for width in branching.values()), "available": available}

```

**Contiguous accepted path.** [standard_sd_tree_search.py:130](/Users/rli7/Desktop/specDecoding/tools/standard_sd_tree_search.py:130)

```python
        info = info_cache[active]
        path = ()
        accepted = 0
        while offset + accepted < len(record["target_tokens"]):
            candidate = path + (record["target_ranks"][offset + accepted],)
            if candidate not in info["available"]:
                break
            path = candidate
            accepted += 1
        final = offset + accepted + 1 == len(record["target_tokens"])
        # A selected leaf was proposed but not forwarded. Process it with the
        # correction/bonus; selected internal nodes already have draft cache.
        catchup = 0 if final else (2 if path and path not in info["internal"] else 1)
        sequential = catchup == 2 and (prefix + accepted - 1) % 128 == 127
        draft_committed = accepted - int(bool(path) and path not in info["internal"])
```

**Logical positions and physical cache mask.** [profile_standard_sd_tree_cost.py:49](/Users/rli7/Desktop/specDecoding/tools/profile_standard_sd_tree_cost.py:49)

```python
            parents=[]
            for i in range(tokens):
                parents.append(-1 if i==0 or own.tree_layout=='frontier' else
                               i-1 if own.tree_layout=='chain' else 0 if own.tree_layout=='star' else (i-1)//2)
            depth=[]
            mask=torch.full((1,1,tokens,width),torch.finfo(model.dtype).min,dtype=model.dtype)
            mask[...,:prefix]=0
            for i,parent in enumerate(parents):
                depth.append(0 if parent<0 else depth[parent]+1)
                j=i
                while j>=0:
                    mask[:,:,i,prefix+j]=0
                    j=parents[j]
            kwargs={**example,'position_ids':torch.tensor([[prefix+d for d in depth]]),'attention_mask':mask}
            with _disable_aten_to_metadata_assertions():
                graph=torch.export.export(wrapper,args=(),kwargs=kwargs,strict=True).module()
            split_kv_cache(graph,length,prefix)
            return graph,(),kwargs
```

<a id="stopping"></a>
## Adaptive stopping policies

Stopping decides how many serial draft calls to make from confidence, margin or related statistics. It changes k, thus target rows k+1 and catch-up work. Off-path model evaluations populate the research dataset; they must not be charged as if all occurred in an online decoder. Conversely, the online selector must be charged rather than treated as free.

**Stop predicate.** [standard_sd_stopping.py:39](/Users/rli7/Desktop/specDecoding/tools/standard_sd_stopping.py:39)

```python
def should_stop(rule, threshold, stats, calibration=None):
    """Only reads statistics of already proposed draft tokens."""
    if rule == 'confidence':
        return min(s['confidence'] for s in stats) < threshold
    if rule == 'margin':
        return min(s['margin'] for s in stats) < threshold
    if rule == 'calibrated':
        survival = 1.
        for s in stats:
            survival *= calibration[min(9, int(10*s['confidence']))]
        return survival < threshold
    if rule == 'fixed':
        return False
    raise ValueError(rule)
```

**Round construction from the chosen horizon.** [standard_sd_stopping.py:55](/Users/rli7/Desktop/specDecoding/tools/standard_sd_stopping.py:55)

```python
def simulate(record, policy, calibration=None):
    offset, rows = 0, []
    targets = record['target_tokens']
    while offset < len(targets):
        prefix = len(record['prompt_ids']) + offset
        limit = cap_budget(policy['max_k'], prefix, len(targets)-offset,
                           record.get('target_residual_length', 128))
        checkpoints = policy['checkpoints']
        limit = max([0]+[k for k in checkpoints if k <= limit])
        stats, decisions = [], 0
        for stat in branch_statistics(record, offset, limit):
            stats.append(stat)
            if len(stats) in checkpoints:
                decisions += 1
                if should_stop(policy['rule'], policy['threshold'], stats, calibration):
                    break
        k = len(stats)
        accepted = 0
        # Verification is deliberately after the proposal decision.
        for stat, target in zip(stats, targets[offset:]):
            if stat['token'] != target:
                break
```

<a id="eagle"></a>
## EAGLE-3 carry, frontier, oracle replay and quantization

Carry features have [1,P,12288] and project to4096; embeddings have [1,P,4096]. Frontier features are [1,K,4096]. Carry's head emits only the last row, while frontier logits are [1,K,32000]. The saved oracle passes sequential target features/tokens to proposal generation, then scores paths; it does not execute quantized target tree verification. D expansions cost D frontier calls, with D·K neural rows and K+D·K² candidate scores.

**Adapter tensors, output pruning and sibling masks.** [profile_eagle3_cost.py:79](/Users/rli7/Desktop/specDecoding/tools/profile_eagle3_cost.py:79)

```python
        def forward(self,embeddings,features,attention_mask,position_ids,cache_position):
            for c in self.cache.layers:
                c.cumulative_length.copy_(cache_position[0])
            hidden=self.fc(features) if own.mode=='carry' else features
            hidden=self.layer(embeddings,hidden,attention_mask,self.rotary(embeddings,position_ids),self.cache,cache_position)
            logits=self.head(self.norm(hidden[:,-1:] if own.mode=='carry' else hidden))
            return torch.log_softmax(logits,dim=-1) if own.include_logsoftmax else logits

    step=Step().eval()
    embeddings=torch.randn(1,n,4096,dtype=torch.bfloat16)
    features=torch.randn(1,n,12288 if own.mode=='carry' else 4096,dtype=torch.bfloat16)
    mask=torch.full((1,1,n,2048),torch.finfo(torch.bfloat16).min,dtype=torch.bfloat16)
    mask[...,:prefix]=0
    for i in range(n):
        mask[:,:,i,prefix:(prefix+i+1) if own.mode=='carry' else prefix]=0
        mask[:,:,i,prefix+i]=0
    positions=(torch.arange(prefix,prefix+n) if own.mode=='carry' else torch.full((n,),prefix))[None]
    example=(embeddings,features,mask,positions,torch.arange(prefix,prefix+n))
    graph=export_model(step,example)
    remove_softmax_dtype_cast(graph)
```

**Explicit oracle contract.** [eagle3_search.py:196](/Users/rli7/Desktop/specDecoding/tools/eagle3_search.py:196)

```python
def generate_from_reference(model, prompt, tokens, all_features, config, verify_bound=0):
    """Run every actual EAGLE draft branch against a fixed target oracle.

    Both target tokens and the multi-layer features are from sequential target
    execution. This isolates proposal efficiency; it does not validate batched
    quantized target verification or give GPU end-to-end throughput.
    """
    import torch
    model.ea_layer.reset_kv()
    device = prompt.device
    prefix = prompt.shape[1]
    all_ids = torch.cat((prompt,torch.tensor([tokens],device=device)),dim=1)
    features = all_features[:,:prefix].to(device)
    offset, recent, rows = 0, 4.0, []
    started = time.perf_counter()
    while offset < len(tokens):
        chosen = choose_config(config,recent)
        set_config(model,chosen)
        carry = features.shape[1]
        saved_kv = model.ea_layer.stable_kv
        draft,retrieve,mask,positions = model.ea_layer.topK_genrate(
            features,all_ids[:,:prefix+offset+1],model.base_model.lm_head,None)
        actual_depth = model.ea_layer._search_expansions
```

**Block-64 fake quantization.** [eagle3_quantization.py:22](/Users/rli7/Desktop/specDecoding/tools/eagle3_quantization.py:22)

```python
def quantize_last(x, table, scale_table):
    width = x.shape[-1]
    padded = F.pad(x, (0, (-width) % 64))
    blocks = padded.reshape(*x.shape[:-1], -1, 64)
    scale = lookup(blocks.abs().amax(-1, keepdim=True) / 31.0, scale_table)
    scale = torch.where(scale > 0, scale, 1.0)
    result = lookup(blocks / scale, table) * scale
    return result.reshape(*x.shape[:-1], -1)[..., :width]
```

**Attention operand axes.** [eagle3_quantization.py:63](/Users/rli7/Desktop/specDecoding/tools/eagle3_quantization.py:63)

```python
class AttentionTorch:
    """Override only the two matmuls in one attention forward's globals."""
    def __init__(self, quantizer):
        self.quantizer = quantizer

    def __getattr__(self, name):
        return getattr(torch, name)

    def matmul(self, a, b):
        return torch.matmul(self.quantizer(a, axis=-1), self.quantizer(b, axis=-2))
```

<a id="compiler"></a>
## Export, quantize, tile, schedule and extrapolate

Export inputs describe one probe layer plus model output work; ShapeProp records concrete tensor shapes. Bufferization and tiling depend on both those shapes and the hardware config. A summary's latency_ms is the compiled probe, while extrapolated_full_model_ms adds repeated decoder-layer span. A seeded random-weight probe tests a shape/cost path, not quality or real acceptance.

**Graph-to-schedule pipeline.** [profile_standard_sd_cost.py:95](/Users/rli7/Desktop/specDecoding/tools/profile_standard_sd_cost.py:95)

```python
    # The profiler supplies synthetic calibration IDs; no tokenizer files are
    # required or used to interpret acceptance tokens.
    tokenizer = SimpleNamespace(vocab_size=model.config.vocab_size)
    ta = llama.get_transform_args(args, test.VECTOR_PIPELINE)
    ca = llama.get_compile_args(args)
    graph, ea, ek = llama.build_decode(model, tokenizer, args, ta["config"], own.tokens)
    common.rewrite_for_compiler(graph, model, own.tokens)
    quantizer = common.build_quantizer(own.qconfig, True, own.kivi)
    if own.kivi:
        annotate_kivi_cache(graph)
    kv = llama.kv_cache_state(graph)
    graph = prepare_pt2e(graph, quantizer, ea, ek)
    for _ in range(2):
        llama.restore_kv_cache(graph, kv)
        graph(*ea, **ek)
    llama.restore_kv_cache(graph, kv)
    convert_pt2e(graph)
    transform(graph, ea, ek, **ta)
    config = ca["config"]
    flat, _ = tree_flatten((ea, ek))
    ShapeProp(graph).propagate(*map(fake_like, flat))
    tolerance = ca["runtime_tolerance"]
    tiler = build_interstellar_tiler(config, runtime_tolerance=DEFAULT_RUNTIME_TOLERANCE if tolerance is None else tolerance)
    bufferize_graph(graph, pipelined=config.double_buffered_l2, tiler=tiler)
    memory = plan_memory(graph, config)
    result = report(graph, config, output_dir=str(own.output), basename=f"N{own.tokens}")
```

**Probe span versus extrapolated full model.** [profile_standard_sd_cost.py:121](/Users/rli7/Desktop/specDecoding/tools/profile_standard_sd_cost.py:121)

```python
    records = [r for r in result.records if any(f"layers_{i}_" in r.node_name + r.kernel for i in range(own.layers))]
    if not records:
        raise RuntimeError("No decoder-layer records")
    layer_cycles = max(r.end for r in records) - min(r.start for r in records)
    rest_cycles = result.total_latency - layer_cycles
    ms = lambda cycles: cycles / (config.frequency * 1e6)
    payload = {
        "status": "complete", "model": own.model, "tokens": own.tokens,
        "qconfig": own.qconfig, "kivi": own.kivi, "norm_softmax": "bf16",
        "context": own.context, "cache_slots": 2048,
        "voyager_commit": "67a0e907f02c8af29ec4061187e786fb89b97d23",
        "hardware": vars(config), "latency_ms": ms(result.total_latency),
        "decoder_layer_ms": ms(layer_cycles), "rest_ms": ms(rest_cycles),
        "probe_layers": own.layers, "extrapolated_layers": full_layers,
        "weights": "seeded random, architecture matched" if own.random_weights else "checkpoint",
        "extrapolated_full_model_ms": ms(rest_cycles + full_layers / own.layers * layer_cycles),
        "extrapolation": "Rest plus full/probe layer-count times decoder-block span",
        "dram_read_bytes": result.dram_read_bytes, "dram_write_bytes": result.dram_write_bytes,
        "dram_kv_bytes": result.dram_kv_bytes, "scratchpad_bytes": memory.scratchpad_bytes,
        "elapsed_seconds": time.monotonic() - start,
    }
```

<a id="controlled"></a>
## Controlled September 29 overrides and provenance

The wrapper overrides parser hardware settings and captures per-kernel schedule records. This is why the same base profiler filename can produce a different hardware configuration. Compiler identity is verified against source blobs; a parent repository Git hash would not identify a copied compiler. Use each saved summary and campaign, not present defaults.

**Compiler snapshot identity.** [run_profile.py:32](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/run_profile.py:32)

```python
def compiler_identity():
    # The snapshot has no .git: running rev-parse inside it returns the parent
    # research project's commit. Verify its contents against the real checkout.
    repository = Path('/Users/rli7/Desktop/voyager/voyager-compiler')
    revision = '67a0e907f02c8af29ec4061187e786fb89b97d23'
    entries = subprocess.check_output(['git', '-C', str(repository), 'ls-tree', '-r', revision], text=True)
    count = 0
    for entry in entries.splitlines():
        info, relative = entry.split('\t', 1)
        mode, kind, expected = info.split()
        if kind != 'blob':
            continue
        data = (COMPILER / relative).read_bytes()
        actual = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if actual != expected:
            raise RuntimeError(f'Compiler snapshot differs from {revision}: {relative}')
        count += 1
    return {'commit': revision, 'identity_method': 'all tracked file contents verified against git blobs',
            'verified_files': count, 'snapshot': str(COMPILER)}
```

**Hardware and KIVI overrides.** [run_profile.py:77](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/run_profile.py:77)

```python
    def parser_factory(test):
        parser = orig_parser(test)
        orig_parse = parser.parse_args
        def parse(argv=None, namespace=None):
            result = orig_parse(argv, namespace)
            for key, value in dict(pe_array_size=tuple(map(int, args.array.split(','))),
                    frequency=1.0, dram_bandwidth=args.bandwidth, dram_access_latency=100.0,
                    scratchpad_size=2097152, num_banks=16, bank_width=128,
                    double_buffered_l2=True, vector_unit_width=args.vector_width,
                    input_buffer_size=512, weight_buffer_size=1152, accum_buffer_size=512,
                    double_buffered_accum_buffer=True).items():
                setattr(result, key, value)
            return result
        parser.parse_args = parse
        return parser
    tree.cost._test_codegen_parser = parser_factory
    orig_quantizer = tree.cost.common.build_quantizer
    tree.cost.common.build_quantizer = lambda qconfig, decode, kivi: orig_quantizer(qconfig, False, False)
    tree.split_kv_cache = lambda *a, **kw: None

    original_report = tree.cost.report
    def capture(graph, config, **kw):
        result = original_report(graph, config, **kw)
        rows = kernel_rows(result)
```

<a id="scale"></a>
## Token-axis scale coupling and boundary replay

The primitive test appends untrusted sibling rows before quantization, then masks them in attention. If scales group across tokens, masked rows can change the encoding of committed rows. A token-local or canonical-branch representation avoids a particular coupling but must define its own numerical contract. Boundary removal replays an ideal policy; it does not implement a complete transactional cache.

**Constructing scale-isolation cases.** [research_sd_quant_hardware.py:102](/Users/rli7/Desktop/specDecoding/tools/research_sd_quant_hardware.py:102)

```python
def scale_isolation_experiment():
    path=ROOT/'voyager_out/eagle3_search_20260907/quantization_maps.json'
    SOURCES[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    quant=Quantizer(path,'cpu')
    torch.manual_seed(2309)
    torch.set_num_threads(2)
    cases=[]
    for length in [1,31,63,64,65,127,128,129]:
        for magnitude in [1.,4.,16.,1000.]:
            for seed in range(8):
                prefix=torch.randn(1,1,length,16,dtype=torch.bfloat16)
                siblings=torch.randn(1,1,8,16,dtype=torch.bfloat16)*magnitude
                original=quant(prefix,axis=-2)
                unsafe=quant(torch.cat([prefix,siblings],dim=-2),axis=-2)[...,:length,:]
                # Token-local groups are independent of physical packing.
                token_local=quant(prefix,axis=-1)
                safe=quant(torch.cat([prefix,siblings],dim=-2),axis=-1)[...,:length,:]
                assert torch.equal(token_local,safe)
                weights=torch.softmax(torch.randn(length),0).to(torch.bfloat16)
                out0=(weights[:,None]*original[0,0]).sum(0)
                out1=(weights[:,None]*unsafe[0,0]).sum(0)
```

**Boundary counterfactual from saved records.** [research_sd_quant_hardware.py:45](/Users/rli7/Desktop/specDecoding/tools/research_sd_quant_hardware.py:45)

```python
def boundary_experiment():
    result = []
    for name in ['jack160','amd135','qwama','llama1b']:
        records, costs = pair_data(name)
        train = [r for r in records if r['question_id'] <= 83]
        held = [r for r in records if r['question_id'] > 83]
        k = max(range(1,33), key=lambda k: evaluate(train, fixed(k), costs)['tokens_per_second'])
        for split, rows in [('train',train),('heldout',held)]:
            baseline = evaluate(rows, fixed(k), costs)
            # Keep draft fold/catch-up costs. Only target proposal cap is removed.
            ideal_rows = [{**r, 'target_residual_length': 0} for r in rows]
            ideal = evaluate(ideal_rows, fixed(k), costs)
            capped = zero = crossing = 0
            for r in rows:
                for s in simulate_turn(r, fixed(k)):
                    if s['k'] < min(k,len(r['target_tokens'])-s['offset']-1):
                        capped += 1
                        zero += int(s['k']==0)
            for r in ideal_rows:
                for s in simulate_turn(r, fixed(k)):
```

<a id="layer_precision"></a>
## Per-layer activation repair and saved precision pairs

The CPU study feeds full prompt plus64 target tokens (teacher forcing), producing64 vocabulary logits per prompt. W4 weights are fixed after the FP32 control; a pre-hook quantizes each linear input to A4 or A8. The head stays A8, and one decoder layer at a time is repaired. The quantizer uses symmetric integers and block32 power-of-two scales, not NVFP4. Precision-pair replay is a separate study using saved native-path agreement.

**Diagnostic block32 quantizer.** [research_layer_precision_probe.py:22](/Users/rli7/Desktop/specDecoding/tools/research_layer_precision_probe.py:22)

```python
def quant(x, bits, block=32):
    """Symmetric integers, per-block upward-rounded power-of-two scale."""
    n = x.shape[-1]
    z = torch.nn.functional.pad(x, (0, (-n) % block))
    z = z.reshape(*x.shape[:-1], -1, block)
    limit = 2 ** (bits - 1) - 1
    raw = z.abs().amax(-1, keepdim=True) / limit
    scale = torch.pow(2., torch.ceil(torch.log2(raw.clamp_min(1e-30))))
    y = (z / scale).round().clamp(-limit, limit) * scale
    return y.reshape(*x.shape[:-1], -1)[..., :n]
```

**Layer hooks and teacher-forced shape.** [research_layer_precision_probe.py:54](/Users/rli7/Desktop/specDecoding/tools/research_layer_precision_probe.py:54)

```python
    hooks = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        layer = int(name.split('.')[2]) if name.startswith('model.layers.') else -1
        def hook(_, inputs, layer=layer):
            if state['mode'] == 'fp32':
                return inputs
            bits = 8 if state['mode'] == 'a8' or layer == -1 or layer == state['repair'] else 4
            return (quant(inputs[0], bits),) + inputs[1:]
        hooks.append(module.register_forward_pre_hook(hook))
    outputs = {}
    modes = ['fp32', 'a8', 'a4'] + [f'repair_{i}' for i in range(12)]
    with torch.inference_mode():
        for mode in modes:
            if mode == 'a8':
                for module in model.modules():
                    if isinstance(module, torch.nn.Linear):
                        module.weight.copy_(quant(module.weight, 4))
            state.update(mode=mode, repair=int(mode.split('_')[1]) if mode.startswith('repair') else -1)
            rows = []
            for r, split in records:
                target = r['target_tokens'][:args.tokens]
                ids = torch.tensor([r['prompt_ids'] + target[:-1]])
                logits = model(ids, use_cache=False).logits[0, len(r['prompt_ids'])-1:].float()
                labels = torch.tensor(target)
                pred = logits.argmax(-1)
```

**Saved precision-pair comparison.** [research_sd_quant_hardware.py:78](/Users/rli7/Desktop/specDecoding/tools/research_sd_quant_hardware.py:78)

```python
def precision_pair_experiment():
    result=[]
    for name in ['jack160','amd135','llama1b']:
        hi,cost_hi=pair_data(name)
        lo=read(f'run_logs/standard_sd_search_20260907/results/{name}_mxnf4_attn_head_int6_kivi_turns10/agreement.json')['records']
        cost_lo=read(f'voyager_out/standard_sd_search_20260907/policy_search/{name}_mxnf4_attn_head_int6/costs.json')
        assert len(lo)==len(hi)
        for a,b in zip(lo,hi):
            assert (a['question_id'],a['turn_index'],a['prompt_ids'],a['target_tokens']) == (b['question_id'],b['turn_index'],b['prompt_ids'],b['target_tokens'])
        chosen={}
        for label,records,cost in [('nf4_activations',lo,cost_lo),('int6_activations',hi,cost_hi)]:
            train=[r for r in records if r['question_id']<=83]
            k=max(range(1,33),key=lambda k:evaluate(train,fixed(k),cost)['tokens_per_second'])
            chosen[label]={'k':k, 'train':compact(evaluate(train,fixed(k),cost)),
                'heldout':compact(evaluate([r for r in records if r['question_id']>83],fixed(k),cost))}
        counts={'both_correct':0,'rescued':0,'harmed':0,'both_wrong':0}
        for a,b in zip(lo,hi):
            for t,x,y in zip(a['target_tokens'],a['draft_argmax'],b['draft_argmax']):
                counts['both_correct' if x==t and y==t else 'rescued' if x!=t and y==t else 'harmed' if x==t else 'both_wrong']+=1
        result.append({'model':name,'comparison':'linear activation NF4 -> INT6; weights, attention and lm_head unchanged',
            'counts':counts,'selection':chosen,'draft_n1_ms':[cost_lo['draft_ms']['1'],cost_hi['draft_ms']['1']]})
    return result
```

<a id="roofline"></a>
## Ideal dense-weight roofline

For p parameters and n rows, the screen compares p·bits/8 bytes with2·p·n arithmetic operations, then takes max(memory time,compute time). This deliberately excludes attention and detailed schedules. The source has3×4×4=48 operating points; saved JSON agrees, despite the older notebook's192 claim. It then selects among AR and chain lengths using fixed observed agreement.

**The analytical cost model.** [research_sd_quant_hardware.py:159](/Users/rli7/Desktop/specDecoding/tools/research_sd_quant_hardware.py:159)

```python
def roofline_experiment():
    records,_=pair_data('qwama')
    train=[r for r in records if r['question_id']<=83]
    held=[r for r in records if r['question_id']>83]
    # Ideal dense-weight roofline; parameters and effective precision explicit.
    # Attention, padding, dequantization, synchronization excluded, not calibrated.
    result=[]
    for bits in [4,8,16]:
        for bandwidth in [32,64,256,1024]:
            for tops in [2.048,8.192,32.768,131.072]:
                def latency(p,n):
                    return 1000*max(p*bits/8/(bandwidth*1e9),2*p*n/(tops*1e12))
                costs={'target_ms':{str(n):latency(8e9,n) for n in range(1,34)},
                       'draft_ms':{str(n):latency(.5e9,n) for n in [1,2]}}
                k=max(range(1,33),key=lambda k:evaluate(train,fixed(k),costs)['tokens_per_second'])
                train_sd=evaluate(train,fixed(k),costs)
```

**Selected policy and recorded row.** [research_sd_quant_hardware.py:174](/Users/rli7/Desktop/specDecoding/tools/research_sd_quant_hardware.py:174)

```python
                train_sd=evaluate(train,fixed(k),costs)
                row=evaluate(held,fixed(k),costs)
                use_sd=train_sd['speedup']>1.0
                ar_tok_s=1000/costs['target_ms']['1']
                result.append({'effective_weight_bits':bits,'bandwidth_gbs':bandwidth,'compute_tops':tops,
                    'ridge_positions':bits*tops*1000/(16*bandwidth),'selected_k':k if use_sd else 0,
                    'selected_mode':'SD' if use_sd else 'AR', 'best_sd_k':k,
                    'ar_tok_s':ar_tok_s,'heldout_tok_s':row['tokens_per_second'] if use_sd else ar_tok_s,
                    'heldout_speedup':row['speedup'] if use_sd else 1.0})
    return {'assumption':'Fixed observed quantized Qwama agreement across all precisions to isolate COST ONLY; ideal dense-weight roofline, not predicted accuracy or commercial hardware performance.', 'rows':result}
```

<a id="scale_state"></a>
## Canonical scale-state sharing across tree branches

This study factors encodings while preserving each branch's canonical sequential quantization groups. Prefix and residual state have different reuse rules; gather/packing transforms must reconstruct the accepted path exactly. Reduced encoding work is a narrower metric than reduced DRAM traffic or decoder time.

**Factored scale/value representation.** [research_scale_state_sharing.py:24](/Users/rli7/Desktop/specDecoding/tools/research_scale_state_sharing.py:24)

```python
def factor_values(values, visible, positions, quantizer, stable_prefix=0):
    """values[K,C], visible[Q,K]. Merge by (logical group,channel,scale).

    The union contains ancestors only; mask membership is never inferred from
    matching scales. Scales/codes match independent prefix quantization exactly.
    """
    nq, nk = visible.shape
    channels = values.shape[1]
    out = torch.zeros(nq, nk, channels, dtype=values.dtype)
    stats = dict(independent_codes=0, shared_codes=0, branch_incremental_codes=0, scale_states=0,
                 independent_scale_states=0, head_states=0, head_state_slots=0,
                 full_signature_states=0, full_signature_slots=0,
                 scale_metadata_bytes=0, routing_bytes=0, peak_encoded_bytes=0,
                 max_classes=0)
    cols = torch.arange(channels)
    for group in torch.unique(positions // 64):
        keys = torch.where(positions // 64 == group)[0]
        mask = visible[:, keys]
        active = mask.any(1)
        if not active.any():
```

**Tree inputs and visibility.** [research_scale_state_sharing.py:170](/Users/rli7/Desktop/specDecoding/tools/research_scale_state_sharing.py:170)

```python
def tree_input(tokens, prefix_len, shape='binary', permutation=False):
    prefix = tokens[:prefix_len]
    if shape == 'binary':
        parents = [-1, -1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    elif shape == 'chain':
        parents = [-1] + list(range(13))
    else:
        parents = [-1] * 14
    paths = []
    for i, p in enumerate(parents):
        paths.append((paths[p] if p >= 0 else []) + [i])
    # Real continuation vocabulary; alternatives are later tokens, not sampled
    # model continuations. The experiment tests execution, not tree quality.
    branches = tokens[prefix_len:prefix_len+14]
    order = list(reversed(range(14))) if permutation else list(range(14))
    physical = {node: prefix_len+i for i, node in enumerate(order)}
    ids = prefix + [branches[n] for n in order]
    pos = list(range(prefix_len)) + [prefix_len+len(paths[n])-1 for n in order]
    allowed = torch.zeros(len(ids), len(ids), dtype=torch.bool)
    allowed[:prefix_len, :prefix_len] = torch.ones(prefix_len, prefix_len, dtype=torch.bool).tril()
    for n in order:
        allowed[physical[n], :prefix_len] = True
        allowed[physical[n], [physical[a] for a in paths[n]]] = True
    return ids, torch.tensor(pos), allowed, paths, order, branches
```

<a id="precision_memory"></a>
## Precision diversity and persistent cache effects

Precision-branch probes compare candidate sets from alternative compute precisions. The pulse experiment changes the precision that produces K/V, while the cache itself remains FP32. Its prefix has a short high-precision interval followed by low-precision tokens; surviving state differences reveal a causal cache effect, not a compressed-storage result.

**Precision-diverse proposal setup.** [research_precision_branches.py:21](/Users/rli7/Desktop/specDecoding/tools/research_precision_branches.py:21)

```python
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['jack160', 'qwama'], default='jack160')
    ap.add_argument('--tokens', type=int, default=128)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    output = args.output or ROOT/f'voyager_out/research_novelty_20260923/precision_branches_{args.model}.json'
    torch.set_num_threads(4)
    torch.manual_seed(230923)
    start = time.monotonic()
    if args.model == 'jack160':
        model_id = 'JackFram/llama-160m'
        writing = ROOT/'run_logs/standard_sd_search_20260907/results/jack160_mxnf4_int6_kivi_turns10/agreement.json'
        mixed = next((ROOT/'run_logs/standard_sd_search_20260908/diverse5').rglob('jack160_mxnf4_int6_kivi_turns10_diverse5/agreement.json'))
    else:
        model_id = 'turboderp/Qwama-0.5B-Instruct'
        writing = ROOT/'run_logs/standard_sd_search_20260907/results/qwama_mxnf4_attn_head_int6_kivi_turns10_quantized/agreement.json'
        mixed = ROOT/'run_logs/standard_sd_search_20260907/results/qwama_mxnf4_attn_head_int6_kivi_turns10_quantized_diverse5/agreement.json'
    records = []
    for path, domain in [(writing, 'writing'), (mixed, 'mixed')]:
```

**Refining the cache-producing computation.** [research_precision_memory.py:23](/Users/rli7/Desktop/specDecoding/tools/research_precision_memory.py:23)

```python
def refine_cache(model, cache, stash, positions, policy):
    """Reproject accepted KV from recorded *draft* inputs, without trunk replay.

    This creates a new approximate draft state, NOT a canonical A8 model cache.
    The target is never modified. Activation capture includes only one shared
    pre-quantization QKV input per layer/token. CPU capture is FP32 here.
    """
    macs = 0
    weight_elements = 0
    for layer, inputs in stash.items():
        if policy == 'late_layer4' and layer != 4:
            continue
        hidden = torch.cat(inputs, dim=1)
        attn = model.model.layers[layer].self_attn
        source = quant(hidden, 8)
        cos, sin = model.model.rotary_emb(hidden, positions[None])
        for role in ('k', 'v'):
            if policy == 'late_k8' and role == 'v' or policy == 'late_v8' and role == 'k':
                continue
            projection = getattr(attn, role+'_proj')
```

<a id="refinement"></a>
## Commit-time refinement rollouts

After accepting a draft prefix, a repair policy recomputes selected cache state at higher precision. k controls proposal length; accepted rows and residual state determine how much repair is needed. Count the repair pass and catch-up in addition to the reduced number of verification rounds.

**Rollout policy setup.** [research_commit_refinement_sd.py:23](/Users/rli7/Desktop/specDecoding/tools/research_commit_refinement_sd.py:23)

```python
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT/'voyager_out/research_novelty_20260923/commit_refinement_sd.json')
    ap.add_argument('--tokens', type=int, default=128)
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--policies', nargs='+', default=['a4','all8','kv8','v8','late_kv8','late_v8'])
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(230923)
    start = time.monotonic()
    writing = ROOT/'run_logs/standard_sd_search_20260907/results/jack160_mxnf4_int6_kivi_turns10/agreement.json'
    mixed = next((ROOT/'run_logs/standard_sd_search_20260908/diverse5').rglob('jack160_mxnf4_int6_kivi_turns10_diverse5/agreement.json'))
    records = []
    for path, domain in [(writing, 'writing'), (mixed, 'mixed')]:
        for r in json.loads(path.read_text())['records']:
            if r['turn_index'] == 1:
                records.append((r, 'train' if domain == 'writing' and r['question_id'] <= 83 else domain+'_eval'))
    if args.quick:
        records = records[:1]
```

**Accept/commit and refinement path.** [research_commit_refinement_sd.py:87](/Users/rli7/Desktop/specDecoding/tools/research_commit_refinement_sd.py:87)

```python
                    candidates = []
                    token = pending
                    for _ in range(width):
                        out = model(torch.tensor([[token]]), past_key_values=cache, use_cache=True)
                        cache = out.past_key_values
                        token = int(out.logits[0,-1].argmax())
                        candidates.append(token)
                        forward_calls += 1
                    accepted = 0
                    while accepted < width and candidates[accepted] == target[offset+accepted]:
                        accepted += 1
                    committed = min(accepted+1, len(target)-offset)
                    emitted.extend(target[offset:offset+committed])
                    rounds.append(dict(offset=offset, proposed=width, accepted=accepted,
                                       committed=committed, candidates=candidates))
                    if len(emitted) == len(target):
                        # No future draft: do not charge pointless final repair.
                        break
                    # Leave the verifier correction/bonus as an uncached pending
                    # token. If all proposals passed, ingest the last accepted
                    # token, which the proposal loop had not yet used as input.
                    if accepted == width:
                        out = model(torch.tensor([[candidates[-1]]]), past_key_values=cache, use_cache=True)
                        cache = out.past_key_values
```

<a id="dispatch"></a>
## Existing GEMV detection and systolic weight-reuse timing

Single-row linear/matmul shapes already have a fully-connected classifier. That does not guarantee optimal multi-row dispatch. The tiler models a weight-load term from the input-channel partition plus2; at64 this is66 cycles. Compare this model with physical controller traces before claiming it is an unavoidable hardware limit. The excerpts are from the current copied source, whose hash is recorded below.

**Single-row classification.** [node_info.py:212](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/node_info.py:212)

```python
def is_fully_connected(node: Node) -> bool:
    if is_linear(node):
        input_shape = node.args[0].shape
        return all(s == 1 for s in input_shape[:-1])

    if is_matmul(node):
        input_shape = node.args[0].shape
        if is_bmm(node):
            return input_shape[-2] == 1
        else:
            return all(s == 1 for s in input_shape[:-1])

    return False

```

**Weight-reuse tile timing.** [tiler.py:1101](/Users/rli7/Desktop/specDecoding/scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py:1101)

```python
        """
        blockings = mapping.loop_blockings
        orders = mapping.loop_orders
        partitionings = mapping.loop_partitionings

        # --- L1: weight-reuse tile timing ---
        sa_weight_loading_time = partitionings[le.IC][0] + 2

        first_non_ox_oy_index = 6
        for i in range(le.NUM):
            if i == le.OX or i == le.OY:
                continue
            if orders[i][1] < first_non_ox_oy_index:
                first_non_ox_oy_index = orders[i][1]

        weight_reuse_tile_size = 1
        for i in range(le.NUM):
            if orders[i][1] < first_non_ox_oy_index:
                weight_reuse_tile_size *= blockings[i][1]
        weight_reuse_tile_time = max(
            sa_weight_loading_time, weight_reuse_tile_size
        )
```

<a id="spare"></a>
## Lookup augmentation, deeper search and reserved spines

Lookup proposals use known prompt/committed tokens only. Shared path prefixes reduce physical node count; a row budget applies to the union, not the sum of path lengths. Deeper EAGLE variants change serial frontier calls even when target rows stay fixed. Offline per-round budget changes do not automatically reproduce changed future round boundaries.

**Lookup only in available history.** [spare_rows_search.py:23](/Users/rli7/Desktop/specDecoding/tools/spare_rows_search.py:23)

```python
def lookup_paths(prefix, *, span=32, branches=1, min_match=2, max_match=8):
    """Rank continuations using only earlier occurrences in this request.

    Longest suffix match first, then most recent occurrence. Do not wrap at
    the end of available history or inspect reference continuation tokens.
    Multiple matches with the same copied continuation are deduplicated.
    """
    if min(span, branches, min_match) < 1 or max_match < min_match:
        raise ValueError('Invalid lookup budget')
    result, seen = [], set()
    for width in range(min(max_match, len(prefix) - 1), min_match - 1, -1):
        suffix = prefix[-width:]
        for start in range(len(prefix) - width - 1, -1, -1):
            if prefix[start:start + width] != suffix:
                continue
            continuation = tuple(prefix[start + width:start + width + span])
            if continuation and continuation not in seen:
                seen.add(continuation)
                result.append(list(continuation))
                if len(result) == branches:
                    return result
    return result
```

**Union of paths under a physical-row budget.** [spare_rows_search.py:47](/Users/rli7/Desktop/specDecoding/tools/spare_rows_search.py:47)

```python
def extend_paths(base_paths, proposals, row_budget):
    """Pack prefix-closed paths, sharing identical tokens/ancestors.

    Both inputs include the known pending root token. Proposal order is fixed
    before verification. Base paths are preserved, even when copies miss.
    """
    nodes = {tuple(path[:i]) for path in base_paths for i in range(1, len(path) + 1)}
    if len(nodes) > row_budget or not nodes:
        raise ValueError('Base tree does not fit the row budget')
    roots = {p[0] for p in base_paths}
    if len(roots) != 1 or any(not p or p[0] not in roots for p in proposals):
        raise ValueError('All paths must share the known root')
    result = [list(p) for p in base_paths]
    for path in proposals:
        kept = []
        for i, token in enumerate(path, 1):
            node = tuple(path[:i])
            if node not in nodes and len(nodes) == row_budget:
                break
            nodes.add(node)
            kept.append(token)
        if len(kept) > 1:
            result.append(kept)
    return result, len(nodes)
```

**Neural configuration screen.** [spare_rows_search.py:154](/Users/rli7/Desktop/specDecoding/tools/spare_rows_search.py:154)

```python
def neural_configs(lookup):
    configs = [{'name': 'N24_D5_K6_control', 'nodes': 24, 'depth': 5, 'width': 6}]
    for depth, width in ((9, 4), (13, 2), (13, 4)):
        for spine in (False, True):
            configs.append({'name': f'N24_D{depth}_K{width}' + ('_spine' if spine else ''),
                            'nodes': 24, 'depth': depth, 'width': width, 'spine': spine})
    configs.append({'name': 'N24_D5_K6_lookup60', 'nodes': 24, 'depth': 5, 'width': 6,
                    'lookup': lookup, 'row_budget': 60})
    configs.append({'name': 'N24_D5_K6_longcopy60', 'nodes': 24, 'depth': 5, 'width': 6,
                    'lookup': {'span': 32, 'branches': 2, 'min_match': 2, 'max_match': 8},
                    'row_budget': 60})
    configs.append({'name': 'N24_D9_K4_spine_lookup60', 'nodes': 24, 'depth': 9, 'width': 4,
                    'spine': True, 'lookup': lookup, 'row_budget': 60})
    return configs
```

<a id="shared"></a>
## Shared-backbone forecast rows and Jacobi

Packed input combines real/verification rows with forecast rows and an explicit mask. Forecast-only adapters must not perturb verified states. The pilot adds rank8 Q/V adapters to a shared target; masks isolate forecast groups. Jacobi repeatedly refines a proposed block and retains only a correct prefix; packed/sequential floating-point differences still need checking.

**Packed mask and row layout.** [shared_backbone_probe.py:26](/Users/rli7/Desktop/specDecoding/tools/shared_backbone_probe.py:26)

```python
def packed_layout(verify_rows, endpoints, horizon, *, device, dtype):
    """Causal verification + independent bidirectional mask groups.

    Endpoint is a prefix LENGTH, not a token index. Each forecast group can
    see only its designated prefix and its own placeholders. In inference,
    cached committed prefix columns can be prepended as all-visible columns.
    """
    if verify_rows < 1 or horizon < 1 or not endpoints:
        raise ValueError('Empty layout')
    if any(e < 1 or e > verify_rows for e in endpoints):
        raise ValueError('Endpoint outside verification prefix')
    total = verify_rows + len(endpoints) * horizon
    visible = torch.zeros(total, total, dtype=torch.bool, device=device)
    visible[:verify_rows, :verify_rows] = torch.ones(verify_rows, verify_rows, device=device).tril().bool()
    positions = list(range(verify_rows))
    for group, endpoint in enumerate(endpoints):
        start = verify_rows + group * horizon
        visible[start:start+horizon, :endpoint] = True
        visible[start:start+horizon, start:start+horizon] = True
        positions.extend(range(endpoint, endpoint+horizon))
    mask = torch.zeros(total, total, dtype=dtype, device=device)
    mask.masked_fill_(~visible, torch.finfo(dtype).min)
    return mask[None, None], torch.tensor([positions], device=device)
```

**Forecast-only adapter contribution.** [shared_backbone_probe.py:61](/Users/rli7/Desktop/specDecoding/tools/shared_backbone_probe.py:61)

```python
    def forward(self, x):
        y = self.base(x)
        if self.start is None or self.start == x.shape[-2]:
            return y
        extra = self.up(self.down(x[..., self.start:, :]))
        return torch.cat((y[..., :self.start, :], y[..., self.start:, :] + extra), dim=-2)
```

**Jacobi block refinement.** [shared_backbone_probe.py:143](/Users/rli7/Desktop/specDecoding/tools/shared_backbone_probe.py:143)

```python
def jacobi_decode(model, prompt, maximum, horizon, stops=(128001, 128009)):
    """Persistent target-refined guesses; only the verified prefix retains KV.

    This is a simple single-chain Jacobi control, not a reproduction of the
    Lookahead paper's n-gram pool. Rejected suffix predictions may seed the
    next draft, but rejected suffix KV is always discarded.
    """
    if not prompt or maximum < 0 or horizon < 1:
        raise ValueError('Require a prompt, nonnegative output length, and positive horizon')
    if maximum == 0:
        return {'tokens': [], 'steps': []}
    device = model.get_input_embeddings().weight.device
    prefill = model.model(input_ids=torch.tensor([prompt], device=device), use_cache=True)
    cache = prefill.past_key_values
    pending = int(model.lm_head(prefill.last_hidden_state[:, -1:]).argmax(-1).item())
    guesses, emitted, rounds = [pending] * horizon, [], []
    while len(emitted) < maximum:
        block = [pending] + guesses[:min(horizon, maximum-len(emitted)-1)]
        hidden = model.model(input_ids=torch.tensor([block], device=device),
                             past_key_values=cache, use_cache=True)
        cache = hidden.past_key_values
        predictions = model.lm_head(hidden.last_hidden_state)[0].argmax(-1).tolist()
```

<a id="future"></a>
## Endpoint grids and shared-target future-feature banks

For horizon h, an all-endpoint grid has(h+1)² drafter rows, covering every possible acceptance endpoint. The target still verifies h+1 separate rows. A shared bank uses(h+1)+views·h target rows: at h12,2views→37 and4views→61. Precomputed features/logits require storage, and the actual correction token enters only at late selection. Oracle target tokens are verification/training labels, not proposal inputs.

**Endpoint-grid layout.** [future_feature_probe.py:44](/Users/rli7/Desktop/specDecoding/tools/future_feature_probe.py:44)

```python
def grid_layout(context, spine, endpoints, horizon, *, device, dtype):
    """Feature-less causal spine plus isolated future groups, skipping bonus.

    Endpoint e is the number of spine tokens accepted (1..spine). The unknown
    bonus occupies context+e; the first forecast occupies context+e+1.
    Context columns are committed target features, not current verifier states.
    """
    if context < 0 or min(spine, horizon) < 1 or not endpoints:
        raise ValueError('Empty layout')
    if any(not 1 <= e <= spine for e in endpoints):
        raise ValueError('Endpoint outside spine')
    rows = spine + len(endpoints) * horizon
    visible = torch.zeros(rows, context + rows, dtype=torch.bool, device=device)
    visible[:, :context] = True
    visible[:spine, context:context+spine] = torch.ones(spine, spine, device=device).tril().bool()
    positions = list(range(context + spine))
    for i, e in enumerate(endpoints):
        start = spine + i*horizon
        visible[start:start+horizon, context:context+e] = True
        visible[start:start+horizon, context+start:context+start+horizon] = True
        positions.extend(range(context+e+1, context+e+1+horizon))
    mask = torch.zeros_like(visible, dtype=dtype).masked_fill(~visible, torch.finfo(dtype).min)
    return mask[None, None], torch.tensor([positions], device=device)
```

**Shared target forecast bank.** [future_feature_probe.py:153](/Users/rli7/Desktop/specDecoding/tools/future_feature_probe.py:153)

```python
    def forward(self, prefix, spine, horizon, views, cache=None):
        if not 1 <= views <= self.views or not 1 <= horizon <= self.horizon:
            raise ValueError('Bank exceeds trained capacity')
        p, s = len(prefix), len(spine)
        cached = cache is not None
        if cached and cache.get_seq_length() != p:
            raise ValueError('Only the committed prefix may be cached')
        ids = torch.tensor([spine if cached else prefix+spine], device=self.masks.device)
        embeddings = self.target.get_input_embeddings()(ids)
        incoming = torch.cat((embeddings, self.masks[:views, :horizon].reshape(1, views*horizon, -1)), 1)
        total = p+s+views*horizon
        visible = torch.zeros(total, total, dtype=torch.bool, device=ids.device)
        visible[:p+s, :p+s] = torch.ones(p+s, p+s, device=ids.device).tril().bool()
        positions = list(range(p+s))
        for v in range(views):
            start = p+s+v*horizon
            visible[start:start+horizon, :p+s] = True
            visible[start:start+horizon, start:start+horizon] = True
            anchor = 1 + round(v*(s-1)/max(1, views-1))
            positions.extend(range(p+anchor+1, p+anchor+1+horizon))
        mask = torch.zeros_like(visible, dtype=incoming.dtype).masked_fill(~visible, torch.finfo(incoming.dtype).min)
        if cached:
            mask = mask[p:]
            positions = positions[p:]
        for a in self.adapters:
```

**Late selection using the actual endpoint/bonus.** [future_feature_probe.py:375](/Users/rli7/Desktop/specDecoding/tools/future_feature_probe.py:375)

```python
def choose(model, hidden, bonus, endpoint, target, shortlist=0, use_head=True, base_logits=None):
    base = target.lm_head(hidden) if base_logits is None else base_logits
    selected, previous = [], bonus
    for j in range(hidden.shape[0]):
        logits = base[j]
        candidates = logits.topk(shortlist).indices if shortlist else None
        if use_head:
            prev = target.get_input_embeddings()(torch.tensor(previous, device=hidden.device))
            correction = model.head(prev, hidden[j], endpoint, candidates)
            logits = logits + correction if candidates is None else logits[candidates] + correction
        elif candidates is not None:
            logits = logits[candidates]
        previous = int(logits.argmax()) if candidates is None else int(candidates[logits.argmax()])
        selected.append(previous)
    return selected, base
```

<a id="audit"></a>
## Saved-trace acceptance and branch audits

These analyses operate on round/node tables, not new accelerator runs. A row contains observed acceptance, physical verification count, carry/frontier calls and reference offset. Branch attribution requires parent/rank/mask/score data, not just mean acceptance. The October CPU replay is an approximate reconstruction; its fidelity limit travels with every derived figure.

**Accepted path and priced stages.** [analyze.py:83](/Users/rli7/Desktop/specDecoding/deliverables/sd_acceptance_20261013/analyze.py:83)

```python
def accepted_path(rec, row):
    return tuple(rec['target_ranks'][row['offset']:row['offset']+row['accepted']])

def stage_costs(row, costs, is_chain=False):
    t = chain.interpolate(row['nodes']+1, costs['target_ms'])
    d = sum(chain.interpolate(w,costs['draft_ms']) for w in row['frontiers'])
    if row['catchup']:
        d += (2*float(costs['draft_ms']['1']) if row['sequential_catchup']
              else chain.interpolate(row['catchup'],costs['draft_ms']))
    g = s = 0
    if not is_chain and row['branching_parents']:
        g = 2*(row['accepted']*costs['target_kv_bytes_per_token']+
               row['draft_committed']*costs['draft_kv_bytes_per_token'])/32e6
        s = row['branching_parents']*costs['draft_vocab_size']*2/32e6 + row['nodes']*.01
    return t,d,g,s

```

**EAGLE round costs.** [analyze.py:61](/Users/rli7/Desktop/specDecoding/deliverables/eagle_acceptance_20261013/analyze.py:61)

```python
def costs_for_row(r,c,us=10):
    n,d,k,b=r['nodes'],r['depth'],r['width'],r['appended']
    carry=0 if r['initial_carry'] else r['carry_width']
    byte_count=2*b*131072+(n+b)*3*4096*2+(d*k+carry)*4096*2+(1+d*k)*32000*2+n*128256*2
    return {'target_ms':interpolate(n,c['target']),
            'draft_frontier_ms':d*interpolate(k,c['frontier']),
            'draft_carry_ms':interpolate(carry,c['carry']) if carry else 0,
            'extra_transfer_ms':byte_count/32e6,
            'controller_ms':(r['candidate_pool']+n+r.get('bound_checks',0)*(n+1))*us/1000}

def aggregate(rs):
    n=len(rs);tok=sum(r['appended'] for r in rs);acc=tok-n
    hist=Counter(r['accepted'] for r in rs);nf=[r for r in rs if not r['final']]
    out={'tokens':tok,'steps':n,'draft_accepted':acc,'mean_accepted':acc/n,'mean_output':tok/n,
         'histogram':dict(sorted(hist.items())),'zero_accept_rate':hist[0]/n,
         'nonfinal_steps':len(nf),'nonfinal_histogram':dict(sorted(Counter(r['accepted'] for r in nf).items())),
         'nonfinal_zero_accept_rate':sum(r['accepted']==0 for r in nf)/len(nf),
         'max_accepted':max(hist),'verified_draft_nodes':sum(r['nodes']-1 for r in rs),
         'verified_positions':sum(r['nodes'] for r in rs)}
```

**Rebuilding ancestry and pricing a reselected tree.** [analyze.py:61](/Users/rli7/Desktop/specDecoding/deliverables/eagle_branch_analysis_20261014/analyze.py:61)

```python
def build_tree(sel,parent):
    """Official EAGLE parent mapping (cnets.topK_genrate): searchsorted over the sorted selected
    pool indices. A child selected without its parent (a BF16 score tie) is grafted onto the
    next selected index, exactly as the official verifier would see it."""
    s=sorted(sel);eff={j:-1 if parent[j]<0 else s[bisect.bisect_left(s,parent[j])] for j in s}
    kids=defaultdict(list)
    for j in s:kids[eff[j]].append(j)
    return eff,kids

def longest_match(kids,tok,ref):
    """Accepted pool-index path: the longest root path whose tokens follow the reference stream."""
    best=[]
    def walk(node,path):
        nonlocal best
        if len(path)>len(best):best=path
        d=len(path)+1
        if d<len(ref):
            for c in kids.get(node,()):
                if tok[c]==ref[d]:walk(c,path+[c])
    walk(-1,[]);return best

def round_ms(n,d,k,b,carry,pool,c,us=10):
    """Same per-round decode model as the Oct 13 audit (tools/summarize_eagle3_search.price)."""
    byte_count=2*b*131072+(n+b)*3*4096*2+(d*k+carry)*4096*2+(1+d*k)*32000*2+n*128256*2
    return (interpolate(n,c['target'])+d*interpolate(k,c['frontier'])+(interpolate(carry,c['carry']) if carry else 0)
            +byte_count/32e6+(pool+n)*us/1000)
```

<a id="hardware"></a>
## HLS matrix-vector datapath and existing weight reuse

The matrix-vector MAC module consumes width-element input and weight packs, forms elementwise products, reduces each scale block, applies scales and reduces to a scalar sum. A pipeline initiation interval directive is an intended schedule, not a measured stall-free rate. The separate matrix weight controller already exposes loop reuse; verify what it shares before proposing multiple-vector weight broadcast.

**Vector MAC loop.** [VectorMacUnit.h:43](/Users/rli7/Desktop/voyager/src/matrix_vector_unit/VectorMacUnit.h:43)

```cpp
#pragma hls_pipeline_init_interval 1
#pragma hls_pipeline_stall_mode flush
    while (true) {
      Pack1D<Input, width> inputs = inputs_in.Pop();
      Pack1D<Weight, width> weights = weights_in.Pop();
#if SUPPORT_MX
      Pack1D<Scale, num_blocks> input_scales = input_scales_in.Pop();
      Pack1D<Scale, num_blocks> weight_scales = weight_scales_in.Pop();
#endif

      Pack1D<Output, num_blocks> psums;
#pragma hls_unroll yes
      for (int c1 = 0; c1 < num_blocks; c1++) {
        Pack1D<Psum, bs> products;
#pragma hls_unroll yes
        for (int i = 0; i < bs; i++) {
          products[i] = (Psum)inputs[c1 * bs + i] * (Psum)weights[c1 * bs + i];
        }
        Output psum = tree_sum(products);
#if SUPPORT_MX
        psum *= (Output)input_scales[c1] * (Output)weight_scales[c1];
#endif
        psums[c1] = psum;
      }

      Output psum = tree_sum(psums);
      psum_out.Push(psum);
    }
```

**Existing weight-reuse loop structure.** [WeightController.h:340](/Users/rli7/Desktop/voyager/src/WeightController.h:340)

```cpp
      ac_int<LOOP_WIDTH, false> loop_bounds[2][6];

#pragma hls_unroll yes
      for (int i = 0; i < 2; i++) {
#pragma hls_unroll yes
        for (int j = 0; j < 6; j++) {
          loop_bounds[i][j] = params.loops[i][j];
        }
      }

      // set irrelevant loop bounds to 1
      loop_bounds[1][params.weight_reuse_idx[0]] = 1;
      loop_bounds[1][params.weight_reuse_idx[1]] = 1;

      ac_int<LOOP_WIDTH, false> K2 = params.loops[0][params.weight_loop_idx[0]];
      ac_int<LOOP_WIDTH, false> FY1 = params.loops[0][params.fy_loop_idx[0]];
      ac_int<LOOP_WIDTH, false> C2 =
          params.loops[0][params.reduction_loop_idx[0]];
      ac_int<LOOP_WIDTH, false> FY0 = params.loops[1][params.fy_loop_idx[1]];
      ac_int<LOOP_WIDTH, false> FX = params.loops[1][params.fx_loop_idx];
```

**Mapping reduction/output dimensions.** [MatrixVectorMultiply.h:24](/Users/rli7/Desktop/voyager/test/toolchain/MatrixVectorMultiply.h:24)

```cpp
  const auto weight_shape = get_shape(weight);
  int output_dim = weight_shape[0];
  int reduction_dim = weight_shape[1];

  VectorParams* vector_params = new VectorParams;
  VectorInstructionConfig* vector_instruction_config =
      new VectorInstructionConfig;

  // round output_dim up to a multiple of DIMENSION
  output_dim = (output_dim + VECTOR_UNIT_WIDTH - 1) / VECTOR_UNIT_WIDTH *
               VECTOR_UNIT_WIDTH;

  // input is a vector of size reduction_dim
  vector_params->vector_fetch_0_offset = get_address(input);
  vector_params->vector_fetch_0_mode = 2;
  vector_params->vector_fetch_0_broadcast = 0b010000;
  vector_params->vector_fetch_0_dtype =
      get_index_from_type_name<VU_INPUT_TYPES>(input.dtype());

  int packing_factor = OC_DIMENSION / VECTOR_UNIT_WIDTH;
  int vector_fetch_0_input_width =
```

**Input address transformation and packed request.** [InputController.h:216](/Users/rli7/Desktop/voyager/src/InputController.h:216)

```cpp
                              ac_int<32, false> address = y * X * C + x * C + c;

                              if (params.is_resnet_replication) {
                                address = y * (X / packing_factor) * rows +
                                          (x / packing_factor) * rows + c;
                              } else if (params.is_generic_replication) {
                                address =
                                    y * (X >> params.fx_unrolling_lg2) * rows +
                                    (x >> params.fx_unrolling_lg2) * rows + c;
                              } else if (params.merge_heads) {
                                // (c / head_size) * (X * head_size) + (x *
                                // head_size) + (c % head_size)
                                ac_int<16, false> mask =
                                    (1 << params.head_size_lg2) - 1;
                                address = (c >> params.head_size_lg2) *
                                              (X << params.head_size_lg2) +
                                          (x << params.head_size_lg2) +
                                          (c & mask);
                              } else if (params.input_transpose) {
                                address =
                                    (c + (x % rows)) * X + (x / rows) * rows;
                              }

                              send_packed_request<InputTypes...>(
                                  params.input_dtype, params.input_offset,
                                  address, params.input_burst_size, input_req);
                              fetcher_done.write(false);
```

**Weights and partial sums across array rows.** [SystolicArray.h:127](/Users/rli7/Desktop/voyager/src/SystolicArray.h:127)

```cpp
      sa_rows[i].clk(clk);
      sa_rows[i].rstn(rstn);
      sa_rows[i].input(inputs[i]);

      for (int j = 0; j < cols; j++) {
        if (i == 0) {
          sa_rows[i].weights_in[j](weights[j]);
        } else {
          sa_rows[i].weights_in[j](weight_wires[i - 1][j]);
        }

        sa_rows[i].weights_out[j](weight_wires[i][j]);
        sa_rows[i].psums_in[j](psum_wires[i][j]);

        if (i == rows - 1) {
          sa_rows[i].psums_out[j](outputs[j]);
        } else {
          sa_rows[i].psums_out[j](psum_wires[i + 1][j]);
        }
      }
    }

    // Tie first row of psum wires to zero
```

**Vector reduction/accumulation links and stages.** [VectorPipeline.h:51](/Users/rli7/Desktop/voyager/src/vector_unit/VectorPipeline.h:51)

```cpp
  Connections::Out<ScaleType> mx_scale;
  Connections::Out<VectorPack> vector_unit_output;

  Connections::Out<VectorPack> reducer_input;
  Connections::Out<VectorPack> accumulator_input;

  Connections::Combinational<VectorInstructions> stage_0_inst;
  Connections::Combinational<VectorInstructions> stage_1_inst;
  Connections::Combinational<VectorInstructions> stage_2_inst;
  Connections::Combinational<VectorInstructions> stage_3_inst;

  Connections::Combinational<Pack1D<VectorPack, 4>> stage_0_input;
  Connections::Combinational<Pack1D<VectorPack, 3>> stage_1_input;
  Connections::Combinational<Pack1D<VectorPack, 3>> stage_2_input;
  Connections::Combinational<Pack1D<VectorPack, 2>> stage_3_input;

#if MX_SPLIT_MODE
```

## What the saved artifacts look like

| Artifact | Contents / granularity | How to use it |
| --- | --- | --- |
| agreement.json | Per prompt/turn: target tokens, draft argmax/confidence and cache metadata | Replay chain policies; does not recover all branch ranks |
| ranks.json | Per-position target rank and draft top probabilities | Replay rank-path trees with explicit depth/frontier accounting |
| answers*.jsonl / traces*.jsonl / steps.csv | One answer or detailed decode round, depending on file | Check prompt identity, actual output cap, EOS, accepted/committed counts |
| summary.json | Hardware object, qconfig, C/S, probe layers, latency and extrapolation | Establish the hardware/numerical basis before reading a headline rate |
| *.perfetto.json / operations.json / *.xlsx | Scheduled operations, timing, resource/traffic detail | Expand folded records; timestamps may be cycles, not microseconds |
| comparison.json / results.json | Aggregates, selected configurations and per-case results | Reproduce selection; distinguish tuning winner from final test |
| campaign.json / manifest.json / *.log | Invocations, status, identities and errors | Find partial/failed runs and source provenance |
| deliverables/*/data/*.csv | Derived round/node/plot tables | Inspect analysis without rerunning neural inference |

A real saved target summary (selected fields only):

[target_N37.json](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/future_features/target_N37.json)

```json
{
  "status": "complete",
  "model": "meta-llama/Llama-3.1-8B-Instruct",
  "tokens": 37,
  "qconfig": "mxnf4_attn_head_int6",
  "kivi": false,
  "context": 1024,
  "cache_slots": 2048,
  "probe_layers": 1,
  "extrapolated_layers": 32,
  "latency_ms": 14.249859,
  "decoder_layer_ms": 5.233476,
  "rest_ms": 9.016383,
  "extrapolated_full_model_ms": 176.487615,
  "weights": "seeded random, architecture matched"
}
```

Here 37 is the physical row count; 14.249859 ms is the one-layer-plus-output probe, and 176.487615 ms is the 32-layer extrapolation. Neither is a measured GPU call. The full file also records DRAM bytes and the exact hardware object.

The [file inventory](file_inventory.json) resolves every indexed artifact to an absolute path. For example, the [standard-SD raw folder](/Users/rli7/Desktop/specDecoding/run_logs/standard_sd_search_20260907) contains nested agreement files; the [tree raw folder](/Users/rli7/Desktop/specDecoding/run_logs/standard_sd_tree_search_20260907) contains rank traces. The ledger links each campaign’s report and raw folders.

Use [the hardware reading guide](hardware_reading_guide.md) to follow these graphs down to controllers, packed memory transactions, array timing and the CPU boundary.
