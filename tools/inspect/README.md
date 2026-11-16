# mynah-inspect — architecture and runtime inspector for speech / S2S models

A small tool for looking inside open speech models (S2S, ASR, TTS, codecs). It turns a checkpoint into an
architecture report with evidence tags, and can add what really ran, on which shapes and when. Its outputs are made
for architecture notes and side-by-side comparisons. VoiceChat was the first model it was checked on,
but nothing in the core is specific to one model.

```
model (HF id · HF-cache dir · local dir · ssh:HOST:PATH)
   │  static: config + checkpoint headers only (no weights, no remote code)
   ▼
report.json ── report.md ── overview.mmd (Mermaid) ── index.html (interactive graph, see below)
   ▲  merge-trace: forward-hook trace + timeline from a real run (lab host)
   │
compare: one Markdown table across several reports
```

## Guarantees
- **No weights are read or downloaded.** Safetensors: the 8-byte length + JSON header. GGUF: the metadata and
  tensor-info block. On the Hub these are HTTP `Range` requests; a server that ignores `Range` makes the call fail.
  Pickle checkpoints (`.nemo`, `.pt`, `.bin`, `.ckpt`) are listed but never loaded.
- **No remote code is run.** `*.py` files in a model repo are listed (`requires_remote_code`) but never imported.
  Source mapping uses `git grep` only.
- **Stdlib only** for `static` / `compare` / `merge-trace`. `ssh:HOST:PATH` ships `formats.py` + `collect.py` to the
  host and runs them with the host's `python3` under `nice`/`ionice`. Nothing is installed there and the GPU is not
  used; only the JSON bundle comes back.
- **No private locations in outputs.** Host names and local paths are not recorded. Provenance is the HF repo id
  and revision (taken from the HF-cache layout when there is one), plus each file's sha256 (from the Hub) or header
  sha256. Source maps record the repository's remote URL + commit.
- `HF_TOKEN` is read from the environment (for gated repos) and never written anywhere.
- **Deterministic**: the same input gives byte-identical `report.json` (no timestamps).

## Usage
```bash
cd tools/inspect
PYTHONPATH=src python3 -m mynah_inspect static hf:kyutai/moshiko-pytorch-bf16 --out out/moshiko
PYTHONPATH=src python3 -m mynah_inspect static ssh:LABHOST:~/hf-cache/models--nvidia--NVIDIA-NemotronLabs-VoiceChat-11B \
    --out out/voicechat --src-repo /path/to/NeMo-Speech@<commit>        # + source map
PYTHONPATH=src python3 -m mynah_inspect static /path/to/local/ckpt --name my-model --out out/mine
PYTHONPATH=src python3 -m mynah_inspect compare out/*/report.json --out compare.md
# or: pip install -e . && mynah-inspect ...
```
`--save-bundle FILE` keeps the raw collected metadata, so the analysis can be run again offline.

### The interactive page (`index.html`)
One self-contained file: no CDN, works offline, dark or light theme.
- **Canvas.** Components are columns, grouped in top-down stages: input / perception → language model → speech
  generation → codec → other. Nodes are coloured by kind (attention, SSM, MLP, MoE, conv, embedding, head,
  codebook…).
- **Repeated blocks** show as one `×N` node with its typed pattern strip. Click one to expand the operations of each
  block type (tensor shapes, `in→out`). The **Expand blocks** button, or `#expand` in the URL, opens them all.
- **Candidate seams** are dashed cyan edges labelled with their width; they are H. Pan by dragging, zoom with the
  wheel, ⤢ fits the view. Search takes a regex, also matches operations inside blocks, and fades the rest.
- **Side panel.** *Overview*: parameters by kind (donut), the layer stacks, the summary card with tags, the seams.
  *Node*: tensors, the source line (`--src-repo`), the block operations. *Config*: config facts, cross-checks, the
  model card. *Trace* (when a trace is merged; `#trace` opens it): the timeline lanes, modules by time, the modules
  that never ran, the limits of hooks. *About*: what the tags mean and what is not observable.
- **After `merge-trace`**: a green dot marks modules that executed; modules that never ran are faded.
- Order inside a column follows name cues (stems / embeddings first, layers, then norms / projections / heads).
  It is a reading aid, not a traced execution order, and the page says so.

### Runtime trace (Phase 2) and timeline (Phase 3), on the lab host
```python
from mynah_inspect.trace import ModuleTracer, Timeline
tl = Timeline()                                   # text is stored as length + hash unless keep_text=True
with torch.no_grad(), ModuleTracer(model, label="t02 1 turn, bf16") as tr:
    ...                                           # the real streaming loop; adapters call tl.mark(lane, kind, ...)
json.dump(tr.to_json({"timeline": tl.to_json()}), open("trace.json", "w"))
```
then `mynah-inspect merge-trace out/x/report.json trace.json --out out/x`. Traced module names are matched to
checkpoint paths automatically (identity, or a leading prefix added or stripped). Containers count as executed when
any of their children ran. The page colours executed and not-executed nodes and draws the timeline lanes.
`examples/toy_s2s.py` is a self-contained demo: streaming encoder → bridge → hybrid SSM/attention LM with a cache →
talker, plus one branch that never runs.

## Evidence levels
Each derived fact carries one level. Its short tag is in brackets.

| level | meaning |
|---|---|
| OBSERVED [V] | read from a checkpoint header or config at a pinned revision; anyone can check it again |
| SOURCE_VERIFIED [V] | an assignment `self.<name> =` found by `git grep` at a pinned commit: the code defines it, but that does not prove it runs |
| REPORTED [R] | model-card front matter |
| HYPOTHESIS [H] | a name or shape heuristic; the rule is written in `why` (block labels, roles, candidate seams, "dense ⇒ active = total") |
| MEASURED [M] | from a trace or timeline |
| UNKNOWN [U] | cannot be found automatically; left empty on purpose |

## What is discovered automatically
- The parameter tree, with counts and stored dtypes per node, and bytes per checkpoint unit. Shards are merged.
  Variants with an identical structure (per-language models, voice presets) are counted once.
- **Repeated blocks typed by structure**: every `layers.N` is fingerprinted, which gives hybrid patterns directly.
  Example: VoiceChat's Thinker is `ABABABAABABABACBAB…` = 27 SSM + 25 FFN + 4 attention. It is checked against
  the config's layer counts.
- Block kinds from leaf names: SSM, attention, MLP, MoE, conv, codebook, embedding, head, norm.
- Dominant width per component. **Candidate seams** are non-square linears whose two dims equal the widths of two
  other components. Example: VoiceChat's `perception.proj [4480,1024]` from the encoder to the LLM.
- Selected config keys (sample rates, frame length, codebooks, layer and head counts, hybrid patterns, streaming
  and cache knobs) and the model card's licence / languages / base model.
- With `--src-repo`: for each component, where an attribute with that name is assigned, ranked by how many of the
  model's attribute names the same file defines.

## What needs a model-specific adapter or a trace
These are listed in every report as well.
- Real data flow and control decisions (EOS / PAD / tool / barge-in semantics). Static names only suggest them.
- Which modules really run for a given input. Example: the toy's `MultiheadAttention.out_proj` is used
  functionally and is never "called", so a hook does not see it.
- Weight tying (tied tensors are stored once), and which components are frozen or trained.
- Streaming behaviour, cache sizes and cache lifetimes.
- Under `torch.compile` / CUDA graphs, hooks stop firing after capture. GPU timings are host-side unless
  `sync_cuda=True`, which itself changes the timing.

## Tests
`python3 -m pytest -q tests`: pure-python tests (parsers, tree, patterns, seams, renderers, source map, sampling,
variants). The trace tests need torch, so they are skipped unless `MYNAH_INSPECT_TORCH=1`. They run on CPU
(`CUDA_VISIBLE_DEVICES=`).

## Next milestones
1. VoiceChat adapter: hook the engine's existing step loop (Thinker step, EarTTS step, codec) into `Timeline`, so the
   lanes become audio-in / Thinker token / PAD / SOTC / function head / EarTTS frame / cancel. Run it on one corpus
   item (CPU is enough for the trace format; a GPU only for a profile).
2. MoE active parameters from the config (`num_experts`, `num_experts_per_tok`), labelled H.
3. Profile mode: cold / warm / steady phases, TTFA, RTF, p50/p95, VRAM, with the workload recorded (needs a GPU).
