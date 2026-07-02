# speculative-decoding-sim

A tiny, CPU-only simulator that demonstrates how **speculative decoding** speeds up
autoregressive generation — and why the *drafter* is what caps the speedup.

## What it does and why

LLM decoding is memory-bound: each step spends most of its time streaming model
weights from memory, not on math. A verification pass therefore costs roughly the
same whether it checks 1 token or 16. Speculative decoding exploits this:

1. A cheap **draft model** proposes a block of `k` tokens.
2. The expensive **target model** verifies the whole block in one pass.
3. Rejection sampling keeps each drafted token with probability `min(1, p/q)`;
   at the first miss the target resamples from `max(0, p − q)` and discards the rest.
   A fully accepted block earns one bonus token from the same pass.

This procedure is provably distribution-preserving — the output matches what the
target would have generated on its own (verified empirically here with a total
variation check).

The demo uses character-level n-gram models as stand-ins: an order-4 model plays
the "large" target, an order-1 model plays a generic weak drafter, and an order-3
model distilled on the target's *own generations* plays a tuned drafter. You can
watch **acceptance length** (tokens produced per target pass) rise with drafter
quality, and see how it maps almost linearly onto speedup under a memory-bound
cost model — the same reason production systems train drafters on real target
traffic instead of shipping a generic one.

Upstream reading and real implementations:

- [Fast Inference from Transformers via Speculative Decoding (Leviathan et al.)](https://arxiv.org/abs/2211.17192)
- [vLLM speculative decoding docs](https://docs.vllm.ai/en/latest/features/spec_decode.html)
- [SGLang](https://github.com/sgl-project/sglang) and
  [Hugging Face Transformers assisted generation](https://huggingface.co/docs/transformers/generation_strategies#speculative-decoding)

## Code map

| File | Responsibility |
|---|---|
| `specdec.py` | `NgramLM` (smoothed char-level n-gram), baseline autoregressive decode, `speculative_decode` with rejection sampling + bonus token, memory-bound speedup model |
| `main.py` | Builds target + two drafters, sweeps draft block size `k`, prints acceptance length / modeled speedup tables, runs the distribution-equality check |
| `requirements.txt` | numpy only |
| `.gitignore` | caches and artifacts |

## Architecture

```mermaid
flowchart LR
    C[Corpus] --> T[Target LM<br/>order 4]
    C --> D1[Generic drafter<br/>order 1]
    T -- self-generated text --> D2[Tuned drafter<br/>order 3, distilled]
    D1 --> S[speculative_decode<br/>draft k tokens]
    D2 --> S
    S -- block of k proposals --> V[Target verify<br/>one pass, accept/reject]
    V -- accepted prefix + resample --> OUT[Output text]
    V -- accept stats --> M[Speedup model<br/>passes + draft cost]
```

## Run it

```bash
pip install -r requirements.txt
python main.py
```

Expected output: a table of acceptance length and modeled speedup per drafter and
block size (the tuned drafter should dominate), a sample generation, and a total
variation distance near sampling noise confirming the output distribution is
unchanged.
