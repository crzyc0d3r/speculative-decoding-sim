"""Toy speculative decoding on character-level n-gram models.

A cheap draft model proposes a block of tokens; the expensive target model
verifies the whole block in a single pass. Rejection sampling guarantees the
final text is distributed exactly as if the target had decoded alone, so
speculation buys speed without changing the output distribution.
"""

from collections import Counter, defaultdict

import numpy as np

PAD = "\x00"


class NgramLM:
    """Character-level n-gram model with additive smoothing.

    ``order`` is the context length. A higher order model stands in for the
    large target model; a low order model stands in for the cheap drafter.
    """

    def __init__(self, order, vocab, alpha=0.05):
        self.order = order
        self.vocab = list(vocab)
        self.index = {ch: i for i, ch in enumerate(self.vocab)}
        self.alpha = alpha
        self.counts = defaultdict(Counter)

    def fit(self, text):
        seq = PAD * self.order + text
        for i in range(self.order, len(seq)):
            self.counts[seq[i - self.order:i]][seq[i]] += 1
        return self

    def dist(self, history):
        """Next-token distribution given everything generated so far."""
        ctx = (PAD * self.order + history)[-self.order:]
        probs = np.full(len(self.vocab), self.alpha, dtype=float)
        counter = self.counts.get(ctx)
        if counter:
            for ch, n in counter.items():
                if ch in self.index:
                    probs[self.index[ch]] += n
        return probs / probs.sum()

    def generate(self, prompt, n_tokens, rng):
        text = prompt
        for _ in range(n_tokens):
            text += self.vocab[sample(self.dist(text), rng)]
        return text


def sample(probs, rng):
    return int(rng.choice(len(probs), p=probs))


def autoregressive_decode(target, prompt, max_new, rng):
    """Baseline: one target forward pass per generated token."""
    text = prompt
    for _ in range(max_new):
        text += target.vocab[sample(target.dist(text), rng)]
    return text, {
        "produced": max_new,
        "target_passes": max_new,
        "draft_tokens": 0,
    }


def speculative_decode(target, draft, prompt, max_new, k, rng):
    """Draft k tokens, verify them all in one target pass, repeat.

    Acceptance rule (rejection sampling): a drafted token ``t`` sampled from
    the draft distribution ``q`` is kept with probability ``min(1, p[t]/q[t])``
    where ``p`` is the target distribution at that position. On the first
    rejection the target resamples from ``max(0, p - q)`` normalized, and the
    rest of the block is discarded. If every drafted token survives, the same
    verification pass also yields one bonus token from the target.
    """
    text = prompt
    produced = 0
    target_passes = 0
    draft_tokens = 0
    accepted_per_pass = []

    while produced < max_new:
        # 1) Drafting: the small model proposes a block of k tokens.
        block, qdists = [], []
        ctx = text
        for _ in range(k):
            q = draft.dist(ctx)
            tok = sample(q, rng)
            block.append(tok)
            qdists.append(q)
            ctx += draft.vocab[tok]
        draft_tokens += k

        # 2) Verification: one parallel pass of the target scores the block.
        target_passes += 1
        n_accepted = 0
        rejected = False
        for tok, q in zip(block, qdists):
            p = target.dist(text)
            if rng.random() < min(1.0, p[tok] / max(q[tok], 1e-12)):
                text += target.vocab[tok]
                n_accepted += 1
                produced += 1
                if produced >= max_new:
                    break
            else:
                residual = np.maximum(p - q, 0.0)
                if residual.sum() <= 0.0:
                    residual = p
                residual = residual / residual.sum()
                text += target.vocab[sample(residual, rng)]
                produced += 1
                rejected = True
                break

        # 3) Bonus token: a fully accepted block yields one free target token.
        if not rejected and n_accepted == k and produced < max_new:
            p = target.dist(text)
            text += target.vocab[sample(p, rng)]
            produced += 1

        accepted_per_pass.append(n_accepted)

    return text, {
        "produced": produced,
        "target_passes": target_passes,
        "draft_tokens": draft_tokens,
        "acceptance_length": produced / max(target_passes, 1),
        "mean_accepted_drafts": float(np.mean(accepted_per_pass)),
    }


def modeled_speedup(stats, draft_cost=0.05):
    """Wall-clock model for memory-bound decoding.

    Reading the target's weights dominates each pass, and that read costs the
    same whether the pass checks one token or a whole block. So we charge one
    unit per target pass and ``draft_cost`` units per drafted token.
    """
    baseline = stats["produced"] * 1.0
    spec = stats["target_passes"] * 1.0 + stats["draft_tokens"] * draft_cost
    return baseline / spec
