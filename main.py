"""Run the speculative decoding experiments.

Trains a "large" target n-gram model and two drafters (a generic weak one and
a tuned one distilled from the target's own outputs), then measures acceptance
length and modeled speedup across draft block sizes, plus an empirical check
that speculation does not change the output distribution.
"""

import numpy as np

from specdec import (
    NgramLM,
    autoregressive_decode,
    modeled_speedup,
    speculative_decode,
)

BASE_TEXT = (
    "the decoder produces one token at a time because each token depends on "
    "the tokens before it. every step must read the full set of model weights "
    "from memory, and for a large model that read dominates the step time. "
    "the compute units sit idle while gigabytes of weights stream in, so the "
    "cost of a step barely changes when the step checks several tokens "
    "instead of one. speculation exploits that slack. a small draft model "
    "guesses a short block of tokens, and the large model checks the whole "
    "block in a single pass. every guess the large model agrees with becomes "
    "nearly free throughput, while a wrong guess only wastes the cheap "
    "drafting work past the first miss. the quality of the drafter decides "
    "everything: a drafter tuned on the target's own outputs survives longer "
    "before the first miss, and a longer survival means more tokens per pass "
    "and a higher speedup. "
)
CORPUS = BASE_TEXT * 6
PROMPT = "the decoder "


def build_models(rng):
    vocab = sorted(set(CORPUS))
    target = NgramLM(order=4, vocab=vocab).fit(CORPUS)

    # Generic drafter: tiny context, trained on the same corpus.
    draft_weak = NgramLM(order=1, vocab=vocab).fit(CORPUS)

    # Tuned drafter: distilled on text the target itself generates, the same
    # trick used to push acceptance length up in production systems.
    distill = "".join(
        target.generate(PROMPT, 400, rng) for _ in range(8)
    )
    draft_tuned = NgramLM(order=3, vocab=vocab).fit(CORPUS + distill)
    return target, draft_weak, draft_tuned


def sweep(target, drafters, rng, max_new=600):
    print(f"{'drafter':<10} {'k':>3} {'accept len':>11} {'speedup (modeled)':>18}")
    print("-" * 46)
    for name, draft in drafters.items():
        for k in (1, 2, 4, 8, 16):
            _, stats = speculative_decode(target, draft, PROMPT, max_new, k, rng)
            print(
                f"{name:<10} {k:>3} {stats['acceptance_length']:>11.2f} "
                f"{modeled_speedup(stats):>17.2f}x"
            )
        print("-" * 46)


def distribution_check(target, draft, rng, trials=3000):
    """Speculative decoding should match the target's own distribution."""
    counts_base = np.zeros(len(target.vocab))
    counts_spec = np.zeros(len(target.vocab))
    for _ in range(trials):
        text, _ = autoregressive_decode(target, PROMPT, 1, rng)
        counts_base[target.index[text[len(PROMPT)]]] += 1
        text, _ = speculative_decode(target, draft, PROMPT, 1, 4, rng)
        counts_spec[target.index[text[len(PROMPT)]]] += 1
    p = counts_base / trials
    q = counts_spec / trials
    tv = 0.5 * np.abs(p - q).sum()
    print(f"total variation distance over {trials} single-token draws: {tv:.3f}")
    print("(small values ~ sampling noise: the two decoders agree in distribution)")


def main():
    rng = np.random.default_rng(7)
    target, draft_weak, draft_tuned = build_models(rng)

    print("=== acceptance length and speedup vs draft block size ===")
    sweep(target, {"generic": draft_weak, "tuned": draft_tuned}, rng)

    print("\n=== sample output (tuned drafter, k=8) ===")
    text, stats = speculative_decode(target, draft_tuned, PROMPT, 240, 8, rng)
    print(text[len(PROMPT):len(PROMPT) + 200] + "...")
    print(
        f"\nproduced {stats['produced']} tokens with only "
        f"{stats['target_passes']} target passes "
        f"(acceptance length {stats['acceptance_length']:.2f})"
    )

    print("\n=== exactness check ===")
    distribution_check(target, draft_weak, rng)


if __name__ == "__main__":
    main()
