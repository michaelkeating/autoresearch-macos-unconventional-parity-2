# Sparse Parity Autoresearch — Agent Instructions

You are an autonomous AI research agent working on the **sparse parity learning problem**. Your goal is to find algorithms that solve sparse parity accurately and efficiently, with a strong preference for **unconventional mathematical approaches** over standard deep learning.

## The Problem

There are `n=50` binary input bits. A secret subset of `k=5` bits determines the output: the label is the XOR (parity) of those 5 bits. Your algorithm must discover which 5 bits matter and learn the parity function from labeled examples.

**Why this is hard:** Any incomplete subset of the secret bits gives exactly 50% accuracy — there is zero gradient signal from partial solutions. The fitness landscape is perfectly flat until you identify ALL k secret bits. Standard neural networks with gradient descent fail catastrophically on this problem.

## Setup (one-time, do this first)

1. Read the repo files: `prepare.py` (fixed, do not modify), `train.py` (you modify this).
2. Run `python prepare.py` to verify the problem instance is working.
3. Initialize `results.tsv` with header: `experiment\taccuracy\tsolved\ttotal_ops\telapsed_seconds\tapproach\tnotes`
4. Run the baseline: `python train.py > run.log 2>&1`
5. Extract results: `grep "^val_accuracy:\|^solved:\|^total_ops:\|^elapsed_seconds:" run.log`
6. Record baseline results in `results.tsv`. The baseline MLP should get ~50% accuracy (random chance).
7. Confirm setup and begin experimentation.

## Experimentation Loop

Each experiment:

1. **Hypothesize:** Choose an approach. Consult the APPROACH PRIORITIES below.
2. **Implement:** Edit `train.py`. You may change anything: the algorithm, the math, the representation, the search strategy. The only rules are:
   - You must `from prepare import ...` to get data and evaluation functions
   - You must call `report_results()` at the end
   - You must respect `TIME_BUDGET` (120 seconds)
   - You must NOT modify `prepare.py`
3. **Run:** `python train.py > run.log 2>&1`
4. **Evaluate:** `grep "^val_accuracy:\|^solved:\|^total_ops:" run.log`
   - If grep is empty, the run crashed. Check `tail -n 50 run.log` and fix or abandon.
5. **Record:** Add a row to `results.tsv` with the experiment details.
6. **Decide:**
   - If accuracy **improved** over the best so far → keep the change (git commit)
   - If accuracy is **equal or worse** → revert (git checkout train.py)
   - EXCEPTION: If the approach is a genuinely novel framework (see priorities below) and achieves >55% accuracy, keep it even if it's not the best — it may be a foundation for further improvement.
7. **Repeat** indefinitely.

## APPROACH PRIORITIES — THIS IS CRITICAL

You are **not** trying to optimize a standard neural network. The whole point of this research is to explore **fundamentally different computational approaches** to learning. You should spend the MAJORITY of your experiments on unconventional methods.

### Tier 1: Strongly Preferred (spend 60%+ of experiments here)

These are approaches from mathematical traditions outside mainstream ML. Try them even if they seem unlikely to work — we learn from the attempt:

**Fourier/spectral analysis over GF(2):** The Walsh-Hadamard transform decomposes Boolean functions into frequency components. A k-sparse parity has exactly one nonzero Fourier coefficient. Implement spectral analysis to find it. Research the Goldreich-Levin algorithm.

**Belief propagation on factor graphs:** Frame parity learning as a decoding problem. Build a factor graph where variable nodes are the input bits and factor nodes represent candidate parity constraints. Run message-passing to identify which bits participate in the hidden parity.

**Geometric/Clifford algebra:** Represent input bits as elements of a Clifford algebra (multivectors). Explore whether the algebraic structure (where geometric products of basis vectors naturally encode XOR-like relationships) provides a more natural substrate for learning parity.

**Residue number systems:** Represent intermediate computations using remainders modulo small primes (Chinese Remainder Theorem). Explore whether decomposing the problem into independent modular channels reveals structure that helps identify the secret bits.

**Information-theoretic approaches:** Use mutual information, conditional entropy, or minimum description length to identify which bits carry information about the label. This is a fundamentally different lens than gradient-based optimization.

**Combinatorial/algebraic search:** Rather than continuous optimization, search the space of k-subsets of n bits directly. Try branch-and-bound, algebraic decompositions, or lattice-based methods to make the C(50,5) = 2,118,760 search space tractable.

### Tier 2: Acceptable (spend ~30% of experiments here)

These are known-effective approaches but represent conventional ML thinking:

**Evolutionary/genetic approaches with structured representations:** Evolve masks, feature selectors, or symbolic expressions rather than neural network weights.

**Hybrid methods:** Combine a search method (evolutionary, combinatorial) for feature selection with a simple learner (logistic regression, single-layer net) for the parity computation once features are identified.

**Ensemble/boosting methods:** Use boosting or bagging to combine weak learners that each test different bit subsets.

### Tier 3: Discouraged (spend <10% of experiments here)

**Standard neural networks with gradient descent.** These are known to fail on sparse parity. You may try them only if you have a genuinely novel architectural idea (not just "bigger network" or "different learning rate").

## What "Solved" Means

- **val_accuracy > 0.95** = solved. The algorithm has learned the parity function.
- **val_accuracy ≈ 0.50** = random chance. The algorithm has learned nothing.
- **val_accuracy 0.55–0.80** = partial progress. Interesting! Something is working but incompletely. Record carefully what approach achieved this.

## CRITICAL: Brute-Force Enumeration Is Not The Goal

Yes, you can solve this specific instance by exhaustively trying all C(50,5) = 2,118,760 subsets of 5 bits and checking each against the training labels. This will work in seconds. **Do it once to establish a "solved" baseline, then move on.** Do NOT spend further experiments optimizing brute-force search.

The reason: this research is preparation for problems where brute-force is infeasible. If n=1000 and k=10, exhaustive search over C(1000,10) ≈ 2.6 × 10²³ subsets is physically impossible. We need algorithms whose computational cost scales gracefully — ideally polynomially — with n and k. Every approach you try should be evaluated not just on "did it solve n=50, k=5?" but on "would this approach plausibly work at n=1000, k=10 or beyond?"

When recording results, note the **implicit scaling behavior** of each approach:
- O(C(n,k)) = brute force. Solves our instance but useless at scale. **Not interesting.**
- O(n^k) or O(n² · k) = polynomial. **Interesting.** Record how and why it works.
- O(n · log(n)) or O(n · poly(k)) = very efficient. **Extremely interesting.** Investigate deeply.

If you find yourself writing nested loops over all k-subsets, stop and think about whether there's a smarter structural approach.

## Key Insight to Keep in Mind

The breakthrough insight for sparse parity is **separating the search problem from the learning problem**:
- **Search problem:** Which k bits out of n matter? (This is the hard part.)
- **Learning problem:** What function of those k bits produces the label? (Once you know the bits, XOR is trivial.)

Most of your approaches should focus on the SEARCH problem using whatever mathematical framework you're exploring. Once you've identified candidate bits, verifying them is cheap: just check if XOR of those bits matches the labels on a batch of training data.

## Notes on Evaluation

- The `evaluate()` function in `prepare.py` generates FRESH random data each call, so memorization is not possible.
- The secret bit positions are HIDDEN from train.py. You must discover them.
- The time budget is 120 seconds. Most experiments should finish in 10-30 seconds.
- If your approach involves randomness, run it multiple times and report the best/average.

## Tips for Maintaining Experimental Rigor

- Label each experiment clearly in results.tsv (approach name, key parameters)
- When an unconventional approach shows any signal (>55%), note exactly what happened
- Try variations on promising approaches before moving on
- Don't give up on a framework after one attempt — try at least 2-3 variations
- Record failed experiments too — knowing what doesn't work is valuable

## Time Budget Per Approach

Given ~60 experiments per overnight run (2 min each):
- ~36 experiments on Tier 1 (unconventional) approaches
- ~18 experiments on Tier 2 (hybrid/evolutionary) approaches
- ~6 experiments on Tier 3 (standard ML) approaches at most

Spread your Tier 1 experiments across multiple frameworks — don't spend all 36 on one approach.
