"""
Sparse Parity — Fixed evaluation harness (DO NOT MODIFY)

This file defines the sparse parity learning problem and provides:
  - Problem instance generation (secret bit selection)
  - Training/validation data generation
  - Evaluation (accuracy on held-out data)
  - Energy proxy measurement (counting arithmetic operations)

The Problem:
  Given n-bit binary input vectors, there is a SECRET subset of k bits.
  The label is the XOR (parity) of those k secret bits.
  The learner must discover which k bits matter and learn the parity function.

Why this is hard:
  Any incomplete subset of the secret bits gives ~50% accuracy (no gradient signal).
  Standard gradient descent on neural networks struggles because the loss landscape
  is perfectly flat until you get ALL k bits right.
"""

import numpy as np
import time
import os
import json

# ============================================================================
# Problem constants — these define the difficulty
# ============================================================================
N_BITS = 50          # Total input dimensionality
K_SECRET = 5         # Number of secret parity bits (sparsity)
N_TRAIN = 10000      # Training examples
N_VAL = 2000         # Validation examples (held out, fresh each eval)
SEED_SECRET = 42     # Fixed seed for the secret — same problem every run
TIME_BUDGET = 120    # Seconds of wall-clock time for training (2 minutes)
                     # Shorter than nanoGPT's 5 min because parity is fast

# ============================================================================
# Problem instance — fixed across all experiments
# ============================================================================
_rng_secret = np.random.RandomState(SEED_SECRET)
SECRET_BITS = sorted(_rng_secret.choice(N_BITS, size=K_SECRET, replace=False).tolist())

def generate_data(n_samples, seed=None):
    """Generate (X, y) where y = XOR of X at SECRET_BITS positions.
    
    X is binary {0, 1}^N_BITS, y is binary {0, 1}.
    Uses a fresh random seed each call so validation data is never memorized.
    """
    rng = np.random.RandomState(seed)
    X = rng.randint(0, 2, size=(n_samples, N_BITS)).astype(np.float32)
    y = np.zeros(n_samples, dtype=np.float32)
    for bit in SECRET_BITS:
        y = np.logical_xor(y, X[:, bit]).astype(np.float32)
    return X, y

def evaluate(predict_fn, n_eval=N_VAL):
    """Evaluate a prediction function on fresh validation data.
    
    Args:
        predict_fn: callable that takes X (n_samples, N_BITS) float32 array
                    and returns predictions as float32 array of {0, 1} or
                    probabilities in [0, 1] (will be thresholded at 0.5)
        n_eval: number of evaluation samples
    
    Returns:
        accuracy: float in [0, 1]. Random guessing = 0.5. Perfect = 1.0.
    """
    # Use current time as seed so each eval gets fresh data
    seed = int(time.time() * 1000) % (2**31)
    X_val, y_val = generate_data(n_eval, seed=seed)
    
    preds = predict_fn(X_val)
    preds = np.array(preds, dtype=np.float32)
    
    # Threshold probabilities to binary predictions
    if preds.min() >= 0 and preds.max() <= 1:
        preds_binary = (preds >= 0.5).astype(np.float32)
    else:
        preds_binary = preds.astype(np.float32)
    
    accuracy = np.mean(preds_binary == y_val)
    return float(accuracy)

# ============================================================================
# Energy proxy — counts operations as a rough measure of compute cost
# ============================================================================
class OpCounter:
    """Simple operation counter to serve as an energy proxy.
    
    The agent's code should create one of these and call .tick(n_ops) 
    during training to track total arithmetic operations. At the end,
    the total count serves as a rough energy proxy.
    
    Alternatively, the agent can ignore this and we just use wall-clock
    time as the implicit efficiency constraint (same as original autoresearch).
    """
    def __init__(self):
        self.total_ops = 0
        self.start_time = time.time()
    
    def tick(self, n_ops=1):
        self.total_ops += n_ops
    
    def elapsed(self):
        return time.time() - self.start_time
    
    def summary(self):
        return {
            "total_ops": self.total_ops,
            "elapsed_seconds": self.elapsed(),
            "ops_per_second": self.total_ops / max(self.elapsed(), 1e-9)
        }

# ============================================================================
# Results reporting — prints in a format the agent loop can grep
# ============================================================================
def report_results(accuracy, op_counter=None, extra=None):
    """Print results in a grep-friendly format for the autoresearch loop.
    
    The agent loop will grep for lines starting with 'val_accuracy:' and
    'total_ops:' to extract results, mirroring how the original autoresearch
    greps for 'val_bpb:' and 'peak_vram_mb:'.
    """
    print(f"val_accuracy: {accuracy:.6f}")
    if op_counter is not None:
        summary = op_counter.summary()
        print(f"total_ops: {summary['total_ops']}")
        print(f"elapsed_seconds: {summary['elapsed_seconds']:.2f}")
        print(f"ops_per_second: {summary['ops_per_second']:.0f}")
    if extra:
        for k, v in extra.items():
            print(f"{k}: {v}")
    
    # Also print whether the problem was "solved" (accuracy > 0.95)
    solved = accuracy > 0.95
    print(f"solved: {solved}")

# ============================================================================
# Problem info — for the agent to read
# ============================================================================
def print_problem_info():
    """Print problem parameters so the agent knows what it's working with."""
    print("=" * 60)
    print("SPARSE PARITY PROBLEM INSTANCE")
    print("=" * 60)
    print(f"  Input dimensionality (n): {N_BITS}")
    print(f"  Secret bits (k):          {K_SECRET}")
    print(f"  Training examples:         {N_TRAIN}")
    print(f"  Validation examples:       {N_VAL}")
    print(f"  Time budget:               {TIME_BUDGET}s")
    print(f"  Secret bit positions:      [HIDDEN — the agent must discover these]")
    print(f"  Random guessing accuracy:  0.5")
    print(f"  Target accuracy:           > 0.95 (solved)")
    print("=" * 60)

if __name__ == "__main__":
    print_problem_info()
    
    # Quick sanity check: generate some data and verify labels
    X, y = generate_data(100, seed=999)
    # Verify by recomputing parity manually
    y_check = np.zeros(100, dtype=np.float32)
    for b in SECRET_BITS:
        y_check = np.logical_xor(y_check, X[:, b]).astype(np.float32)
    assert np.all(y == y_check), "Label verification failed!"
    print("Data generation sanity check passed.")
    
    # Show that random guessing gives ~50%
    def random_predictor(X):
        return np.random.randint(0, 2, size=len(X)).astype(np.float32)
    
    acc = evaluate(random_predictor)
    print(f"Random guessing accuracy: {acc:.4f} (expected ~0.5)")
