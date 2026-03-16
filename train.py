"""
Sparse Parity Solver — Baseline (AGENT MODIFIES THIS FILE)

This is the file the autoresearch agent edits to try different approaches
to learning the sparse parity function defined in prepare.py.

The agent can change ANYTHING in this file:
  - The learning algorithm (neural net, evolutionary, combinatorial, etc.)
  - The architecture (layers, activations, width, depth)
  - The optimizer (SGD, Adam, custom)
  - The training loop structure
  - The representation of inputs
  - Literally anything, as long as it:
      1. Imports from prepare.py for data and evaluation
      2. Respects the TIME_BUDGET 
      3. Prints results via prepare.report_results()

Current baseline: A simple 2-layer MLP trained with Adam.
Expected performance: ~50% accuracy (random chance) because standard
gradient descent cannot find sparse parity without special structure.
This is intentionally a weak baseline to give the agent room to explore.
"""

import numpy as np
import time

# Import the fixed evaluation harness — do not modify prepare.py
from prepare import (
    N_BITS, K_SECRET, N_TRAIN, N_VAL, TIME_BUDGET,
    generate_data, evaluate, report_results, OpCounter
)

# ============================================================================
# Approach: Simple MLP with backpropagation
# ============================================================================

def sigmoid(x):
    """Numerically stable sigmoid."""
    return np.where(x >= 0,
                    1 / (1 + np.exp(-x)),
                    np.exp(x) / (1 + np.exp(x)))

def sigmoid_deriv(s):
    """Derivative of sigmoid given sigmoid output s."""
    return s * (1 - s)

class SimpleMLP:
    """A minimal 2-layer MLP for binary classification.
    
    Architecture: input(N_BITS) -> hidden(128) -> hidden(64) -> output(1)
    Activation: sigmoid (chosen for simplicity, not optimality)
    Loss: binary cross-entropy
    """
    def __init__(self, input_dim, hidden1=128, hidden2=64, lr=0.01):
        # Xavier initialization
        self.W1 = np.random.randn(input_dim, hidden1).astype(np.float32) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden1, dtype=np.float32)
        self.W2 = np.random.randn(hidden1, hidden2).astype(np.float32) * np.sqrt(2.0 / hidden1)
        self.b2 = np.zeros(hidden2, dtype=np.float32)
        self.W3 = np.random.randn(hidden2, 1).astype(np.float32) * np.sqrt(2.0 / hidden2)
        self.b3 = np.zeros(1, dtype=np.float32)
        self.lr = lr
    
    def forward(self, X):
        """Forward pass. Returns (output, cache) for backprop."""
        self.z1 = X @ self.W1 + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)
        self.z3 = self.a2 @ self.W3 + self.b3
        self.a3 = sigmoid(self.z3)
        return self.a3.flatten()
    
    def backward(self, X, y, output):
        """Backprop and weight update."""
        m = len(y)
        
        # Output layer gradient
        d3 = (output - y).reshape(-1, 1)  # BCE gradient through sigmoid
        dW3 = self.a2.T @ d3 / m
        db3 = np.mean(d3, axis=0)
        
        # Hidden layer 2
        d2 = (d3 @ self.W3.T) * sigmoid_deriv(self.a2)
        dW2 = self.a1.T @ d2 / m
        db2 = np.mean(d2, axis=0)
        
        # Hidden layer 1
        d1 = (d2 @ self.W2.T) * sigmoid_deriv(self.a1)
        dW1 = X.T @ d1 / m
        db1 = np.mean(d1, axis=0)
        
        # Update weights
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
    
    def predict(self, X):
        """Predict labels (no gradient tracking needed)."""
        z1 = X @ self.W1 + self.b1
        a1 = sigmoid(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = sigmoid(z2)
        z3 = a2 @ self.W3 + self.b3
        a3 = sigmoid(z3)
        return (a3.flatten() >= 0.5).astype(np.float32)

# ============================================================================
# Training loop
# ============================================================================

def train():
    # Setup
    counter = OpCounter()
    X_train, y_train = generate_data(N_TRAIN, seed=0)
    
    model = SimpleMLP(input_dim=N_BITS, hidden1=128, hidden2=64, lr=0.01)
    
    batch_size = 256
    epoch = 0
    best_accuracy = 0.0
    
    print(f"Starting training with time budget: {TIME_BUDGET}s")
    print(f"Approach: 2-layer MLP with backpropagation")
    print(f"Architecture: {N_BITS} -> 128 -> 64 -> 1")
    print(f"This baseline is expected to achieve ~50% (random chance)")
    print()
    
    while counter.elapsed() < TIME_BUDGET:
        epoch += 1
        
        # Shuffle training data each epoch
        perm = np.random.permutation(N_TRAIN)
        X_shuffled = X_train[perm]
        y_shuffled = y_train[perm]
        
        epoch_loss = 0.0
        n_batches = 0
        
        for i in range(0, N_TRAIN, batch_size):
            if counter.elapsed() >= TIME_BUDGET:
                break
            
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]
            
            # Forward pass
            output = model.forward(X_batch)
            
            # Compute loss (binary cross-entropy)
            eps = 1e-7
            loss = -np.mean(y_batch * np.log(output + eps) + 
                          (1 - y_batch) * np.log(1 - output + eps))
            epoch_loss += loss
            n_batches += 1
            
            # Backward pass
            model.backward(X_batch, y_batch, output)
            
            # Count operations (rough estimate)
            # Forward: ~2 * (50*128 + 128*64 + 64*1) multiply-adds per sample
            # Backward: ~same
            ops_per_sample = 2 * 2 * (N_BITS * 128 + 128 * 64 + 64 * 1)
            counter.tick(ops_per_sample * len(X_batch))
        
        # Evaluate periodically
        if epoch % 10 == 0 or counter.elapsed() >= TIME_BUDGET:
            accuracy = evaluate(model.predict)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
            avg_loss = epoch_loss / max(n_batches, 1)
            print(f"Epoch {epoch:4d} | Loss: {avg_loss:.4f} | "
                  f"Val Acc: {accuracy:.4f} | Best: {best_accuracy:.4f} | "
                  f"Time: {counter.elapsed():.1f}s")
    
    # Final evaluation
    final_accuracy = evaluate(model.predict, n_eval=5000)
    
    print()
    print("=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    
    report_results(
        accuracy=final_accuracy,
        op_counter=counter,
        extra={
            "approach": "mlp_backprop_baseline",
            "epochs": epoch,
            "best_val_accuracy": f"{best_accuracy:.6f}",
        }
    )

if __name__ == "__main__":
    train()
