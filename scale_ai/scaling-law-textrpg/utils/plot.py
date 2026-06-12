import os
import torch
import numpy as np
import matplotlib.pyplot as plt

def plot_scaling_law():
    out_dir = 'weights'
    models = ['tiny', 'small', 'medium', 'large']
    
    params = []
    losses = []
    
    for m in models:
        ckpt_path = os.path.join(out_dir, f"{m}_ckpt.pt")
        if not os.path.exists(ckpt_path):
            print(f"Warning: Checkpoint for {m} not found at {ckpt_path}. Skipping.")
            continue
            
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        val_loss = checkpoint['best_val_loss']
        
        # Calculate N dynamically based on config saved in checkpoint
        config = checkpoint['config']
        n_layer = config['n_layer']
        n_embd = config['n_embd']
        
        # Approximate parameter count N ~ 12 * n_layer * n_embd^2
        # A more precise calculation can be done by loading the model, but this is sufficient for the log-log plot
        N = 12 * n_layer * (n_embd ** 2)
        
        params.append(N)
        losses.append(val_loss)
        print(f"Model: {m}, N (approx): {N}, Val Loss: {val_loss:.4f}")

    if len(params) < 2:
        print("Not enough checkpoints to plot scaling law.")
        return

    # Convert to log scale
    log_N = np.log10(params)
    log_L = np.log10(losses)

    # Linear Regression to find alpha
    slope, intercept = np.polyfit(log_N, log_L, 1)
    alpha = -slope
    
    print(f"Estimated Scaling Exponent (alpha): {alpha:.4f}")

    plt.figure(figsize=(8, 6))
    plt.scatter(params, losses, color='blue', label='Measured Loss', s=100)
    
    # Plot line of best fit
    fit_fn = lambda x: 10**(intercept) * x**(slope)
    x_vals = np.linspace(min(params)*0.8, max(params)*1.2, 100)
    plt.plot(x_vals, fit_fn(x_vals), color='red', linestyle='--', label=f'Fit (slope = {slope:.3f}, $\\alpha$ = {alpha:.3f})')
    
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Parameters (N)')
    plt.ylabel('Validation Loss (L)')
    plt.title('Scaling Law for Mini-TextRPG Models')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    
    out_plot = 'scaling_law_plot.png'
    plt.savefig(out_plot)
    print(f"Plot saved to {out_plot}")

if __name__ == "__main__":
    plot_scaling_law()
