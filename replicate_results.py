import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from data.preprocessing import load_and_preprocess_shiller
from model.estimation import estimate_model

def main():
    print("Loading and preprocessing data...")
    df = load_and_preprocess_shiller()
    
    # Extract observations
    xt = df[['d', 'pd']].values
    
    print(f"Data loaded. Shape: {xt.shape}")
    
    print("Estimating model (this may take a minute)...")
    params_opt, filtered_states, neg_ll = estimate_model(xt)
    
    print("\n" + "="*40)
    print("Replication of Table 2: Parameter Estimates")
    print("="*40)
    print(f"rho_c   : {params_opt['rho_c']:.4f}")
    print(f"theta_c : {params_opt['theta_c']:.4f}")
    print(f"sigma_g : {params_opt['sigma_g']*100:.4f} (x100)")
    print(f"sigma_c : {params_opt['sigma_c']:.4f}")
    print(f"rho_mu  : {params_opt['rho_mu']:.4f}")
    print(f"sigma_mu: {params_opt['sigma_mu']:.4f}")
    print(f"mu_bar  : {params_opt['mu_bar']:.4f}")
    print("="*40)
    print(f"Negative Log-Likelihood: {neg_ll:.4f}")
    
    # Plotting filtered states (Replication of Figure 3)
    dates = df['date']
    
    tau_t = filtered_states[:, 0]
    g_t = filtered_states[:, 1]
    c_t = filtered_states[:, 2]
    mu_t = filtered_states[:, 4]
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 15))
    
    # (A) Quarterly Trend growth
    axes[0].plot(dates, g_t * 100, label='Trend growth (%)', color='red')
    axes[0].set_title('(A) Quarterly Trend growth')
    axes[0].set_ylabel('Quarterly Trend growth (%)')
    
    # (B) Trend
    axes[1].plot(dates, df['d'], label='Dividends', color='grey', alpha=0.5)
    axes[1].plot(dates, tau_t, label='Trend (In-Sample)', color='red')
    axes[1].set_title('(B) Trend')
    axes[1].set_ylabel('Log cash flows')
    axes[1].legend()
    
    # (C) Cycle
    axes[2].plot(dates, c_t, label='In-Sample', color='red')
    axes[2].set_title('(C) Cycle')
    axes[2].set_ylabel('Log cash flows')
    
    plt.tight_layout()
    plt.savefig('figure_3_replication.png')
    print("\nSaved Figure 3 replication to figure_3_replication.png")

if __name__ == "__main__":
    # Ensure plots directory or just save to root
    main()
