import numpy as np
from scipy.optimize import minimize
from model.ekf import run_ekf

def objective_function(theta, xt, rho, delta):
    """
    Objective function for MLE.
    theta contains the log or logit transformed parameters for unconstrained optimization.
    """
    # Transform back to constrained space
    rho_c_logit = theta[0]
    rho_c = 2.0 / (1.0 + np.exp(-rho_c_logit)) - 1.0  # (-1, 1)
    
    theta_c_logit = theta[1]
    theta_c = 2.0 / (1.0 + np.exp(-theta_c_logit)) - 1.0  # (-1, 1)
    
    sigma_g = np.exp(theta[2])  # > 0
    sigma_c = np.exp(theta[3])  # > 0
    
    rho_mu_logit = theta[4]
    rho_mu = 2.0 / (1.0 + np.exp(-rho_mu_logit)) - 1.0  # (-1, 1)
    
    sigma_mu = np.exp(theta[5])  # > 0
    
    # mu_bar doesn't strictly need transformation, but we can bound it to be > 0
    mu_bar = np.exp(theta[6])
    
    params = {
        'rho_c': rho_c,
        'theta_c': theta_c,
        'sigma_g': sigma_g,
        'sigma_c': sigma_c,
        'rho_mu': rho_mu,
        'sigma_mu': sigma_mu,
        'mu_bar': mu_bar,
        'rho': rho,
        'delta': delta
    }
    
    neg_ll, _ = run_ekf(xt, params)
    
    return neg_ll

def estimate_model(xt):
    """
    Runs MLE to find the optimal parameters.
    xt: shape (T, 2) array of [d_t, pd_t]
    """
    # Table 2 starting values (or close to them)
    # rho_c: 0.97, theta_c: 0.49, sigma_g: 0.0022, sigma_c: 0.027, rho_mu: 0.95, sigma_mu: 0.0048, mu_bar: 0.0215
    rho_c_init = 0.95
    theta_c_init = 0.50
    sigma_g_init = 0.002
    sigma_c_init = 0.025
    rho_mu_init = 0.95
    sigma_mu_init = 0.005
    mu_bar_init = 0.02
    
    # Inverse transforms
    def logit_inv(x):
        return np.log((x + 1) / (1 - x))
        
    theta_init = np.array([
        logit_inv(rho_c_init),
        logit_inv(theta_c_init),
        np.log(sigma_g_init),
        np.log(sigma_c_init),
        logit_inv(rho_mu_init),
        np.log(sigma_mu_init),
        np.log(mu_bar_init)
    ])
    
    rho = 0.96
    delta = 0.0
    
    print("Starting optimization...")
    res = minimize(
        objective_function, 
        theta_init, 
        args=(xt, rho, delta),
        method='L-BFGS-B',
        options={'disp': True, 'maxiter': 1000}
    )
    print("Optimization finished.")
    
    if not res.success:
        print("Warning: Optimization did not converge:", res.message)
        
    theta_opt = res.x
    
    # Final parameters
    params_opt = {
        'rho_c': 2.0 / (1.0 + np.exp(-theta_opt[0])) - 1.0,
        'theta_c': 2.0 / (1.0 + np.exp(-theta_opt[1])) - 1.0,
        'sigma_g': np.exp(theta_opt[2]),
        'sigma_c': np.exp(theta_opt[3]),
        'rho_mu': 2.0 / (1.0 + np.exp(-theta_opt[4])) - 1.0,
        'sigma_mu': np.exp(theta_opt[5]),
        'mu_bar': np.exp(theta_opt[6]),
        'rho': rho,
        'delta': delta
    }
    
    # Run one more time to get states
    neg_ll, filtered_states = run_ekf(xt, params_opt)
    
    return params_opt, filtered_states, neg_ll
