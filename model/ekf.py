import numpy as np

def compute_Gt(g_t, mu_bar, rho, rho_c, rho_mu, theta_c, delta):
    """
    Computes the measurement Jacobian G_t evaluated at the prior state estimate g_t.
    """
    # Safeguard for exp(mu_bar) - exp(g_t) <= 0
    diff = np.exp(mu_bar) - np.exp(g_t)
    if diff <= 1e-8:
        # Penalize this state by clamping or returning a flag (handled in estimation)
        diff = 1e-8
        
    lambda_t = 1 + np.exp(g_t) / diff
    pd_g = g_t - np.log(diff)
    kappa_t = delta + mu_bar / (1 - rho * rho_mu) + pd_g - lambda_t * g_t
    
    Gt = np.zeros((2, 6))
    
    # Row 1: d_t = \tau_t + c_t
    Gt[0, 0] = 1.0  # \tau_t
    Gt[0, 2] = 1.0  # c_t
    
    # Row 2: pd_t
    Gt[1, 1] = lambda_t
    Gt[1, 2] = - (1 - rho_c) / (1 - rho * rho_c)
    Gt[1, 3] = (1 - rho) / (1 - rho * rho_c) * theta_c
    Gt[1, 4] = - 1.0 / (1 - rho * rho_mu)
    Gt[1, 5] = kappa_t
    
    return Gt

def run_ekf(xt, params):
    """
    Runs the Extended Kalman Filter over the dataset xt.
    xt: shape (T, 2) array-like of (d_t, pd_t)
    params: dict with keys ['rho_c', 'theta_c', 'sigma_g', 'sigma_c', 'rho_mu', 'sigma_mu', 'mu_bar', 'rho', 'delta']
    Returns negative log-likelihood and the filtered states.
    """
    T = xt.shape[0]
    
    rho_c = params['rho_c']
    theta_c = params['theta_c']
    sigma_g = params['sigma_g']
    sigma_c = params['sigma_c']
    rho_mu = params['rho_mu']
    sigma_mu = params['sigma_mu']
    mu_bar = params['mu_bar']
    rho = params['rho']
    delta = params['delta']
    
    # State Transition Matrix A
    A = np.zeros((6, 6))
    A[0, 0] = 1.0; A[0, 1] = 1.0
    A[1, 1] = 1.0
    A[2, 2] = rho_c; A[2, 3] = theta_c
    A[4, 4] = rho_mu; A[4, 5] = (1 - rho_mu) * mu_bar
    A[5, 5] = 1.0
    
    # Process Noise Covariance Q = C @ C.T
    C = np.zeros((6, 3))
    C[1, 0] = sigma_g
    C[2, 1] = sigma_c
    C[3, 1] = sigma_c
    C[4, 2] = sigma_mu
    Q = C @ C.T
    
    # Initialization
    # The paper says: initial states are chosen via unconditional means or a diffuse prior for non-stationary.
    # We will use a relatively diffuse prior for the non-stationary components.
    s_prior = np.zeros(6)
    s_prior[0] = xt[0, 0]  # tau_0 ~ d_0
    s_prior[1] = 0.005     # g_0 (e.g. 2% annualized / 4 = 0.5%)
    s_prior[4] = mu_bar    # mu_0 ~ mu_bar
    s_prior[5] = 1.0       # constant
    
    P_prior = np.eye(6) * 1.0
    P_prior[5, 5] = 0.0 # constant has 0 variance
    
    log_likelihood = 0.0
    filtered_states = np.zeros((T, 6))
    
    # For numerical stability if needed
    R = np.eye(2) * 1e-6 # small observation noise for numerical stability, paper implies exact identity but standard is small R
    
    for t in range(T):
        # 1. Update Gt based on prior g_t
        g_t = s_prior[1]
        
        # Guard against log(negative) in compute_Gt
        if np.exp(mu_bar) - np.exp(g_t) <= 1e-8:
            return 1e9, None # Return very large negative log-likelihood
            
        Gt = compute_Gt(g_t, mu_bar, rho, rho_c, rho_mu, theta_c, delta)
        
        # 2. Measurement Prediction
        y_pred = Gt @ s_prior
        
        # 3. Measurement Update
        y_actual = xt[t, :]
        v_t = y_actual - y_pred
        
        F_t = Gt @ P_prior @ Gt.T + R
        
        # Add tiny identity to F_t for invertibility if needed
        F_t += np.eye(2) * 1e-12
        
        # Inverse of F_t
        try:
            F_inv = np.linalg.inv(F_t)
        except np.linalg.LinAlgError:
            return 1e9, None
            
        # Kalman Gain
        K_t = P_prior @ Gt.T @ F_inv
        
        # Posterior State
        s_post = s_prior + K_t @ v_t
        s_post[5] = 1.0 # Enforce constant
        
        # Posterior Covariance
        P_post = P_prior - K_t @ Gt @ P_prior
        
        filtered_states[t, :] = s_post
        
        # Likelihood accumulation
        det_F = np.linalg.det(F_t)
        if det_F <= 0:
            return 1e9, None
        
        log_likelihood += -0.5 * (np.log(det_F) + v_t.T @ F_inv @ v_t)
        
        # 4. State Prediction for next step
        s_prior = A @ s_post
        P_prior = A @ P_post @ A.T + Q
        P_prior[5, :] = 0
        P_prior[:, 5] = 0
        
    return -log_likelihood, filtered_states
