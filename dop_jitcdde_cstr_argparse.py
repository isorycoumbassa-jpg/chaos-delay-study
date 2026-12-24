#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modèle DOP en CSTR (réacteur agité continu) avec rétroaction à délai.
Version avec gestion des arguments en ligne de commande.
Conforme au protocole de Roesky, Doumbouya et Schneider (1993).

Utilisation:
  # Mode interactif
  python3 dop_jitcdde_cstr_argparse.py

  # Mode batch
  python3 dop_jitcdde_cstr_argparse.py --beta 0.06 --D 5.0 --flow 0.0010

  # Avec nohup
  nohup python3 dop_jitcdde_cstr_argparse.py --beta 0.06 --D 5.0 --flow 0.0010 > sim.log 2>&1 &
"""

import numpy as np
import matplotlib.pyplot as plt
from jitcdde import jitcdde, y, t
import os
import json
import argparse
import sys
from scipy.signal import find_peaks, welch
from scipy.spatial.distance import cdist, pdist
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PARAMÈTRES FIXES DU MODÈLE DOP (CSTR)
# ============================================================================
k2, k3, k4, k5, k6 = 800.0, 0.05, 20.0, 1.5, 0.001
a0, k7, k8 = 8.0, 0.1, 0.61
k1_fixed = 0.08

# Conditions initiales
CI_FIXES = [6.0, 150.0, 0.1, 0.1]

# ============================================================================
# PARAMÈTRES DE SIMULATION AMÉLIORÉS
# ============================================================================
dt = 0.02            # Pas de temps (s)
t_total = 100000     # Temps total (s)
t_transient = 20000  # Transitoire (s)

# Paramètres par défaut pour le CSTR (modèle DOP)
# Valeur typique : k0 ~ 0.0010 s^-1 (Olsen & Degn)
DEFAULT_FLOW = 0.0010

# Options
SAVE_FIGURES = True
USE_SVD = False
USE_RQA = False

# Paramètres pour find_peaks
PEAK_DISTANCE = 5.0
PEAK_PROMINENCE = 0.05

# Seuils pour la classification
CHAOS_LYAP_THRESHOLD = 0.005
WEAK_CHAOS_D2_THRESHOLD = 2.0
QUASIPERIODIC_D2_THRESHOLD = 1.5

# ============================================================================
# FONCTIONS DE CALCUL
# ============================================================================
def calculer_lyapunov(signal, dt, embed_dim=5, embed_delay=15, min_neighbors=20):
    N = len(signal) - (embed_dim - 1) * embed_delay
    if N < 200:
        return 0.0
    if N > 30000:
        step = N // 30000
        signal = signal[::step]
        dt = dt * step
        N = len(signal) - (embed_dim - 1) * embed_delay
    X = np.array([signal[i:i + embed_dim * embed_delay:embed_delay] for i in range(N)])
    X = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-10)
    from scipy.spatial import KDTree
    tree = KDTree(X)
    distances, indices = tree.query(X, k=min_neighbors+1)
    distances = distances[:, 1:]
    indices = indices[:, 1:]
    max_t = min(60, N // 2)
    divergence = np.zeros(max_t)
    counts = np.zeros(max_t)
    for i in range(N - max_t):
        for j_idx in indices[i]:
            if j_idx + max_t >= N:
                continue
            d0 = distances[i, np.where(indices[i] == j_idx)[0][0]]
            if d0 < 1e-10:
                continue
            for k in range(1, max_t):
                if i + k >= N or j_idx + k >= N:
                    break
                dk = np.linalg.norm(X[i+k] - X[j_idx+k])
                if dk > 1e-10:
                    divergence[k] += np.log(dk / d0)
                    counts[k] += 1
    mask = counts > 0
    if np.sum(mask) < 10:
        return 0.0
    divergence = np.divide(divergence, counts, where=mask)
    t_range = np.arange(1, max_t)[mask[1:]]
    d_range = divergence[1:][mask[1:]]
    n_points = min(20, len(t_range))
    if n_points < 5:
        return 0.0
    coeffs = np.polyfit(t_range[:n_points], d_range[:n_points], 1)
    return coeffs[0] / dt

def calculer_dimension_correlation(signal, dt, embed_dims=[4,5,6,7,8,9,10],
                                   delay=10, n_r=30):
    N = len(signal)
    if N < 500:
        return 0.0, [], False
    if N > 15000:
        step = N // 15000
        signal = signal[::step]
        dt = dt * step
    pentes = []
    for m in embed_dims:
        L = len(signal) - (m - 1) * delay
        if L < 100:
            continue
        X = np.array([signal[i:i + m * delay:delay] for i in range(L)])
        dist = pdist(X)
        if len(dist) == 0:
            continue
        r_min = np.min(dist[dist > 0]) * 0.9
        r_max = np.max(dist) * 0.3
        if r_min >= r_max:
            continue
        r = np.logspace(np.log10(r_min), np.log10(r_max), n_r)
        C = np.array([np.mean(dist < ri) for ri in r])
        mask = (C > 0.01) & (C < 0.99)
        if np.sum(mask) < 5:
            continue
        coeffs = np.polyfit(np.log10(r[mask]), np.log10(C[mask]), 1)
        pentes.append(coeffs[0])
    if not pentes:
        return 0.0, [], False
    d2 = pentes[-1]
    convergence = len(pentes) >= 3 and abs(pentes[-1] - pentes[-2]) < 0.1
    return d2, pentes, convergence

def recurrence_quantification(signal, embed_dim=3, embed_delay=10, threshold=0.15):
    N = len(signal) - (embed_dim - 1) * embed_delay
    if N < 100:
        return 0.0, 0.0, 0.0
    if N > 800:
        step = N // 800
        signal = signal[::step]
        N = len(signal) - (embed_dim - 1) * embed_delay
    X = np.array([signal[i:i + embed_dim * embed_delay:embed_delay] for i in range(N)])
    dist = cdist(X, X)
    eps = threshold * np.std(dist)
    R = (dist < eps).astype(int)
    RR = np.sum(R) / (N * N)
    diag_lengths = []
    for diag in range(-N+1, N):
        diagonal = np.diag(R, k=diag)
        diff_diag = np.diff(np.concatenate(([0], diagonal, [0])))
        starts = np.where(diff_diag == 1)[0]
        ends = np.where(diff_diag == -1)[0]
        lengths = ends - starts
        diag_lengths.extend(lengths[lengths >= 2])
    DET = np.sum(diag_lengths) / np.sum(R) if np.sum(R) > 0 else 0.0
    Lmax = max(diag_lengths) if diag_lengths else 0.0
    return RR, DET, Lmax

# ============================================================================
# FONCTIONS D'EXTRACTION
# ============================================================================
def extraire_maxima(A, t, dt):
    distance_pas = int(PEAK_DISTANCE / dt)
    peaks, properties = find_peaks(A, prominence=PEAK_PROMINENCE, distance=distance_pas)
    t_peaks = t[peaks]
    A_peaks = A[peaks]
    return peaks, t_peaks, A_peaks

def section_poincare(A_peaks, B_vals, peaks_idx):
    B_peaks = B_vals[peaks_idx]
    return A_peaks, B_peaks

def return_map(A_peaks):
    return A_peaks[:-1], A_peaks[1:]

# ============================================================================
# FONCTIONS PRINCIPALES (CSTR) - CORRIGÉES
# ============================================================================
def cycle_libre_cstr(beta, flow):
    """
    Simule le cycle libre en CSTR (sans feedback) pour calculer A_mean.
    """
    print(" [Cycle libre CSTR] ...")
    B_in = k8 / flow
    
    def dde_system():
        A = y(0)
        B = y(1)
        X = y(2)
        Y = y(3)
        
        # Termes de flux CSTR
        dA = -k1_fixed * A * B * X - k3 * A * B * Y + flow * (a0 - A)
        dB = -k1_fixed * A * B * X - k3 * A * B * Y + flow * (B_in - B)
        dX = k1_fixed * A * B * X - 2*k2*X**2 + 2*k3*A*B*Y - k4*X + k6 - flow*X
        dY = 2*k2*X**2 - k3*A*B*Y - k5*Y - flow*Y
        
        return [dA, dB, dX, dY]
    
    # [CORRECTION] Appel de la fonction qui retourne la liste
    DDE = jitcdde(dde_system())
    DDE.constant_past(CI_FIXES)
    DDE.generate_lambdas()
    DDE.step_on_discontinuities()
    
    n_points = int(t_total / dt)
    t_array = np.linspace(0, t_total, n_points)
    sol = [DDE.integrate(time) for time in t_array]
    sol = np.array(sol)
    A = sol[:, 0]
    idx = int(t_transient / dt)
    A_perm = A[idx:]
    A_av = np.mean(A_perm)
    return A_av

def simulate_with_feedback_cstr(D, beta, flow, A_av):
    """
    Simule le système CSTR avec feedback.
    """
    B_in = k8 / flow
    
    def feedback():
        alpha = (y(0, t-D) - A_av) / A_av
        return beta * alpha * y(0)
    
    def dde_system():
        A = y(0)
        B = y(1)
        X = y(2)
        Y = y(3)
        
        # Termes de flux CSTR + feedback
        dA = -k1_fixed * A * B * X - k3 * A * B * Y + flow * (a0 - A) + feedback()
        dB = -k1_fixed * A * B * X - k3 * A * B * Y + flow * (B_in - B)
        dX = k1_fixed * A * B * X - 2*k2*X**2 + 2*k3*A*B*Y - k4*X + k6 - flow*X
        dY = 2*k2*X**2 - k3*A*B*Y - k5*Y - flow*Y
        
        return [dA, dB, dX, dY]
    
    # [CORRECTION] Appel de la fonction qui retourne la liste
    DDE = jitcdde(dde_system())
    DDE.constant_past(CI_FIXES)
    DDE.generate_lambdas()
    DDE.step_on_discontinuities()
    
    n_points = int(t_total / dt)
    t_array = np.linspace(0, t_total, n_points)
    sol = []
    for time in t_array:
        try:
            sol.append(DDE.integrate(time))
        except Exception as e:
            print(f" Erreur d'intégration à t={time}: {e}")
            break
    if len(sol) < 10:
        raise RuntimeError("Intégration trop courte")
    return np.array(t_array[:len(sol)]), np.array(sol)

def analyser_resultats_cstr(t_array, sol, D, beta, flow, A_av, out_dir):
    A = sol[:, 0]
    B = sol[:, 1]
    X = sol[:, 2]
    Y = sol[:, 3]

    idx = int(t_transient / dt)
    if idx >= len(A):
        idx = len(A) // 2

    t_perm = t_array[idx:]
    A_perm = A[idx:]
    B_perm = B[idx:]
    X_perm = X[idx:]
    Y_perm = Y[idx:]

    peaks_idx, t_peaks, A_peaks = extraire_maxima(A_perm, t_perm, dt)

    if len(peaks_idx) > 5:
        periodes = np.diff(t_peaks)
        periode = np.mean(periodes)
    else:
        periode = 0.0

    lyap = calculer_lyapunov(A_perm, dt)
    d2, _, _ = calculer_dimension_correlation(A_perm, dt)
    RR, DET, _ = recurrence_quantification(A_perm)

    # Classification
    if lyap > CHAOS_LYAP_THRESHOLD and d2 > WEAK_CHAOS_D2_THRESHOLD:
        regime = "LOW_DIMENSIONAL_CHAOS"
    elif lyap > CHAOS_LYAP_THRESHOLD:
        regime = "CHAOS"
    elif d2 > QUASIPERIODIC_D2_THRESHOLD:
        regime = "QUASIPERIODIC"
    else:
        regime = "PERIODIC"

    A_poincare, B_poincare = section_poincare(A_peaks, B_perm, peaks_idx)
    A_n, A_nplus1 = return_map(A_peaks)

    # Sauvegarde des figures
    if SAVE_FIGURES and out_dir:
        os.makedirs(out_dir, exist_ok=True)

        # Série temporelle
        window_s = 500
        n_window = int(window_s / dt)
        if len(t_perm) > n_window:
            t_plot = t_perm[:n_window] - t_perm[0]
            A_plot = A_perm[:n_window]
        else:
            t_plot = t_perm - t_perm[0]
            A_plot = A_perm

        plt.figure(figsize=(12, 4))
        plt.plot(t_plot, A_plot, 'r-', linewidth=0.8)
        plt.xlabel('Time (s)')
        plt.ylabel('[O₂]')
        plt.title(f'Timeseries CSTR - D={D}s, β={beta}, flow={flow} [{regime}]')
        plt.grid(True)
        plt.savefig(os.path.join(out_dir, f'timeseries_D{D}_beta{beta}_flow{flow}.pdf'),
                    dpi=300, bbox_inches='tight')
        plt.close()

        # Spectre
        signal_center = A_perm - np.mean(A_perm)
        if len(signal_center) > 100:
            nperseg = min(1024, len(signal_center)//4)
            f, Pxx = welch(signal_center, fs=1/dt, nperseg=nperseg)
            amplitude = np.sqrt(Pxx)
            plt.figure(figsize=(10, 6))
            mask = f <= 0.2
            plt.plot(f[mask], amplitude[mask], 'k-')
            plt.xlabel('Frequency (Hz)')
            plt.ylabel('Amplitude')
            plt.title(f'Spectrum CSTR - D={D}s, β={beta}, flow={flow} [{regime}]')
            plt.grid(True)
            plt.savefig(os.path.join(out_dir, f'spectrum_D{D}_beta{beta}_flow{flow}.pdf'),
                        dpi=300, bbox_inches='tight')
            plt.close()

        # Attracteur
        plt.figure(figsize=(8, 8))
        step = max(1, len(A_perm)//5000)
        plt.plot(B_perm[::step], A_perm[::step], 'b-', linewidth=0.5, alpha=0.7)
        plt.xlabel('[NADH]')
        plt.ylabel('[O₂]')
        plt.title(f'Attractor CSTR - D={D}s, β={beta}, flow={flow} [{regime}]')
        plt.grid(True)
        plt.savefig(os.path.join(out_dir, f'attractor_D{D}_beta{beta}_flow{flow}.pdf'),
                    dpi=300, bbox_inches='tight')
        plt.close()

        # Poincaré section
        plt.figure(figsize=(8, 8))
        plt.scatter(A_poincare, B_poincare, s=2, c='black', alpha=0.5)
        plt.xlabel('A at maxima')
        plt.ylabel('B at maxima')
        plt.title(f'Poincaré section CSTR - D={D}s, β={beta}, flow={flow} [{regime}]')
        plt.grid(True)
        plt.savefig(os.path.join(out_dir, f'poincare_section_D{D}_beta{beta}_flow{flow}.pdf'),
                    dpi=300, bbox_inches='tight')
        plt.close()

        # Return map
        if len(A_n) > 10:
            plt.figure(figsize=(8, 8))
            plt.scatter(A_n, A_nplus1, s=2, c='black', alpha=0.5)
            plt.plot([min(A_n), max(A_n)], [min(A_n), max(A_n)], 'r--', linewidth=1)
            plt.xlabel('A_n')
            plt.ylabel('A_{n+1}')
            plt.title(f'Return map CSTR - D={D}s, β={beta}, flow={flow} [{regime}]')
            plt.grid(True)
            plt.savefig(os.path.join(out_dir, f'return_map_D{D}_beta{beta}_flow{flow}.pdf'),
                        dpi=300, bbox_inches='tight')
            plt.close()

    # Sauvegarde des données
    np.savez(f'data_cstr_beta{beta}_D{D}_flow{flow}.npz',
             A=A_perm, B=B_perm, X=X_perm, Y=Y_perm,
             t=t_perm,
             A_peaks=A_peaks, B_peaks=B_poincare,
             t_peaks=t_peaks,
             beta=beta, D=D, flow=flow,
             periode=periode, lyap=lyap, d2=d2,
             regime=regime, dt=dt, t_transient=t_transient)
    print(f" Données sauvegardées dans data_cstr_beta{beta}_D{D}_flow{flow}.npz")

    return periode, lyap, d2, RR, DET, regime

# ============================================================================
# FONCTION PRINCIPALE AVEC ARGPARSE
# ============================================================================
def lancer_simulation_cstr(beta, D, flow):
    """Lance une simulation CSTR complète."""
    print(f"\n" + "="*60)
    print(f"SIMULATION CSTR : β = {beta}, D = {D} s, flow = {flow}")
    print("="*60)
    print(f"dt = {dt} s, t_total = {t_total} s, transitoire = {t_transient} s")

    out_dir = f"figures_CSTR_beta{beta}_D{D}_flow{flow}"

    try:
        A_av = cycle_libre_cstr(beta, flow)
        t_arr, sol = simulate_with_feedback_cstr(D, beta, flow, A_av)
        periode, lyap, d2, RR, DET, regime = analyser_resultats_cstr(
            t_arr, sol, D, beta, flow, A_av, out_dir
        )

        result = [{
            'beta': beta,
            'D': D,
            'flow': flow,
            'periode': periode,
            'lyap': lyap,
            'd2': d2,
            'RR': RR,
            'DET': DET,
            'regime': regime
        }]
        with open(f'resultats_cstr_beta{beta}_D{D}_flow{flow}.json', 'w') as f:
            json.dump(result, f, indent=2)

        print("\n ✅ RÉSULTATS CSTR")
        print(f" Période = {periode:.1f} s")
        print(f" λ = {lyap:.6f}")
        print(f" d₂ = {d2:.3f}")
        print(f" → {regime}")
        print("="*60)

    except Exception as e:
        print(f"\n ❌ ERREUR : {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description='Simulation du modèle DOP en CSTR avec rétroaction à délai',
        epilog='Exemple: python3 dop_jitcdde_cstr_argparse.py --beta 0.06 --D 5.0 --flow 0.010'
    )
    parser.add_argument('--beta', type=float, help='Coefficient de couplage β')
    parser.add_argument('--D', type=float, help='Délai D (en secondes)')
    parser.add_argument('--flow', type=float, default=DEFAULT_FLOW,
                        help=f'Débit du CSTR (k0), défaut = {DEFAULT_FLOW}')

    args = parser.parse_args()

    if args.beta is not None and args.D is not None:
        beta = args.beta
        D = args.D
        flow = args.flow
        print(f"📌 Mode batch CSTR : β={beta}, D={D}, flow={flow}")
        lancer_simulation_cstr(beta, D, flow)
    else:
        # Mode interactif
        print("\n📌 Mode interactif CSTR")
        print("-" * 40)
        try:
            beta = float(input("Entrez β (ex: 0.0304, 0.04, 0.08) : "))
            D = float(input("Entrez D (s) (ex: 5, 10, 20, 50, 100) : "))
            flow = float(input(f"Entrez le débit flow (défaut {DEFAULT_FLOW}) : ") or DEFAULT_FLOW)
            lancer_simulation_cstr(beta, D, flow)
        except KeyboardInterrupt:
            print("\n\n⚠️  Simulation annulée.")
            sys.exit(0)
        except ValueError:
            print("\n❌ Erreur : veuillez entrer des nombres valides.")
            sys.exit(1)

if __name__ == "__main__":
    main()
