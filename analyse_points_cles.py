#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyse ciblée pour trois points clés :
D = 263.9, 264.0, 264.05
Génère : spectre, SVD 2D, SVD 3D, Poincaré, return map.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks
import os
import glob
import re

# ============================================================================
# PARAMÈTRES
# ============================================================================
DT = 0.02
WINDOW_STAB = 20000
N_WINDOW_SVD = 600
D_MIN_PEAKS = int(10 / DT)

# Points à analyser
POINTS = [264.05]

# ============================================================================
# FONCTIONS
# ============================================================================

def charger_donnees(fichier_npz):
    """Charge le fichier .npz et extrait la série temporelle A."""
    data = np.load(fichier_npz)
    if 'A' in data:
        A = data['A']
    else:
        raise ValueError("Aucune variable 'A' trouvée.")
    return A, data

def analyser_spectre(signal, dt, D, ax=None, titre="Spectre de Puissance (FFT)"):
    """Calcule et trace le spectre de puissance."""
    N = len(signal)
    yf = fft(signal)
    xf = fftfreq(N, dt)[:N//2]
    amplitude = 2.0/N * np.abs(yf[0:N//2])
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(xf, amplitude, color='#1f77b4', lw=1)
    ax.set_xlim(0, 0.1)
    ax.set_ylim(1e-4, 5e-1)
    #ax.set_title(f'Spectre - D={D:.2f}s', fontsize=12)
    ax.set_xlabel("Frequency (Hz)", fontsize=10)
    ax.set_ylabel("Amplitude (Log)", fontsize=10)
    ax.grid(True, alpha=0.3)
    return ax

def analyser_svd(signal, ax2d=None, ax3d=None, D=None):
    """Reconstruit l'attracteur par SVD et le trace en 2D et 3D."""
    n_window = N_WINDOW_SVD
    n_samples = len(signal) - n_window + 1
    if n_samples < 100:
        return None
    T = np.zeros((n_samples, n_window))
    for i in range(n_samples):
        T[i, :] = signal[i : i + n_window]
    
    U, S, Vt = np.linalg.svd(T, full_matrices=False)
    PC = U[:, :3] * S[:3]
    
    if ax2d is not None:
        ax2d.plot(PC[:, 0], PC[:, 1], color='#d62728', lw=0.6, alpha=0.7)
       # ax2d.set_title(f'SVD 2D - D={D:.2f}s', fontsize=12)
        ax2d.set_xlabel("PC1", fontsize=10)
        ax2d.set_ylabel("PC2", fontsize=10)
        ax2d.grid(True, alpha=0.3)
    
    if ax3d is not None:
        ax3d.plot(PC[:, 0], PC[:, 1], PC[:, 2], color='#d62728', lw=0.5, alpha=0.6)
        #ax3d.set_title(f'SVD 3D - D={D:.2f}s', fontsize=12)
        ax3d.set_xlabel("PC1", fontsize=9)
        ax3d.set_ylabel("PC2", fontsize=9)
        ax3d.set_zlabel("PC3", fontsize=9)
        ax3d.view_init(elev=20, azim=125)
    
    return PC

def analyser_poincare(PC, ax=None, D=None):
    """Calcule et trace la section de Poincaré sur le plan PC2 = 0."""
    if PC is None:
        return ax
    poincare_x = []
    poincare_z = []
    for i in range(len(PC) - 1):
        if PC[i, 1] < 0 and PC[i+1, 1] >= 0:
            weight = -PC[i, 1] / (PC[i+1, 1] - PC[i, 1])
            x_interp = PC[i, 0] + weight * (PC[i+1, 0] - PC[i, 0])
            z_interp = PC[i, 2] + weight * (PC[i+1, 2] - PC[i, 2])
            poincare_x.append(x_interp)
            poincare_z.append(z_interp)
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(poincare_x, poincare_z, color='black', s=1.5, alpha=0.8)
    #ax.set_title(f'Poincaré - D={D:.2f}s', fontsize=12)
    ax.set_xlabel("PC1", fontsize=10)
    ax.set_ylabel("PC3", fontsize=10)
    ax.grid(True, alpha=0.3)
    return ax

def analyser_return_map(signal, ax=None, D=None):
    """Calcule et trace la carte de retour des maxima."""
    peaks_indices, _ = find_peaks(signal, distance=D_MIN_PEAKS)
    maxima = signal[peaks_indices]
    if len(maxima) < 2:
        return ax
    M_n = maxima[:-1]
    M_next = maxima[1:]
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(M_n, M_next, color='#ff7f0e', s=8, alpha=0.7)
    lims = [np.min(maxima), np.max(maxima)]
    ax.plot(lims, lims, 'k--', alpha=0.5, lw=1)
    #ax.set_title(f'Return Map - D={D:.2f}s', fontsize=12)
    ax.set_xlabel("$[O_2]_{max}(n)$", fontsize=10)
    ax.set_ylabel("$[O_2]_{max}(n+1)$", fontsize=10)
    ax.grid(True, alpha=0.3)
    return ax

# ============================================================================
# GÉNÉRATION DES FIGURES POUR CHAQUE POINT
# ============================================================================

for D in POINTS:
    nom_fichier = f"data_cstr_beta0.08_D{D}_flow0.005.npz"
    if not os.path.exists(nom_fichier):
        print(f"⚠️ Fichier manquant : {nom_fichier}")
        continue
    
    print(f"\n📊 Analyse de D = {D:.2f}")
    A, data = charger_donnees(nom_fichier)
    
    # Prendre les dernières secondes stabilisées
    n_stab = int(WINDOW_STAB / DT)
    signal = A[-n_stab:] if len(A) > n_stab else A
    signal_centered = signal - np.mean(signal)
    
    # Extraire les métriques
    lyap = data['lyap'] if 'lyap' in data else None
    d2 = data['d2'] if 'd2' in data else None
    regime = data['regime'] if 'regime' in data else '?'
    print(f"  λ = {lyap:.6f}, d₂ = {d2:.3f}, {regime}")
    
    # Créer une figure avec 5 sous-graphiques
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
   # fig.suptitle(f'Analyse de D = {D:.2f}s  |  λ = {lyap:.6f}  |  d₂ = {d2:.3f}  |  {regime}', fontsize=14)
    
    # 1. Spectre
    analyser_spectre(signal_centered, DT, D, ax=axes[0, 0])
    
    # 2. SVD 2D
    PC = analyser_svd(signal_centered, ax2d=axes[0, 1], D=D)
    
    # 3. SVD 3D (remplacer axes[1,0])
    fig.delaxes(axes[1, 0])
    ax_3d = fig.add_subplot(3, 2, 3, projection='3d')
    analyser_svd(signal_centered, ax3d=ax_3d, D=D)
    
    # 4. Poincaré
    analyser_poincare(PC, ax=axes[1, 1], D=D)
    
    # 5. Return Map
    analyser_return_map(signal, ax=axes[2, 0], D=D)
    
    # 6. Métriques (texte)
    axes[2, 1].axis('off')
    info_text = (
        f"SUMMARY\n" + "━"*20 + "\n\n"
        f"Regime : {regime}\n\n"
        f"λ = {lyap:.6f}\n\n"
        f"d₂ = {d2:.3f}\n\n"
        f"Points : {len(signal)}"
    )
    axes[2, 1].text(0.1, 0.2, info_text, fontsize=12, fontfamily='monospace', transform=axes[2, 1].transAxes)
    
    plt.tight_layout()
    plt.savefig(f"analyse_D{D:.2f}.pdf", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Figure sauvegardée : analyse_D{D:.2f}.pdf")
