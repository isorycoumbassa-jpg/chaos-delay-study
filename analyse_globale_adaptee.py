#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline d'analyse non linéaire - Version adaptée pour publication.
Génère des figures séparées pour chaque analyse.
Usage : python3 analyse_globale_adaptee.py [fichier.npz]
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks
import sys
import os

# =============================================================================
# PARAMÈTRES
# =============================================================================
DT = 0.02  # Pas de temps d'enregistrement
WINDOW_STAB = 20000  # Dernières secondes à analyser (régime stabilisé)
N_WINDOW_SVD = 600  # Fenêtre pour la SVD (en pas)
D_MIN_PEAKS = int(10 / DT)  # Distance minimale entre les pics

# =============================================================================
# FONCTIONS
# =============================================================================

def charger_donnees(fichier_npz):
    """Charge le fichier .npz et extrait la série temporelle A."""
    data = np.load(fichier_npz)
    if 'A' in data:
        O2 = data['A']
    elif 'signal' in data:
        O2 = data['signal'][:, 0] if data['signal'].shape[1] > 0 else data['signal'][:, 1]
    else:
        raise ValueError("Aucune variable 'A' ou 'signal' trouvée dans le fichier.")
    return O2, data

def analyser_spectre(signal, dt, ax=None, titre="Spectre de Puissance (FFT)"):
    """Calcule et trace le spectre de puissance."""
    N = len(signal)
    yf = fft(signal)
    xf = fftfreq(N, dt)[:N//2]
    amplitude = 2.0/N * np.abs(yf[0:N//2])
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(xf, amplitude, color='#1f77b4', lw=1)
    ax.set_xlim(0, 0.1)  # Focus sur les basses fréquences
    # 🔥 Forcer les limites de l'axe Y pour zoomer sur la partie utile
    ax.set_ylim(1e-4, 5e-1)
    ax.set_title(titre, fontsize=14, fontweight='bold')
    ax.set_xlabel("Fréquence (Hz)", fontsize=12)
    ax.set_ylabel("Amplitude (Log)", fontsize=12)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    return ax

def analyser_svd(signal, ax2d=None, ax3d=None, titre_2d="Attracteur SVD (PC1 vs PC2)", titre_3d="Attracteur SVD 3D"):
    """Reconstruit l'attracteur par SVD et le trace en 2D et 3D."""
    n_window = N_WINDOW_SVD
    n_samples = len(signal) - n_window + 1
    if n_samples < 100:
        print(f"⚠️  Pas assez de points pour la SVD")
        return None
    T = np.zeros((n_samples, n_window))
    for i in range(n_samples):
        T[i, :] = signal[i : i + n_window]
    
    U, S, Vt = np.linalg.svd(T, full_matrices=False)
    PC = U[:, :3] * S[:3]  # Coordonnées principales
    
    if ax2d is not None:
        ax2d.plot(PC[:, 0], PC[:, 1], color='#d62728', lw=0.8, alpha=0.7)
        ax2d.set_title(titre_2d, fontsize=14, fontweight='bold')
        ax2d.set_xlabel("PC1", fontsize=12)
        ax2d.set_ylabel("PC2", fontsize=12)
        ax2d.grid(True, ls=":", alpha=0.5)
    
    if ax3d is not None:
        ax3d.plot(PC[:, 0], PC[:, 1], PC[:, 2], color='#d62728', lw=0.6, alpha=0.8)
        ax3d.set_title(titre_3d, fontsize=14, fontweight='bold')
        ax3d.set_xlabel("PC1", fontsize=10, labelpad=5)
        ax3d.set_ylabel("PC2", fontsize=10, labelpad=5)
        ax3d.set_zlabel("PC3", fontsize=10, labelpad=5)
        ax3d.view_init(elev=20, azim=125)
        ax3d.grid(True, alpha=0.3)
    
    return PC

def analyser_poincare(PC, ax=None, titre="Section de Poincaré (PC2 = 0)"):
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
    ax.set_title(titre, fontsize=14, fontweight='bold')
    ax.set_xlabel("PC1", fontsize=12)
    ax.set_ylabel("PC3", fontsize=12)
    ax.grid(True, ls=":", alpha=0.5)
    return ax

def analyser_return_map(signal, ax=None, titre="Application de Premier Retour (Return Map)"):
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
    ax.set_title(titre, fontsize=14, fontweight='bold')
    ax.set_xlabel("$[O_2]_{max}(n)$", fontsize=12)
    ax.set_ylabel("$[O_2]_{max}(n+1)$", fontsize=12)
    ax.grid(True, ls=":", alpha=0.5)
    return ax

def generer_figures_separees(fichier_npz):
    """Génère des figures séparées pour chaque analyse."""
    O2, data = charger_donnees(fichier_npz)
    n_stab = int(WINDOW_STAB / DT)
    signal = O2[-n_stab:] if len(O2) > n_stab else O2
    signal_centered = signal - np.mean(signal)
    base = os.path.basename(fichier_npz).replace('.npz', '')
    
    # 1. Spectre
    fig, ax = plt.subplots(figsize=(10, 6))
    analyser_spectre(signal_centered, DT, ax=ax)
    plt.tight_layout()
    plt.savefig(f"spectre_{base}.pdf", bbox_inches='tight')
    print(f"  ✅ spectre_{base}.pdf")
    plt.close()
    
    # 2. SVD 2D
    fig, ax = plt.subplots(figsize=(10, 8))
    PC = analyser_svd(signal_centered, ax2d=ax)
    plt.tight_layout()
    plt.savefig(f"svd_2d_{base}.pdf", bbox_inches='tight')
    print(f"  ✅ svd_2d_{base}.pdf")
    plt.close()
    
    # 3. SVD 3D
    fig = plt.figure(figsize=(10, 8))
    ax_3d = fig.add_subplot(111, projection='3d')
    analyser_svd(signal_centered, ax3d=ax_3d)
    plt.tight_layout()
    plt.savefig(f"svd_3d_{base}.pdf", bbox_inches='tight')
    print(f"  ✅ svd_3d_{base}.pdf")
    plt.close()
    
    # 4. Poincaré
    fig, ax = plt.subplots(figsize=(10, 8))
    analyser_poincare(PC, ax=ax)
    plt.tight_layout()
    plt.savefig(f"poincare_{base}.pdf", bbox_inches='tight')
    print(f"  ✅ poincare_{base}.pdf")
    plt.close()
    
    # 5. Return Map
    fig, ax = plt.subplots(figsize=(10, 8))
    analyser_return_map(signal, ax=ax)
    plt.tight_layout()
    plt.savefig(f"returnmap_{base}.pdf", bbox_inches='tight')
    print(f"  ✅ returnmap_{base}.pdf")
    plt.close()

# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python3 analyse_globale_adaptee.py [fichier.npz]")
        sys.exit(1)
    
    fichier = sys.argv[1]
    if not os.path.exists(fichier):
        print(f"❌ Fichier {fichier} introuvable.")
        sys.exit(1)
    
    print(f"📊 Analyse de {fichier}")
    generer_figures_separees(fichier)
    print("✅ Pipeline terminé.")
