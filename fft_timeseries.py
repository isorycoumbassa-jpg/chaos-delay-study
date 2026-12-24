import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# 1. Configuration des fichiers et paramètres temporels
dossier_donnees = "./"  
D_cibles = [263.9, 264.0, 264.05]
couleurs = {263.9: '#1f77b4', 264.0: '#ff7f0e', 264.05: '#d62728'}
labels = {
    263.9: "D = 263.9 s (Périodique, d₂ = 0.84)",
    264.0: "D = 264.0 s (Tore instable, d₂ = 2.06)",
    264.05: "D = 264.05 s (Chaos hyperdim., d₂ = 4.94)"
}

dt_defaut = 0.1  # Pas de temps par défaut si absent du fichier .npz
plt.figure(figsize=(12, 7), dpi=100)

dict_fft = {} # Pour stocker la FFT du tore en vue de l'extraction des pics

# 2. Boucle de calcul de la FFT fenêtrée (Hann)
for D in D_cibles:
    nom_fichier = os.path.join(dossier_donnees, f"sim_D_{D}.npz")
    if not os.path.exists(nom_fichier):
        print(f"⚠️ Fichier introuvable : {nom_fichier}")
        continue
        
    with np.load(nom_fichier) as fichier:
        O2_signal = fichier['O2']
        dt = (fichier['t'] - fichier['t']) if 't' in fichier.files else dt_defaut

    # Extraction du régime permanent (60% derniers points)
    debut = int(len(O2_signal) * 0.4)
    O2_centre = O2_signal[debut:] - np.mean(O2_signal[debut:])
    
    # Application de la fenêtre de Hann et normalisation
    n = len(O2_centre)
    fenetre = np.hanning(n)
    O2_fenetre = O2_centre * fenetre
    facteur_correction = np.sqrt(np.mean(fenetre**2))
    
    # Calcul de la FFT réelle et de la PSD en dB
    fft_vals = np.fft.rfft(O2_fenetre) / (n * facteur_correction)
    fft_freqs = np.fft.rfftfreq(n, d=dt)
    psd = 20 * np.log10(np.abs(fft_vals) + 1e-12)
    
    # Stockage spécifique pour le calcul des fondamentales du Tore
    if D == 264.0:
        dict_fft['freqs'] = fft_freqs
        dict_fft['psd'] = psd
        dict_fft['vals_brutes'] = np.abs(fft_vals)
        
    # Tracé des courbes de base
    plt.plot(fft_freqs, psd, color=couleurs[D], label=labels[D], alpha=0.85, linewidth=1.2)

# 3. Extraction et annotation automatique de f1 et f2 (Uniquement pour le Tore D=264.0s)
if 'freqs' in dict_fft:
    freqs_tore = dict_fft['freqs']
    psd_tore = dict_fft['psd']
    vals_brutes = dict_fft['vals_brutes']
    
    # Détection des pics principaux sur les valeurs absolues de la FFT
    indices_pics, _ = find_peaks(vals_brutes, prominence=np.max(vals_brutes)*0.05)
    freqs_pics = freqs_tore[indices_pics]
    amps_pics = vals_brutes[indices_pics]
    
    # Tri des pics par intensité décroissante
    pics_tries = sorted(zip(freqs_pics, amps_pics), key=lambda x: x, reverse=True)
    
    # Sélection de deux fréquences distinctes (non harmoniques)
    f_dominantes = []
    for freq, amp in pics_tries:
        if freq == 0: continue
        if all(abs(freq - f_deja) > 0.005 for f_deja in f_dominantes):
            f_dominantes.append(freq)
        if len(f_dominantes) == 2: break
            
    if len(f_dominantes) == 2:
        f1, f2 = max(f_dominantes), min(f_dominantes)
        
        # Trouver la valeur exacte en dB au sommet de ces fréquences pour positionner la flèche
        idx_f1 = np.abs(freqs_tore - f1).argmin()
        idx_f2 = np.abs(freqs_tore - f2).argmin()
        psd_f1 = psd_tore[idx_f1]
        psd_f2 = psd_tore[idx_f2]
        
        # Affichage numérique dans le terminal de commande
        print("\n" + "="*55)
        print("🎯 EXTRACTION ET RETOUR NUMÉRIQUE (TORE D = 264.0 s)")
        print("="*55)
        print(f"Fréquence interne du modèle DOP (f₁)      : {f1:.5f} Hz  ({1/f1:.2f} s)")
        print(f"Fréquence de modulation du feedback (f₂) : {f2:.5f} Hz  ({1/f2:.2f} s)")
        print(f"Rapport d'incommensurabilité (f₁/f₂)      : {f1/f2:.5f}")
        print("="*55)
        
        # Annotation de f1 sur le graphique
        plt.annotate(f'$f_1$ ({f1:.4f} Hz)', xy=(f1, psd_f1), xytext=(f1 + 0.03, psd_f1 + 5),
                     arrowprops=dict(facecolor='#ff7f0e', arrowstyle="->", lw=1.5),
                     fontsize=10, fontweight='bold', color='#e65c00')
                     
        # Annotation de f2 sur le graphique
        plt.annotate(f'$f_2$ ({f2:.4f} Hz)', xy=(f2, psd_f2), xytext=(f2 + 0.03, psd_f2 + 12),
                     arrowprops=dict(facecolor='#ff7f0e', arrowstyle="->", lw=1.5),
                     fontsize=10, fontweight='bold', color='#e65c00')

# 4. Habillage de la figure aux critères d'édition scientifique
plt.title("Superposition des spectres de puissance (FFT de Hann) du modèle DOP\nTransition par rupture de tore (Feedback de Pyragas sur le débit d'$O_2$)", 
          fontsize=12, fontweight='bold', pad=15)
plt.xlabel("Fréquence $f$ (Hz)", fontsize=11, labelpad=8)
plt.ylabel("Densité Spectrale de Puissance (dB)", fontsize=11, labelpad=8)

# Fenêtrage des axes à ajuster selon les caractéristiques de votre signal chimique
plt.xlim(0, 0.5)  
plt.ylim(bottom=np.max(psd_tore) - 85, top=np.max(psd_tore) + 15)

plt.grid(True, linestyle=":", alpha=0.5)
plt.legend(loc="upper right", fontsize=10, framealpha=0.95)
plt.tight_layout()

# Sauvegarde de la figure finale haute définition
plt.savefig("superposition_fft_annotee_dop.png", dpi=300)
plt.show()

