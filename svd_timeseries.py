import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 1. Configuration du fichier cible
# Choisissons D = 264.0 (Tore) ou D = 264.05 (Chaos) pour voir la structure
dossier_donnees = "./"
D_cible = 264.0   # Modifiez à 264.05 pour voir l'implosion chaotique
nom_fichier = os.path.join(dossier_donnees, f"sim_D_{D_cible}.npz")

if not os.path.exists(nom_fichier):
    raise FileNotFoundError(f"⚠️ Fichier introuvable : {nom_fichier}")

# 2. Chargement et centrage du signal d'O2
with np.load(nom_fichier) as fichier:
    O2_signal = fichier['O2']

# Suppression du régime transitoire (60% derniers points)
debut = int(len(O2_signal) * 0.4)
O2_permanent = O2_signal[debut:]
# Centrage (soustraction de la moyenne)
O2_centre = O2_permanent - np.mean(O2_permanent)

# 3. Construction de la Matrice de Trajectoire (Matrice de Hankel)
# Fenêtre d'incorporation (embedding window). 
# Une valeur entre 10 et 50 est idéale pour capturer la géométrie du modèle DOP
taille_fenetre = 30  
N = len(O2_centre)
L = N - taille_fenetre + 1

# Création de la matrice ou chaque ligne est le signal décalé d'un pas de temps
X = np.zeros((taille_fenetre, L))
for i in range(taille_fenetre):
    X[i, :] = O2_centre[i : i + L]

# 4. Calcul de la SVD (Décomposition en Valeurs Singulières)
# X = U * S * Vt
# U contient les vecteurs propres (les modes), Vt contient les projections (PC)
U, S, Vt = np.linalg.svd(X, full_matrices=False)

# Extraction des 3 premières Composantes Principales (PC1, PC2, PC3)
# On multiplie les vecteurs singuliers par les valeurs singulières pour garder l'échelle
PC1 = U[:, 0] @ X
PC2 = U[:, 1] @ X
PC3 = U[:, 2] @ X

# 5. Tracé de l'Attracteur en 3D (PC1, PC2, PC3)
fig = plt.figure(figsize=(10, 8), dpi=100)
ax = fig.add_subplot(111, projection='3d')

# Tracé de la trajectoire
# On utilise un dégradé de couleur (Cmap) pour voir le sens d'enroulement temporel
points = ax.scatter(PC1, PC2, PC3, c=np.arange(L), cmap='viridis', s=1, alpha=0.6)

# Configuration des axes selon votre nomenclature
ax.set_title(f"Reconstruction SVD de l'espace des phases\nModèle DOP avec $D = {D_cible}$ s", 
             fontsize=12, fontweight='bold', pad=15)
ax.set_xlabel("PC1 (Mode Majeur)", fontsize=10, labelpad=10)
ax.set_ylabel("PC2 (Mode Orthogonal)", fontsize=10, labelpad=10)
ax.set_zlabel("PC3 (Harmonique)", fontsize=10, labelpad=10)

# Amélioration de la perspective visuelle
ax.view_init(elev=25, azim=45)
fig.colorbar(points, ax=ax, label="Évolution temporelle (indices)", fraction=0.03, pad=0.07)

plt.tight_layout()
plt.savefig(f"attracteur_SVD_3D_D_{D_cible}.png", dpi=300)
plt.show()

