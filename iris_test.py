import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import my_nn_engine
import os


# --- 1. Définition de la fonction de génération ---
def generate_spiral_data(n_points=200):
    """Génère deux spirales entremêlées."""
    n = np.sqrt(np.random.rand(n_points, 1)) * 780 * (2 * np.pi) / 360
    d1x = -np.cos(n) * n + np.random.rand(n_points, 1) * 0.5
    d1y = np.sin(n) * n + np.random.rand(n_points, 1) * 0.5
    X = np.vstack((np.hstack((d1x, d1y)), np.hstack((-d1x, -d1y))))
    y = np.hstack((np.zeros(n_points), np.ones(n_points)))
    return X, y


# --- 2. Préparation des données ---
X, y = generate_spiral_data(300)  # Plus de points pour un gradient plus lisse
scaler = MinMaxScaler(feature_range=(-1, 1))  # -1 à 1 est vital pour ReLU
X_scaled = scaler.fit_transform(X)


# Création des caractéristiques augmentées (Feature Engineering)
def augment_features(X_in):
    # Ajoute x^2, y^2, sin(x*3), sin(y*3)
    x = X_in[:, 0]
    y = X_in[:, 1]
    return np.c_[X_in, x**2, y**2, np.sin(x * 3), np.sin(y * 3)]


X_aug = augment_features(X_scaled)

# --- 3. Initialisation du réseau ---
# 6 entrées : [x, y, x², y², sin(x), sin(y)] -> 2 sorties
nn = my_nn_engine.Network(6, 2)
epochs = 30000

print(f"--- Début de l'entraînement : {epochs} époques ---")

# --- 4. Boucle d'entraînement ---
try:
    for epoch in range(epochs):
        total_error = 0.0
        lr_dynamique = nn.get_lr()

        # Mélange des indices
        indices = np.random.permutation(len(X_aug))

        for i in indices:
            target = [1.0, 0.0] if y[i] == 0 else [0.0, 1.0]

            # On passe X_aug[i] qui contient les 6 features
            prediction = nn.predict(X_aug[i])
            nn.train(target, lr_dynamique)

            total_error += sum((t - p) ** 2 for t, p in zip(target, prediction))

        avg_error = total_error / len(X_aug)
        nn.evolve(avg_error, 0.001)

        if epoch % 500 == 0:
            print(
                f"Epoch {epoch:5} | Err: {avg_error:.5f} | Noeuds: {nn.get_node_count()} | Temp(LR): {lr_dynamique:.6f}"
            )

except KeyboardInterrupt:
    print("\nInterrompu par l'utilisateur.")

# --- 5. Sauvegarde ---
nn.save("spiral_brain.nn")
nn.export_graphviz("spiral_viz.dot")


# --- 6. Visualisation ---
def plot_decision_boundary(nn, X_orig, y_orig):
    h = 0.03
    x_min, x_max = X_orig[:, 0].min() - 0.2, X_orig[:, 0].max() + 0.2
    y_min, y_max = X_orig[:, 1].min() - 0.2, X_orig[:, 1].max() + 0.2
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    # Points de la grille
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    # On doit augmenter la grille de la même manière que l'entraînement !
    grid_aug = augment_features(grid_points)

    Z = []
    for pt in grid_aug:
        res = nn.predict(pt)
        Z.append(np.argmax(res))

    Z = np.array(Z).reshape(xx.shape)

    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, cmap=plt.cm.Spectral, alpha=0.8)
    plt.scatter(
        X_orig[:, 0],
        X_orig[:, 1],
        c=y_orig,
        s=40,
        cmap=plt.cm.Spectral,
        edgecolors="black",
    )
    plt.title(f"Spirale - {nn.get_node_count()} Noeuds - Neutral Fusion Architecture")
    plt.savefig("decision_boundary.png")
    print("Image 'decision_boundary.png' générée.")
    plt.show()


plot_decision_boundary(nn, X_scaled, y)
