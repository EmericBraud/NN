import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import my_nn_engine
import os


# --- 1. Génération du "Chaos à 3 Classes" ---
def generate_triple_spiral(n_points=200):
    """Génère trois spirales entremêlées (Problème Multi-classe)."""
    n = np.sqrt(np.random.rand(n_points, 1)) * 900 * (2 * np.pi) / 360

    # Spirale 1
    d1x = -np.cos(n) * n + np.random.rand(n_points, 1) * 0.5
    d1y = np.sin(n) * n + np.random.rand(n_points, 1) * 0.5

    # Spirale 2 (Rotation 120°)
    d2x = -np.cos(n + 2.1) * n + np.random.rand(n_points, 1) * 0.5
    d2y = np.sin(n + 2.1) * n + np.random.rand(n_points, 1) * 0.5

    # Spirale 3 (Rotation 240°)
    d3x = -np.cos(n + 4.2) * n + np.random.rand(n_points, 1) * 0.5
    d3y = np.sin(n + 4.2) * n + np.random.rand(n_points, 1) * 0.5

    X = np.vstack((np.hstack((d1x, d1y)), np.hstack((d2x, d2y)), np.hstack((d3x, d3y))))
    # Classes : 0, 1, et 2
    y = np.hstack((np.zeros(n_points), np.ones(n_points), np.ones(n_points) * 2))
    return X, y


# --- 2. Préparation (On corse le Feature Engineering) ---
X, y = generate_triple_spiral(400)  # 1200 points total
scaler = MinMaxScaler(feature_range=(-1, 1))
X_scaled = scaler.fit_transform(X)


def augment_features(X_in):
    x = X_in[:, 0]
    y = X_in[:, 1]
    r = np.sqrt(x**2 + y**2)  # Rayon polaire
    theta = np.arctan2(y, x)  # Angle polaire
    return np.c_[
        X_in,
        r,
        np.sin(theta * 3),  # Aide à la périodicité angulaire
        x**2,
        y**2,
        np.sin(x * 6),
        np.sin(y * 6),
    ]


X_aug = augment_features(X_scaled)

# --- 3. Initialisation ---
# 9 entrées -> 3 sorties (One-hot encoding pour 3 classes)
nn = my_nn_engine.Network(9, 3)
epochs = 50000  # On augmente le temps de vol

print(f"--- HARD MODE : 3 Spirales | {epochs} époques ---")

# --- 4. Boucle d'entraînement ---
try:
    for epoch in range(epochs):
        total_error = 0.0
        lr = nn.get_lr()
        indices = np.random.permutation(len(X_aug))

        for i in indices:
            # Cible en One-Hot : [1,0,0], [0,1,0] ou [0,0,1]
            target = [0.0, 0.0, 0.0]
            target[int(y[i])] = 1.0

            prediction = nn.predict(X_aug[i])
            nn.train(target, lr)

            total_error += sum((t - p) ** 2 for t, p in zip(target, prediction))

        avg_error = total_error / len(X_aug)
        nn.evolve(avg_error, 0.001)

        if epoch % 500 == 0:
            print(
                f"Epoch {epoch:5} | Err: {avg_error:.5f} | Noeuds: {nn.get_node_count()} | LR: {lr:.6f}"
            )

except KeyboardInterrupt:
    print("\nExtraction du cerveau...")


# --- 5. Visualisation ---
def plot_triple_decision(nn, X_orig, y_orig):
    h = 0.04
    x_min, x_max = X_orig[:, 0].min() - 0.2, X_orig[:, 0].max() + 0.2
    y_min, y_max = X_orig[:, 1].min() - 0.2, X_orig[:, 1].max() + 0.2
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    grid_points = np.c_[xx.ravel(), yy.ravel()]
    grid_aug = augment_features(grid_points)

    Z = []
    for pt in grid_aug:
        Z.append(np.argmax(nn.predict(pt)))

    Z = np.array(Z).reshape(xx.shape)
    plt.figure(figsize=(12, 10))
    plt.contourf(
        xx, yy, Z, cmap=plt.cm.brg, alpha=0.6
    )  # brg pour 3 couleurs distinctes
    plt.scatter(
        X_orig[:, 0], X_orig[:, 1], c=y_orig, s=20, cmap=plt.cm.brg, edgecolors="k"
    )
    plt.title(f"TRIPLE SPIRAL - {nn.get_node_count()} Noeuds")
    plt.show()


plot_triple_decision(nn, X_scaled, y)
