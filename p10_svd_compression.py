import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

x = np.linspace(0, 10, 300)
y = np.linspace(0, 6, 200)
xx, yy = np.meshgrid(x, y)
A = np.sin(xx) * np.cos(yy) + xx / 10 + 0.1 * rng.normal(size=(200, 300))

m, n = A.shape
U, s, Vt = np.linalg.svd(A, full_matrices=False)

plt.figure(figsize=(6, 4))
plt.semilogy(np.arange(1, len(s) + 1), s, "o", markersize=3)
plt.xlabel("index i")
plt.ylabel("singular value sigma_i (log scale)")
plt.title("Singular values of A")
plt.grid(True)
plt.savefig("p10_singular_values.png", dpi=120, bbox_inches="tight")

ks = [1, 5, 20, 50]
fig, axes = plt.subplots(1, len(ks) + 1, figsize=(18, 3.5))
axes[0].imshow(A, cmap="gray")
axes[0].set_title("original")

for i, k in enumerate(ks):
    A_k = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
    error = np.linalg.norm(A - A_k)
    predicted = np.sqrt(np.sum(s[k:] ** 2))
    ratio = k * (m + n + 1) / (m * n)
    print(f"k = {k:2d}: ||A - A_k||_F = {error:.4f}, sqrt(sum sigma^2) = {predicted:.4f}, storage ratio = {ratio:.4f}")
    axes[i + 1].imshow(A_k, cmap="gray")
    axes[i + 1].set_title(f"k = {k}")

for ax in axes:
    ax.axis("off")
plt.savefig("p10_approximations.png", dpi=120, bbox_inches="tight")

print("||A||_2   =", np.linalg.norm(A, 2), " sigma_1 =", s[0])
print("||A||_F^2 =", np.linalg.norm(A) ** 2, " sum sigma_i^2 =", np.sum(s ** 2))
