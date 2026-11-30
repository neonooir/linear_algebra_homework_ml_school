import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

C = np.array([[3.0, 1.5], [1.5, 1.0]])
X = rng.multivariate_normal([2, -1], C, size=500)
N = X.shape[0]

X = X - X.mean(axis=0)

S = X.T @ X / N
lam, Q = np.linalg.eigh(S)
lam = lam[::-1]
Q = Q[:, ::-1]

U, s, Vt = np.linalg.svd(X, full_matrices=False)
V = Vt.T

print("eigenvalues of S:      ", lam)
print("sigma_i^2 / N:         ", s ** 2 / N)
print("eigenvectors of S (columns):\n", Q)
print("right singular vectors (columns):\n", V)
print("|q_i . v_i| (should be 1):", np.abs(np.sum(Q * V, axis=0)))

lam_C, Q_C = np.linalg.eigh(C)
print("eigenvalues of C:      ", lam_C[::-1])
print("eigenvectors of C (columns):\n", Q_C[:, ::-1])

explained = lam[0] / np.sum(lam)
print("variance explained by PC1:", explained)

plt.figure(figsize=(6, 6))
plt.scatter(X[:, 0], X[:, 1], s=8, alpha=0.5)
for i in range(2):
    d = np.sqrt(lam[i]) * Q[:, i]
    plt.arrow(0, 0, d[0], d[1], width=0.05, color="red")
plt.axis("equal")
plt.title(f"Data and principal directions (PC1 explains {explained:.1%})")
plt.savefig("p11_directions.png", dpi=120, bbox_inches="tight")

q1 = Q[:, 0]
z = X @ q1
X_proj = np.outer(z, q1)
error = np.mean(np.sum((X - X_proj) ** 2, axis=1))
print("average reconstruction error:", error, " lambda_2 =", lam[1])

plt.figure(figsize=(6, 6))
plt.scatter(X[:, 0], X[:, 1], s=8, alpha=0.3, label="data")
plt.scatter(X_proj[:, 0], X_proj[:, 1], s=8, color="red", label="projection onto PC1")
plt.axis("equal")
plt.legend()
plt.savefig("p11_projection.png", dpi=120, bbox_inches="tight")

X10 = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 10))
X10 = X10 + 0.05 * rng.normal(size=(500, 10))
X10 = X10 - X10.mean(axis=0)
S10 = X10.T @ X10 / X10.shape[0]
lam10 = np.linalg.eigh(S10)[0][::-1]
print("10 eigenvalues:", np.round(lam10, 4))

plt.figure(figsize=(6, 4))
plt.semilogy(np.arange(1, 11), lam10, "o-")
plt.xlabel("index i")
plt.ylabel("eigenvalue lambda_i (log scale)")
plt.title("Eigenvalues of the covariance matrix (10-dim data)")
plt.grid(True)
plt.savefig("p11_eigenvalues_10d.png", dpi=120, bbox_inches="tight")
