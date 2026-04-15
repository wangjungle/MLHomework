import numpy as np
import matplotlib.pyplot as plt
import os

# 确保目录存在
if not os.path.exists('./assets'):
    os.makedirs('./assets')

plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
centers_true = np.array([[2, 2], [8, 3], [5, 8], [9, 9]])
n_samples = 200
X = []
for i in range(n_samples):
    center = centers_true[i % 4]
    point = center + np.random.randn(2) * 1.5
    X.append(point)
X = np.array(X)

K = 4
init_indices = np.random.choice(len(X), K, replace=False)
centroids = X[init_indices].copy()

def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2, axis=1))

max_iter = 100
labels = np.zeros(len(X), dtype=int)

for iteration in range(max_iter):
    distances = np.array([euclidean_distance(X, c) for c in centroids])
    new_labels = np.argmin(distances, axis=0)

    if np.all(new_labels == labels) and iteration > 0:
        print(f"收敛于第 {iteration} 次迭代")
        break
    labels = new_labels

    for k in range(K):
        members = X[labels == k]
        if len(members) > 0:
            centroids[k] = members.mean(axis=0)

colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12']
cluster_names = ['簇 1', '簇 2', '簇 3', '簇 4']

plt.figure(figsize=(7, 6))
for k in range(K):
    mask = labels == k
    plt.scatter(X[mask, 0], X[mask, 1], c=colors[k], alpha=0.6, s=30, label=cluster_names[k])
    plt.scatter(centroids[k, 0], centroids[k, 1], c=colors[k], s=250, marker='o', 
                edgecolors='black', linewidths=2, zorder=5)
plt.title('K-means 聚类结果')
plt.xlabel('特征 1')
plt.ylabel('特征 2')
plt.legend(loc='upper left', fontsize=8, ncol=2)
plt.grid(True, alpha=0.3)
plt.savefig('./output/kmeans_result.png', dpi=150, bbox_inches='tight')
plt.close()
