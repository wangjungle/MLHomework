import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
from scipy.optimize import linear_sum_assignment
import os

plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

if not os.path.exists('./output'):
    os.makedirs('./output')

def generate_data(n_samples=300):
    np.random.seed(42)
    mu_true = [np.array([1, 1]), np.array([5, 5]), np.array([8, 1])]
    sigma_true = [np.array([[1, 0.5], [0.5, 1]]), 
                  np.array([[1, -0.7], [-0.7, 1]]), 
                  np.array([[0.5, 0], [0, 0.5]])]
    weights_true = [0.3, 0.4, 0.3]
    
    X = []
    labels_true = []
    for i in range(len(weights_true)):
        samples = np.random.multivariate_normal(mu_true[i], sigma_true[i], int(n_samples * weights_true[i]))
        X.append(samples)
        labels_true.extend([i] * len(samples))
    
    return np.vstack(X), np.array(labels_true)

class GMM:
    def __init__(self, k=3, max_iter=100, tol=1e-6):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X):
        n_samples, n_features = X.shape
        
        self.weights = np.full(self.k, 1/self.k)
        self.means = X[np.random.choice(n_samples, self.k, replace=False)]
        self.covs = [np.eye(n_features) for _ in range(self.k)]
        
        log_likelihoods = []

        for i in range(self.max_iter):
            responsibilities = np.zeros((n_samples, self.k))
            for j in range(self.k):
                pdf = multivariate_normal.pdf(X, mean=self.means[j], cov=self.covs[j])
                responsibilities[:, j] = self.weights[j] * pdf
            
            sum_resp = np.sum(responsibilities, axis=1, keepdims=True)
            responsibilities /= sum_resp

            N_k = np.sum(responsibilities, axis=0)
            
            for j in range(self.k):
                self.means[j] = np.sum(responsibilities[:, j].reshape(-1, 1) * X, axis=0) / N_k[j]
                diff = X - self.means[j]
                self.covs[j] = (responsibilities[:, j].reshape(-1, 1) * diff).T @ diff / N_k[j]
                self.weights[j] = N_k[j] / n_samples

            log_likelihood = np.sum(np.log(sum_resp))
            log_likelihoods.append(log_likelihood)

            if i > 0 and abs(log_likelihood - log_likelihoods[-2]) < self.tol:
                break
                
        return log_likelihoods, responsibilities

def calculate_accuracy(true_labels, pred_labels, k):
    matrix = np.zeros((k, k))
    for i in range(len(true_labels)):
        matrix[true_labels[i], pred_labels[i]] += 1
    row_ind, col_ind = linear_sum_assignment(-matrix)
    return matrix[row_ind, col_ind].sum() / len(true_labels)

X, labels_true = generate_data()
gmm = GMM(k=3)
log_likelihoods, responsibilities = gmm.fit(X)

labels_pred = np.argmax(responsibilities, axis=1)

acc = calculate_accuracy(labels_true, labels_pred, 3)
print(f"聚类准确率: {acc:.2%}")

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(log_likelihoods)
plt.title("对数似然收敛曲线")
plt.xlabel("迭代次数")
plt.ylabel("对数似然值")

plt.subplot(1, 2, 2)
plt.scatter(X[:, 0], X[:, 1], c=labels_pred, cmap='viridis', s=30, alpha=0.7)
plt.scatter(gmm.means[:, 0], gmm.means[:, 1], c='red', marker='x', s=100, label='聚类中心')
plt.title(f"GMM 聚类结果 (准确率: {acc:.2%})")
plt.legend()

plt.tight_layout()
plt.savefig('./output/gmm_results.png')
