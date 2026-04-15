import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
import os

plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK JP', 'DejaVu Sans', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

RESULTS_DIR = "output"
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

def load_mnist_data(num_samples=1000):
    mnist = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())
    X = mnist.data.numpy()[:num_samples].reshape(-1, 28*28).astype(float) / 255.0
    
    noise_factor = 0.3
    X_noisy = X + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=X.shape)
    X_noisy = np.clip(X_noisy, 0., 1.) 
    return X, X_noisy

def manual_pca(X, n_components):
    X_mean = np.mean(X, axis=0)
    X_centered = X - X_mean
    
    cov_matrix = np.cov(X_centered, rowvar=False)
    
    eigen_values, eigen_vectors = np.linalg.eigh(cov_matrix)
    
    idx = np.argsort(eigen_values)[::-1]
    eigen_vectors = eigen_vectors[:, idx]
    eigen_values = eigen_values[idx]
    
    components = eigen_vectors[:, :n_components]
    
    X_pca = np.dot(X_centered, components)
    
    X_reconstructed = np.dot(X_pca, components.T) + X_mean
    
    return X_reconstructed, eigen_values

def evaluate_results(original, noisy, denoised, evals, k):
    n_display = 5 

    fig_comp, axes = plt.subplots(3, n_display, figsize=(12, 7))
    plt.suptitle(f"PCA 降噪效果对比 (主成分数 k={k})", fontsize=16)
    
    for i in range(n_display):
        axes[0, i].imshow(original[i].reshape(28, 28), cmap='gray')
        if i == 0: axes[0, i].set_ylabel("原始图像", fontsize=12)
        axes[0, i].axis('off')

        axes[1, i].imshow(noisy[i].reshape(28, 28), cmap='gray')
        if i == 0: axes[1, i].set_ylabel("加噪图像", fontsize=12)
        axes[1, i].axis('off')

        axes[2, i].imshow(denoised[i].reshape(28, 28), cmap='gray')
        if i == 0: axes[2, i].set_ylabel(f"降噪图像 (k={k})", fontsize=12)
        axes[2, i].axis('off')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    comp_filename = os.path.join(RESULTS_DIR, f"pca_comparison_k{k}.png")
    fig_comp.savefig(comp_filename)

    corr = np.corrcoef(original.flatten(), denoised.flatten())[0, 1]
    mse = np.mean((original - denoised) ** 2)
    psnr = 10 * np.log10(1.0**2 / mse)
    
    print(f"量化指标:")
    print(f"全数据相关系数: {corr:.4f}")
    print(f"峰值信噪比 (PSNR): {psnr:.2f} dB")

    cumulative_variance = np.cumsum(evals) / np.sum(evals)
    target_variance = 0.95
    components_at_95 = np.argmax(cumulative_variance >= target_variance) + 1

    fig_var = plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(evals) + 1), cumulative_variance, marker='o', markersize=3, label='累计方差贡献率')
    plt.axvline(x=k, color='r', linestyle='--', label=f'当前主成分数 k={k}')
    plt.axhline(y=target_variance, color='g', linestyle='--', label=f'{target_variance*100}% 信息保留线')
    
    plt.title("特征值累计方差贡献率分析", fontsize=14)
    plt.xlabel("主成分数量", fontsize=12)
    plt.ylabel("累积比例", fontsize=12)
    plt.grid(True)
    plt.legend()
    
    var_filename = os.path.join(RESULTS_DIR, "pca_variance_ratio.png")
    fig_var.savefig(var_filename)
    print(f"当前 k={k} 时的保留信息比例: {cumulative_variance[k-1]:.2%}")
    print(f"若要保留 {target_variance*100}% 信息，需要 {components_at_95} 个主成分。")

n_components_test = 50 

X_original, X_noisy = load_mnist_data()
X_denoised, eigenvalues = manual_pca(X_noisy, n_components_test)
evaluate_results(X_original, X_noisy, X_denoised, eigenvalues, n_components_test)
