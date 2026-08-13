import torch
import numpy as np
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns


def draw_js_plots(all_embs, all_embs_init, js_vals, js_vals_init):
    # 将 PyTorch Tensors 转换成 numpy 数组
    all_embs_np = all_embs.numpy()
    all_embs_init_np = all_embs_init.numpy()

    # 合并两个特征向量数组
    combined_embs = np.concatenate([all_embs_np, all_embs_init_np], axis=0)

    print("Running PCA...")
    pca = PCA(n_components=50, random_state=42)
    combined_embs_pca = pca.fit_transform(combined_embs)

    print("Running t-SNE...")
    tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42, verbose=1)
    combined_embs_2d = tsne.fit_transform(combined_embs_pca)

    # 分割回原始和初始化的特征向量降维结果
    embs_2d = combined_embs_2d[:-len(all_embs_init_np), :]
    embs_init_2d = combined_embs_2d[-len(all_embs_init_np):, :]

    vmin = min(js_vals.min(), js_vals_init.min())
    vmax = max(js_vals.max(), js_vals_init.max())

    # 绘制第一张图（基于 js_vals_init）
    plt.figure(figsize=(6, 6))
    scatter1 = plt.scatter(embs_2d[:, 0], embs_2d[:, 1], c=js_vals_init, cmap='viridis', s=15, alpha=0.8)
    plt.scatter(embs_init_2d[:, 0], embs_init_2d[:, 1], color='red', s=80, edgecolor='black', linewidth=0.8, zorder=5)
    plt.xticks([])
    plt.yticks([])
    cbar1 = plt.colorbar(scatter1, fraction=0.046, pad=0.04)
    cbar1.set_label('JS divergence', rotation=270, labelpad=15, fontsize=12)
    scatter1.set_clim(vmin, vmax)
    plt.tight_layout()
    plt.savefig('js_vals_init.pdf', bbox_inches='tight')
    plt.close()

    # 绘制第二张图（基于 js_vals）
    plt.figure(figsize=(6, 6))
    scatter2 = plt.scatter(embs_2d[:, 0], embs_2d[:, 1], c=js_vals, cmap='viridis', s=15, alpha=0.8)
    plt.scatter(embs_init_2d[:, 0], embs_init_2d[:, 1], color='red', s=80, edgecolor='black', linewidth=0.8, zorder=5)
    plt.xticks([])
    plt.yticks([])
    cbar2 = plt.colorbar(scatter2, fraction=0.046, pad=0.04)
    cbar2.set_label('JS divergence', rotation=270, labelpad=15, fontsize=12)
    scatter2.set_clim(vmin, vmax)
    plt.tight_layout()
    plt.savefig('js_vals.pdf', bbox_inches='tight')
    plt.close()