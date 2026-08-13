import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.linear_model import LinearRegression


def plot_weight_correlation(proxy_weights, true_weights, title="Weight Correlation", xlabel="Proxy Weights",
                            ylabel="True Weights"):
    """
    绘制代理权重和真实权重之间的相关性散点图，并添加拟合曲线。

    参数:
        proxy_weights (list or np.array): 代理权重列表或数组。
        true_weights (list or np.array): 真实权重列表或数组。
        title (str): 图表标题。
        xlabel (str): x轴标签。
        ylabel (str): y轴标签。
    """
    # 转换为numpy数组以方便计算
    proxy_weights = np.array(proxy_weights)
    true_weights = np.array(true_weights)

    # 创建图形和坐标轴
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=proxy_weights, y=true_weights, alpha=0.6)

    # 拟合线性回归模型并预测
    model = LinearRegression()
    model.fit(proxy_weights.reshape(-1, 1), true_weights)
    predictions = model.predict(proxy_weights.reshape(-1, 1))

    # 绘制拟合曲线
    plt.plot(proxy_weights, predictions, color="red")

    # 设置图表信息
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)

    plt.savefig("css_plots.pdf")
    # 显示图表
    plt.show()


# 示例数据调用
# proxy_weights = [/* 插入代理权重数据 */]
# true_weights = [/* 插入真实权重数据 */]
# plot_weight_correlation(proxy_weights, true_weights)