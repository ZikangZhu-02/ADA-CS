import matplotlib.pyplot as plt
import numpy as np
# 添加图例
from matplotlib.patches import Patch

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
# 数据集和对应的CSS值
datasets = {
    'Digits': [('MNIST-SVHN', 1.693)],
    'Office-31': [
        ('W-A', 1.785), ('W-D', 0.000),
        ('A-W', 0.520), ('A-D', 0.792),
        ('D-W', 0.000), ('D-A', 1.204)
    ],
    'Office-Home RSUT': [
        ('Clipart_RS->Product_UT', 2.275), ('Clipart_RS->RealWorld_UT', 2.140),
        ('Product_RS->Clipart_UT',  1.974), ('Product_RS->RealWorld_UT', 1.154),
        ('RealWorld_RS->Clipart_UT', 1.973), ('RealWorld_RS->Product_UT', 1.390)
    ],
    'DomainNet': [
        ('C-P', 3.430), ('C-S', 3.327),
        ('P-R', 3.347), ('S-P', 3.766)
    ]
}

colors = {
    'Digits': '#1f77b4',
    'Office-31': '#2ca02c',
    'Office-Home RSUT': '#d62728',
    'DomainNet': '#ff7f0e'
}
tasks = []
css_values = []
color_list = []

for key, value in datasets.items():
    for task, css in value:
        tasks.append(task)
        css_values.append(css)
        color_list.append(colors[key])

plt.figure(figsize=(15, 6))

# 绘制柱状图
bar_positions = np.arange(len(css_values))
bars = plt.bar(bar_positions, css_values, color=color_list)

# 在每个柱子顶部添加数值标签
for i, (pos, value) in enumerate(zip(bar_positions, css_values)):
    plt.text(
        pos, value + 0.05,            # 稍微上移避免覆盖柱顶
        f'{value:.3f}',               # 保留三位小数
        ha='center', va='bottom',
        fontsize=9,
        color='black',
        weight='bold'
    )

# 添加虚线分隔符
lines = [len(datasets['Digits']), len(datasets['Digits']) + len(datasets['Office-31']),
         len(datasets['Digits']) + len(datasets['Office-31']) + len(datasets['Office-Home RSUT'])]
for line in lines:
    plt.axvline(x=line - 0.5, color="gray", linestyle="--")

# 添加标签
plt.xlabel('Transfer tasks', fontsize=16)
plt.ylabel('concept shift severity(CSS)', fontsize=16)
# plt.title('不同迁移任务上的CSS指标')

# 处理x轴标签旋转并调整显示
plt.xticks(bar_positions, tasks, rotation=30, ha='right')

legend_elements = [Patch(facecolor=colors[name], label=name, edgecolor='black') for name in datasets.keys()]
plt.legend(
    handles=legend_elements,
    fontsize=14,               # 图例文字大小
    loc='upper right',
    frameon=True,
    fancybox=True,
    shadow=True,
    ncol=1,
    handlelength=1.5,          # 色块长度
    handletextpad=0.8          # 色块与文字间距
)

# 调整布局以适应较大的标签
plt.tight_layout()

plt.savefig("css_bars.pdf")
# 显示图表
plt.show()