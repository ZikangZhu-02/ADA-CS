import matplotlib.pyplot as plt
import numpy as np

# === 请在此处填入你的实际 CSS 数值 ===
# 格式: [w-a, w-d, a-w, a-d, d-w, d-a]
css_before = [0.2941, 0.0037, 0.1305, 0.0918, 0.0083, 0.3015]   # 迁移前的 CSS 值（示例）
css_after  = [0.1698, 0.0000, 0.0681, 0.0006, 0.0048, 0.1671]   # 迁移后的 CSS 值（示例）

# 任务名称
tasks = ['w--a', 'w--d', 'a--w', 'a--d', 'd--w', 'd--a']

# 设置柱状图位置
x = np.arange(len(tasks))  # 0, 1, 2, 3, 4, 5
width = 0.35  # 柱子宽度

# 创建图形
fig, ax = plt.subplots(figsize=(10, 6))

# 绘制柱子
bars1 = ax.bar(x - width/2, css_before, width, label='Before Adaptation', color='#1f77b4')
bars2 = ax.bar(x + width/2, css_after,  width, label='After Adaptation',  color='#ff7f0e')

# 添加数值标签（可选）
for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{height:.2f}', ha='center', va='bottom', fontsize=9)

for bar in bars2:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{height:.2f}', ha='center', va='bottom', fontsize=9)

# 设置坐标轴
ax.set_xlabel('Transfer Tasks', fontsize=12)
ax.set_ylabel('Concept Shift Severity (CSS)', fontsize=12)
ax.set_title('Concept Shift Severity Before and After Adaptation on Office-31', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(tasks)
ax.set_ylim(0, 0.4)

# 添加网格线（仅水平）
ax.yaxis.grid(True, linestyle='--', alpha=0.6)

# 添加图例
ax.legend()

# 紧凑布局
plt.tight_layout()

# 保存或显示
plt.savefig('office31_css_comparison.png', dpi=300, bbox_inches='tight')
plt.show()