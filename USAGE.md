# CS336 Scaling Laws 使用指南

本项目实现了完整的神经网络scaling laws分析框架，基于Kaplan et al. (2020)和Hoffmann et al. (2022)的研究。

## 🚀 快速开始

### 安装依赖

```bash
# 使用uv安装依赖（推荐）
uv sync

# 或者使用pip
pip install -e .
```

### 基本使用示例

```python
from cs336_scaling import ScalingDataLoader, ScalingLawAnalyzer
from cs336_scaling import ScalingPredictor, ScalingVisualizer

# 1. 加载数据
loader = ScalingDataLoader("data/isoflops_curves.json")
data = loader.get_data()

# 2. 分析scaling laws
analyzer = ScalingLawAnalyzer()
results = analyzer.analyze_compute_efficiency(data)

# 3. 预测最优配置
predictor = ScalingPredictor(results)
optimal = predictor.find_optimal_parameters(compute_budget=1e19)

# 4. 可视化结果
visualizer = ScalingVisualizer()
fig = visualizer.plot_scaling_curves(data, fitted_models=results)
```

## 📚 主要功能

### 1. 数据加载和验证

```python
from cs336_scaling import ScalingDataLoader, validate_scaling_data

# 从JSON文件加载
loader = ScalingDataLoader("path/to/data.json")
data = loader.get_data()

# 数据质量验证
validation = validate_scaling_data(data)
if validation['is_valid']:
    print("数据验证通过！")
```

### 2. Scaling Law分析

```python
from cs336_scaling import ScalingLawAnalyzer

analyzer = ScalingLawAnalyzer()

# 分析不同计算预算下的效率
efficiency_results = analyzer.analyze_compute_efficiency(data)

# 单独拟合幂律模型
params = data['parameters'][data['compute_budget'] == 1e19]
losses = data['final_loss'][data['compute_budget'] == 1e19]
fit_result = analyzer.fit_power_law(params, losses, "my_model")
```

### 3. 性能预测

```python
from cs336_scaling import ScalingPredictor

predictor = ScalingPredictor(efficiency_results)

# 预测指定配置下的损失
predicted_loss = predictor.predict_loss(
    parameters=1e9, 
    compute_budget=1e19
)

# 找到最优模型大小
optimal_config = predictor.find_optimal_parameters(1e19)

# 估算达到目标损失所需的计算预算
compute_requirement = predictor.estimate_compute_requirement(target_loss=4.5)

# 生成scaling轨迹
trajectory = predictor.predict_scaling_trajectory([6e18, 1e19, 3e19])
```

### 4. 可视化分析

```python
from cs336_scaling import ScalingVisualizer

visualizer = ScalingVisualizer()

# 绘制scaling curves
fig1 = visualizer.plot_scaling_curves(
    data, 
    fitted_models=efficiency_results,
    save_path="scaling_curves.png"
)

# 计算效率分析图
fig2 = visualizer.plot_compute_efficiency(
    efficiency_results,
    save_path="compute_efficiency.png"
)

# 综合仪表板
fig3 = visualizer.create_scaling_dashboard(
    data, 
    efficiency_results,
    save_path="dashboard.png"
)
```

### 5. 模型配置生成

```python
from cs336_scaling import generate_model_configs, estimate_model_parameters

# 生成不同参数规模的模型配置
target_params = [1e8, 5e8, 1e9, 5e9]  # 100M到5B参数
configs = generate_model_configs(
    target_params, 
    scaling_strategy='balanced'
)

for config in configs:
    actual_params = estimate_model_parameters(config)
    print(f"目标: {config['target_parameters']:.0e}, "
          f"实际: {actual_params:.0e}, "
          f"层数: {config['num_layers']}, "
          f"维度: {config['d_model']}")
```

### 6. FLOPs计算

```python
from cs336_scaling import calculate_model_flops

flops_result = calculate_model_flops(
    vocab_size=50257,
    context_length=1024,
    d_model=768,
    num_layers=12,
    num_heads=12,
    d_ff=3072,
    batch_size=1,
    sequence_length=512
)

print(f"总FLOPs: {flops_result['total_flops']:.2e}")
print(f"每token FLOPs: {flops_result['flops_per_token']:.0f}")
```

## 🎯 运行示例

### 完整分析示例

```bash
# 运行完整的scaling laws分析示例
python examples/scaling_analysis_example.py
```

这个示例将：
- 加载isoflops实验数据
- 进行数据验证和分析
- 拟合scaling law模型
- 生成预测和可视化
- 保存所有结果到`outputs/`目录

### 功能测试

```bash
# 运行功能测试，验证所有模块正常工作
python tests/test_scaling_functionality.py
```

## 📊 输出文件

运行示例后，会在以下位置生成文件：

```
outputs/
├── scaling_curves.png          # Scaling curves图
├── compute_efficiency.png      # 计算效率分析图
├── scaling_dashboard.png       # 综合分析仪表板
├── analysis_results.json       # 分析结果 (JSON格式)
└── analysis_results.pkl        # 分析结果 (包含numpy数组)
```

## 🔧 高级用法

### 自定义数据格式

```python
# 加载自定义数据
custom_data = [
    {"parameters": 1e8, "compute_budget": 1e18, "final_loss": 5.5},
    {"parameters": 5e8, "compute_budget": 1e18, "final_loss": 4.8},
    # ... 更多数据
]

loader = ScalingDataLoader()
loader.load_from_list(custom_data)
data = loader.get_data()
```

### 自定义scaling策略

```python
# 使用不同的scaling策略生成模型配置
balanced_configs = generate_model_configs(
    [1e8, 1e9], 
    scaling_strategy='balanced'  # 平衡深度和宽度
)

depth_configs = generate_model_configs(
    [1e8, 1e9], 
    scaling_strategy='depth'     # 主要增加深度
)

width_configs = generate_model_configs(
    [1e8, 1e9], 
    scaling_strategy='width'     # 主要增加宽度
)
```

### 策略对比分析

```python
# 比较不同策略的性能
strategies = {
    "small_model": {"parameters": 1e8},
    "large_model": {"parameters": 1e9},
    "target_loss": {"loss_target": 4.0}
}

comparison = predictor.compare_strategies(
    compute_budget=1e19,
    strategies=strategies
)
```

## 📈 数据格式

### 输入数据格式

JSON文件应包含scaling实验结果：

```json
[
  {
    "parameters": 49999999,
    "compute_budget": 6e18,
    "final_loss": 7.192784500319437
  },
  {
    "parameters": 78730505,
    "compute_budget": 6e18,
    "final_loss": 6.750171320661809
  }
]
```

字段说明：
- `parameters`: 模型参数数量
- `compute_budget`: 计算预算 (FLOPs)
- `final_loss`: 最终训练损失

## 🛠️ 故障排除

### 常见问题

1. **导入错误**
   ```bash
   # 确保安装了所有依赖
   uv sync
   # 或者
   pip install -e .
   ```

2. **数据验证失败**
   - 检查数据格式是否正确
   - 确保没有NaN或无穷大值
   - 验证数据的单调性趋势

3. **拟合失败**
   - 增加数据点数量（建议每个预算至少5个点）
   - 检查参数范围是否合理
   - 尝试不同的初始参数

4. **可视化问题**
   ```python
   # 如果遇到字体问题，可以设置
   import matplotlib.pyplot as plt
   plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
   ```

### 调试模式

```python
import logging

# 启用详细日志
logging.basicConfig(level=logging.DEBUG)

# 这将显示详细的分析过程信息
```

## 📖 理论背景

本实现基于以下scaling laws理论：

1. **幂律关系**: L(N) = a·N^(-b) + c
   - L: 损失值
   - N: 模型参数数量
   - a, b, c: 拟合参数

2. **计算最优**: 对于固定的计算预算，存在最优的模型大小和数据大小比例

3. **Chinchilla scaling**: 模型参数和训练token应按1:1比例缩放

## 📄 许可证

本项目遵循原始CS336课程的许可条款。

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个项目！
