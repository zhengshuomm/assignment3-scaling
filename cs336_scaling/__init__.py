"""
CS336 Scaling Laws分析包

这个包提供了全面的Transformer模型scaling laws分析工具，包括：

核心模块:
    - model: 基础Transformer语言模型实现
    - scaling_analysis: Scaling law数据分析和模型拟合
    - prediction: 基于scaling law的性能预测
    - visualization: 可视化分析结果
    - utils: 实用工具函数

主要功能:
    1. 加载和验证scaling实验数据
    2. 拟合幂律scaling models
    3. 预测模型性能和最优配置
    4. 生成丰富的可视化图表
    5. 计算模型参数和FLOPs
    6. 生成不同规模的模型配置

使用示例:
    >>> from cs336_scaling import ScalingDataLoader, ScalingLawAnalyzer
    >>> from cs336_scaling import ScalingPredictor, ScalingVisualizer
    >>> 
    >>> # 加载数据
    >>> loader = ScalingDataLoader("data/isoflops_curves.json")
    >>> data = loader.get_data()
    >>> 
    >>> # 分析scaling laws
    >>> analyzer = ScalingLawAnalyzer()
    >>> results = analyzer.analyze_compute_efficiency(data)
    >>> 
    >>> # 预测性能
    >>> predictor = ScalingPredictor(results)
    >>> optimal = predictor.find_optimal_parameters(1e19)
    >>> 
    >>> # 可视化结果
    >>> visualizer = ScalingVisualizer()
    >>> fig = visualizer.plot_scaling_curves(data, fitted_models=results)

参考资料:
    - Kaplan et al. (2020) "Scaling Laws for Neural Language Models"
    - Hoffmann et al. (2022) "Training Compute-Optimal Large Language Models"
"""

import importlib.metadata

__version__ = importlib.metadata.version("cs336-scaling")
__author__ = "CS336 Scaling Laws Team"

# 导入主要类和函数，方便用户使用
from .model import BasicsTransformerLM, TransformerBlock, FFN
from .scaling_analysis import ScalingDataLoader, ScalingLawAnalyzer
from .prediction import ScalingPredictor
from .visualization import ScalingVisualizer
from .utils import (
    calculate_model_flops,
    estimate_model_parameters,
    generate_model_configs,
    validate_scaling_data,
    save_analysis_results,
    load_analysis_results,
    format_number
)

# 定义包的公开API
__all__ = [
    # 模型相关
    'BasicsTransformerLM',
    'TransformerBlock', 
    'FFN',
    
    # 数据和分析
    'ScalingDataLoader',
    'ScalingLawAnalyzer',
    
    # 预测
    'ScalingPredictor',
    
    # 可视化
    'ScalingVisualizer',
    
    # 实用工具
    'calculate_model_flops',
    'estimate_model_parameters',
    'generate_model_configs',
    'validate_scaling_data',
    'save_analysis_results',
    'load_analysis_results',
    'format_number'
]