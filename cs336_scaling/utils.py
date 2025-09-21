"""
Scaling Laws实用工具模块

本模块提供了各种实用工具函数，用于支持scaling laws分析，包括：
1. 模型配置生成
2. 数据处理和转换
3. 性能评估工具
4. 文件I/O操作
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

logger = logging.getLogger(__name__)


def calculate_model_flops(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    batch_size: int = 1,
    sequence_length: Optional[int] = None
) -> Dict[str, float]:
    """
    计算Transformer模型的FLOPs（浮点运算次数）
    
    参数:
        vocab_size: int
            词汇表大小
        context_length: int
            上下文长度
        d_model: int
            模型维度
        num_layers: int
            层数
        num_heads: int
            注意力头数
        d_ff: int
            前馈网络隐藏层维度
        batch_size: int
            批次大小
        sequence_length: Optional[int]
            序列长度，如果为None则使用context_length
    
    返回:
        Dict[str, float]: 包含各个组件和总FLOPs的字典
    """
    if sequence_length is None:
        sequence_length = context_length
    
    # 基本计算量
    seq_len = sequence_length
    
    # 嵌入层 FLOPs（通常忽略，因为相对较小）
    embedding_flops = 0
    
    # 每个Transformer层的FLOPs
    # 1. 多头注意力
    # Query, Key, Value投影: 3 * seq_len * d_model * d_model
    qkv_projection_flops = 3 * seq_len * d_model * d_model
    
    # 注意力计算: seq_len * seq_len * d_model
    attention_computation_flops = seq_len * seq_len * d_model
    
    # 输出投影: seq_len * d_model * d_model
    output_projection_flops = seq_len * d_model * d_model
    
    attention_flops_per_layer = qkv_projection_flops + attention_computation_flops + output_projection_flops
    
    # 2. 前馈网络
    # 第一个线性层: seq_len * d_model * d_ff
    ffn_first_linear = seq_len * d_model * d_ff
    # 第二个线性层: seq_len * d_ff * d_model
    ffn_second_linear = seq_len * d_ff * d_model
    # GELU激活函数（近似）: seq_len * d_ff
    ffn_activation = seq_len * d_ff
    
    ffn_flops_per_layer = ffn_first_linear + ffn_second_linear + ffn_activation
    
    # 每层总FLOPs
    flops_per_layer = attention_flops_per_layer + ffn_flops_per_layer
    
    # 所有层的FLOPs
    total_transformer_flops = num_layers * flops_per_layer
    
    # 最终的语言建模头
    # 输出投影: seq_len * d_model * vocab_size
    lm_head_flops = seq_len * d_model * vocab_size
    
    # 总FLOPs（每个样本）
    total_flops_per_sample = embedding_flops + total_transformer_flops + lm_head_flops
    
    # 乘以批次大小
    total_flops = batch_size * total_flops_per_sample
    
    return {
        'embedding_flops': embedding_flops * batch_size,
        'attention_flops_per_layer': attention_flops_per_layer * batch_size,
        'ffn_flops_per_layer': ffn_flops_per_layer * batch_size,
        'flops_per_layer': flops_per_layer * batch_size,
        'transformer_flops': total_transformer_flops * batch_size,
        'lm_head_flops': lm_head_flops * batch_size,
        'total_flops': total_flops,
        'flops_per_token': total_flops / (batch_size * seq_len) if seq_len > 0 else 0
    }


def generate_model_configs(
    parameter_targets: List[float],
    base_config: Optional[Dict] = None,
    scaling_strategy: str = 'balanced'
) -> List[Dict]:
    """
    生成不同参数数量的模型配置
    
    参数:
        parameter_targets: List[float]
            目标参数数量列表
        base_config: Optional[Dict]
            基础配置，如果为None则使用默认配置
        scaling_strategy: str
            缩放策略：'balanced'（平衡）、'depth'（增加深度）、'width'（增加宽度）
    
    返回:
        List[Dict]: 模型配置列表
    """
    logger.info(f"生成 {len(parameter_targets)} 个模型配置，策略: {scaling_strategy}")
    
    # 默认基础配置
    if base_config is None:
        base_config = {
            'vocab_size': 50257,
            'context_length': 1024,
            'd_model': 768,
            'num_layers': 12,
            'num_heads': 12,
            'd_ff': 3072,
            'attn_pdrop': 0.1,
            'residual_pdrop': 0.1
        }
    
    configs = []
    
    for target_params in parameter_targets:
        config = base_config.copy()
        
        # 根据策略调整配置
        if scaling_strategy == 'balanced':
            config = _scale_balanced(config, target_params)
        elif scaling_strategy == 'depth':
            config = _scale_depth(config, target_params)
        elif scaling_strategy == 'width':
            config = _scale_width(config, target_params)
        else:
            raise ValueError(f"不支持的缩放策略: {scaling_strategy}")
        
        # 验证配置
        actual_params = estimate_model_parameters(config)
        config['estimated_parameters'] = actual_params
        config['target_parameters'] = target_params
        config['parameter_ratio'] = actual_params / target_params
        
        configs.append(config)
        
        logger.debug(f"目标: {target_params:.2e}, 实际: {actual_params:.2e}, "
                    f"比率: {actual_params/target_params:.3f}")
    
    return configs


def estimate_model_parameters(config: Dict) -> int:
    """
    估算模型参数数量
    
    参数:
        config: Dict
            模型配置字典
    
    返回:
        int: 估算的参数数量
    """
    vocab_size = config['vocab_size']
    context_length = config['context_length']
    d_model = config['d_model']
    num_layers = config['num_layers']
    d_ff = config['d_ff']
    
    # 嵌入层参数
    token_embedding_params = vocab_size * d_model
    position_embedding_params = context_length * d_model
    
    # 每个Transformer层的参数
    # 多头注意力：4个线性层（Q, K, V, O）
    attention_params_per_layer = 4 * d_model * d_model
    
    # 前馈网络：2个线性层
    ffn_params_per_layer = d_model * d_ff + d_ff * d_model
    
    # 层归一化：每层2个LayerNorm，每个有d_model个参数（仅权重，无偏置）
    layernorm_params_per_layer = 2 * d_model
    
    # 每层总参数
    params_per_layer = attention_params_per_layer + ffn_params_per_layer + layernorm_params_per_layer
    
    # 所有层的参数
    transformer_params = num_layers * params_per_layer
    
    # 最终层归一化
    final_layernorm_params = d_model
    
    # 语言建模头（与token embedding共享权重，所以不重复计算）
    lm_head_params = 0  # vocab_size * d_model (但通常与embedding共享)
    
    # 总参数数量
    total_params = (token_embedding_params + position_embedding_params + 
                   transformer_params + final_layernorm_params + lm_head_params)
    
    return total_params


def _scale_balanced(config: Dict, target_params: float) -> Dict:
    """平衡缩放策略：同时调整深度和宽度"""
    base_params = estimate_model_parameters(config)
    scale_factor = (target_params / base_params) ** 0.5
    
    new_config = config.copy()
    
    # 调整层数和模型维度
    new_config['num_layers'] = max(1, int(config['num_layers'] * scale_factor))
    new_config['d_model'] = _round_to_multiple(int(config['d_model'] * scale_factor), 64)
    
    # 保持头数与d_model的比例
    head_dim = new_config['d_model'] // config['num_heads']
    new_config['num_heads'] = max(1, new_config['d_model'] // max(64, head_dim))
    
    # 调整FFN维度（通常是d_model的4倍）
    new_config['d_ff'] = new_config['d_model'] * 4
    
    return new_config


def _scale_depth(config: Dict, target_params: float) -> Dict:
    """深度缩放策略：主要增加层数"""
    base_params = estimate_model_parameters(config)
    
    # 计算需要的层数
    params_per_layer = _calculate_params_per_layer(config)
    embedding_params = config['vocab_size'] * config['d_model'] + config['context_length'] * config['d_model']
    
    target_transformer_params = target_params - embedding_params
    target_layers = max(1, int(target_transformer_params / params_per_layer))
    
    new_config = config.copy()
    new_config['num_layers'] = target_layers
    
    return new_config


def _scale_width(config: Dict, target_params: float) -> Dict:
    """宽度缩放策略：主要增加模型维度"""
    base_params = estimate_model_parameters(config)
    
    # 近似计算所需的d_model
    # 大部分参数来自于d_model相关的计算
    scale_factor = (target_params / base_params) ** 0.5
    
    new_config = config.copy()
    new_config['d_model'] = _round_to_multiple(int(config['d_model'] * scale_factor), 64)
    
    # 调整头数
    head_dim = new_config['d_model'] // config['num_heads']
    new_config['num_heads'] = max(1, new_config['d_model'] // max(64, head_dim))
    
    # 调整FFN维度
    new_config['d_ff'] = new_config['d_model'] * 4
    
    return new_config


def _calculate_params_per_layer(config: Dict) -> int:
    """计算每层的参数数量"""
    d_model = config['d_model']
    d_ff = config['d_ff']
    
    attention_params = 4 * d_model * d_model
    ffn_params = d_model * d_ff + d_ff * d_model
    layernorm_params = 2 * d_model
    
    return attention_params + ffn_params + layernorm_params


def _round_to_multiple(value: int, multiple: int) -> int:
    """将值四舍五入到指定倍数"""
    return max(multiple, ((value + multiple // 2) // multiple) * multiple)


def save_analysis_results(
    results: Dict,
    file_path: Union[str, Path],
    format: str = 'json'
) -> None:
    """
    保存分析结果到文件
    
    参数:
        results: Dict
            分析结果字典
        file_path: Union[str, Path]
            保存路径
        format: str
            保存格式：'json' 或 'pickle'
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"保存分析结果到: {file_path}")
    
    try:
        if format == 'json':
            # 转换numpy数组为列表
            json_results = _convert_numpy_to_json(results)
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(json_results, f, indent=2, ensure_ascii=False)
        
        elif format == 'pickle':
            with open(file_path, 'wb') as f:
                pickle.dump(results, f)
        
        else:
            raise ValueError(f"不支持的保存格式: {format}")
        
        logger.info("分析结果保存成功")
        
    except Exception as e:
        logger.error(f"保存分析结果时出错: {e}")
        raise


def load_analysis_results(
    file_path: Union[str, Path],
    format: str = 'json'
) -> Dict:
    """
    从文件加载分析结果
    
    参数:
        file_path: Union[str, Path]
            文件路径
        format: str
            文件格式：'json' 或 'pickle'
    
    返回:
        Dict: 加载的分析结果
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    logger.info(f"加载分析结果从: {file_path}")
    
    try:
        if format == 'json':
            with open(file_path, 'r', encoding='utf-8') as f:
                results = json.load(f)
            # 转换回numpy数组
            results = _convert_json_to_numpy(results)
        
        elif format == 'pickle':
            with open(file_path, 'rb') as f:
                results = pickle.load(f)
        
        else:
            raise ValueError(f"不支持的文件格式: {format}")
        
        logger.info("分析结果加载成功")
        return results
        
    except Exception as e:
        logger.error(f"加载分析结果时出错: {e}")
        raise


def _convert_numpy_to_json(obj: Any) -> Any:
    """将numpy对象转换为JSON可序列化的对象"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: _convert_numpy_to_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_numpy_to_json(item) for item in obj]
    else:
        return obj


def _convert_json_to_numpy(obj: Any) -> Any:
    """将JSON对象转换回numpy对象（在合适的地方）"""
    if isinstance(obj, dict):
        # 检查是否应该转换为numpy数组
        if 'parameters' in obj and isinstance(obj['parameters'], list):
            obj['parameters'] = np.array(obj['parameters'])
        if 'compute_budget' in obj and isinstance(obj['compute_budget'], list):
            obj['compute_budget'] = np.array(obj['compute_budget'])
        if 'final_loss' in obj and isinstance(obj['final_loss'], list):
            obj['final_loss'] = np.array(obj['final_loss'])
        
        return {k: _convert_json_to_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_json_to_numpy(item) for item in obj]
    else:
        return obj


def create_experiment_plan(
    compute_budgets: List[float],
    parameter_ranges: Dict[str, Tuple[float, float]],
    num_points_per_budget: int = 8
) -> Dict[str, List]:
    """
    创建scaling实验计划
    
    参数:
        compute_budgets: List[float]
            计算预算列表
        parameter_ranges: Dict[str, Tuple[float, float]]
            每个预算对应的参数范围
        num_points_per_budget: int
            每个预算下的实验点数量
    
    返回:
        Dict[str, List]: 实验计划
    """
    logger.info(f"创建scaling实验计划，{len(compute_budgets)}个预算，每个{num_points_per_budget}个点")
    
    experiment_plan = {
        'experiments': [],
        'summary': {
            'total_experiments': 0,
            'compute_budgets': compute_budgets,
            'points_per_budget': num_points_per_budget
        }
    }
    
    experiment_id = 0
    
    for compute_budget in compute_budgets:
        budget_key = f"{compute_budget:.0e}"
        
        if budget_key in parameter_ranges:
            min_params, max_params = parameter_ranges[budget_key]
        else:
            # 使用默认范围
            min_params = compute_budget ** 0.25 * 1e6
            max_params = compute_budget ** 0.5 * 1e6
        
        # 在对数空间中均匀分布参数
        param_points = np.logspace(
            np.log10(min_params),
            np.log10(max_params),
            num_points_per_budget
        )
        
        for params in param_points:
            # 生成模型配置
            configs = generate_model_configs([params])
            if configs:
                config = configs[0]
                
                experiment = {
                    'experiment_id': experiment_id,
                    'compute_budget': compute_budget,
                    'target_parameters': params,
                    'model_config': config,
                    'estimated_parameters': config['estimated_parameters'],
                    'status': 'planned'
                }
                
                experiment_plan['experiments'].append(experiment)
                experiment_id += 1
    
    experiment_plan['summary']['total_experiments'] = len(experiment_plan['experiments'])
    
    logger.info(f"实验计划创建完成，共 {experiment_id} 个实验")
    
    return experiment_plan


def validate_scaling_data(data: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    验证scaling数据的质量和一致性
    
    参数:
        data: Dict[str, np.ndarray]
            包含parameters, compute_budget, final_loss的数据
    
    返回:
        Dict[str, Any]: 验证结果
    """
    logger.info("开始验证scaling数据")
    
    validation_results = {
        'is_valid': True,
        'issues': [],
        'warnings': [],
        'statistics': {}
    }
    
    required_fields = ['parameters', 'compute_budget', 'final_loss']
    
    # 检查必需字段
    for field in required_fields:
        if field not in data:
            validation_results['issues'].append(f"缺少必需字段: {field}")
            validation_results['is_valid'] = False
    
    if not validation_results['is_valid']:
        return validation_results
    
    # 检查数据长度一致性
    lengths = [len(data[field]) for field in required_fields]
    if len(set(lengths)) > 1:
        validation_results['issues'].append(f"数据长度不一致: {dict(zip(required_fields, lengths))}")
        validation_results['is_valid'] = False
        return validation_results
    
    n_points = lengths[0]
    validation_results['statistics']['total_points'] = n_points
    
    # 检查数据有效性
    for field in required_fields:
        values = data[field]
        
        # 检查是否有NaN或无穷大
        if np.any(~np.isfinite(values)):
            validation_results['issues'].append(f"{field}包含NaN或无穷大值")
            validation_results['is_valid'] = False
        
        # 检查是否有负值（对于参数数量和损失不应该有负值）
        if field in ['parameters', 'final_loss'] and np.any(values <= 0):
            validation_results['issues'].append(f"{field}包含非正值")
            validation_results['is_valid'] = False
        
        # 统计信息
        validation_results['statistics'][field] = {
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'unique_values': len(np.unique(values))
        }
    
    # 检查scaling趋势的合理性
    unique_budgets = np.unique(data['compute_budget'])
    
    for budget in unique_budgets:
        mask = data['compute_budget'] == budget
        params = data['parameters'][mask]
        losses = data['final_loss'][mask]
        
        if len(params) < 2:
            continue
        
        # 检查是否大致符合scaling law趋势（参数越多，损失越小）
        sorted_indices = np.argsort(params)
        sorted_params = params[sorted_indices]
        sorted_losses = losses[sorted_indices]
        
        # 计算单调性指标
        decreasing_pairs = 0
        total_pairs = len(sorted_losses) - 1
        
        for i in range(total_pairs):
            if sorted_losses[i] > sorted_losses[i + 1]:
                decreasing_pairs += 1
        
        monotonicity = decreasing_pairs / total_pairs if total_pairs > 0 else 0
        
        if monotonicity < 0.7:  # 如果少于70%的点符合趋势
            validation_results['warnings'].append(
                f"预算{budget:.2e}下的数据单调性较差 ({monotonicity:.2%})"
            )
    
    # 检查数据覆盖范围
    param_range_ratio = np.max(data['parameters']) / np.min(data['parameters'])
    if param_range_ratio < 10:
        validation_results['warnings'].append(
            f"参数范围覆盖较小 (比率: {param_range_ratio:.1f})"
        )
    
    logger.info(f"数据验证完成: {'通过' if validation_results['is_valid'] else '失败'}")
    logger.info(f"发现 {len(validation_results['issues'])} 个问题, {len(validation_results['warnings'])} 个警告")
    
    return validation_results


def format_number(num: float, precision: int = 3) -> str:
    """
    格式化数字显示（自动选择科学计数法或普通格式）
    
    参数:
        num: float
            要格式化的数字
        precision: int
            精度
    
    返回:
        str: 格式化后的字符串
    """
    if abs(num) >= 1e6 or abs(num) <= 1e-3:
        return f"{num:.{precision}e}"
    else:
        return f"{num:.{precision}f}"
