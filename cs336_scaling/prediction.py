"""
Scaling Laws预测模块

本模块实现了基于scaling laws的性能预测功能，包括：
1. 模型性能预测
2. 最优配置推荐
3. 计算预算规划
4. 训练时间估算
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import minimize_scalar, minimize

logger = logging.getLogger(__name__)


class ScalingPredictor:
    """
    Scaling Laws预测器
    
    基于拟合的scaling law模型进行各种预测分析，包括性能预测、
    资源规划和最优配置推荐。
    """

    def __init__(self, fitted_models: Dict[str, Dict]):
        """
        初始化预测器
        
        参数:
            fitted_models: Dict[str, Dict]
                已拟合的scaling law模型字典
        """
        self.fitted_models = fitted_models
        logger.info(f"初始化预测器，加载了 {len(fitted_models)} 个拟合模型")

    def predict_loss(
        self, 
        parameters: Union[float, np.ndarray], 
        compute_budget: float,
        model_name: Optional[str] = None
    ) -> Union[float, np.ndarray]:
        """
        预测指定参数数量和计算预算下的模型损失
        
        参数:
            parameters: Union[float, np.ndarray]
                模型参数数量
            compute_budget: float
                计算预算 (FLOPs)
            model_name: Optional[str]
                指定的模型名称，如果为None则自动选择最接近的预算模型
        
        返回:
            Union[float, np.ndarray]: 预测的损失值
        """
        if model_name is None:
            model_name = self._find_closest_budget_model(compute_budget)
        
        if model_name not in self.fitted_models:
            available_models = list(self.fitted_models.keys())
            raise ValueError(f"模型 '{model_name}' 不存在。可用模型: {available_models}")
        
        model_params = self.fitted_models[model_name]['fit_result']['parameters']
        a, b, c = model_params['a'], model_params['b'], model_params['c']
        
        # 使用幂律函数预测
        predicted_loss = a * np.power(parameters, -b) + c
        
        logger.debug(f"预测参数={parameters}, 预算={compute_budget:.2e}, 损失={predicted_loss}")
        
        return predicted_loss

    def find_optimal_parameters(
        self, 
        compute_budget: float,
        loss_threshold: Optional[float] = None,
        parameter_range: Optional[Tuple[float, float]] = None
    ) -> Dict[str, float]:
        """
        找到给定计算预算下的最优模型参数数量
        
        参数:
            compute_budget: float
                目标计算预算 (FLOPs)
            loss_threshold: Optional[float]
                损失阈值，如果指定则寻找达到该损失的最小参数数量
            parameter_range: Optional[Tuple[float, float]]
                参数搜索范围 (min_params, max_params)
        
        返回:
            Dict[str, float]: 包含最优参数数量、预测损失等信息
        """
        logger.info(f"寻找计算预算 {compute_budget:.2e} 下的最优配置")
        
        model_name = self._find_closest_budget_model(compute_budget)
        model_params = self.fitted_models[model_name]['fit_result']['parameters']
        a, b, c = model_params['a'], model_params['b'], model_params['c']
        
        # 设置搜索范围
        if parameter_range is None:
            x_range = self.fitted_models[model_name]['fit_result'].get('x_range', (1e6, 1e12))
            parameter_range = x_range
        
        min_params, max_params = parameter_range
        
        def loss_function(params):
            """损失函数，用于优化"""
            return a * np.power(params, -b) + c
        
        if loss_threshold is not None:
            # 寻找达到指定损失阈值的最小参数数量
            def constraint_function(params):
                return loss_threshold - loss_function(params)
            
            # 如果损失阈值可达到
            min_possible_loss = loss_function(max_params)
            if loss_threshold < min_possible_loss:
                logger.warning(f"损失阈值 {loss_threshold} 无法在给定参数范围内达到")
                return {
                    'optimal_parameters': max_params,
                    'predicted_loss': min_possible_loss,
                    'status': 'threshold_unreachable',
                    'compute_budget': compute_budget
                }
            
            # 使用二分法搜索
            result = self._binary_search_parameters(
                loss_function, loss_threshold, min_params, max_params
            )
            
            return {
                'optimal_parameters': result,
                'predicted_loss': loss_function(result),
                'target_loss': loss_threshold,
                'status': 'threshold_achieved',
                'compute_budget': compute_budget
            }
        
        else:
            # 寻找损失最小的参数数量（通常是最大参数数量）
            result = minimize_scalar(
                loss_function,
                bounds=(min_params, max_params),
                method='bounded'
            )
            
            optimal_params = result.x
            optimal_loss = result.fun
            
            return {
                'optimal_parameters': optimal_params,
                'predicted_loss': optimal_loss,
                'status': 'optimal_found',
                'compute_budget': compute_budget,
                'optimization_success': result.success
            }

    def estimate_compute_requirement(
        self, 
        target_loss: float,
        parameter_budgets: Optional[List[float]] = None
    ) -> Dict[str, Union[float, List]]:
        """
        估算达到目标损失所需的计算预算
        
        参数:
            target_loss: float
                目标损失值
            parameter_budgets: Optional[List[float]]
                候选的参数预算列表
        
        返回:
            Dict: 包含计算预算估算结果
        """
        logger.info(f"估算达到损失 {target_loss} 所需的计算预算")
        
        results = {}
        
        # 如果没有指定参数预算，使用所有可用模型的参数范围
        if parameter_budgets is None:
            parameter_budgets = []
            for model_name, model_data in self.fitted_models.items():
                x_range = model_data['fit_result'].get('x_range', (1e6, 1e12))
                parameter_budgets.extend([x_range[0], x_range[1]])
            parameter_budgets = sorted(list(set(parameter_budgets)))
        
        compute_estimates = []
        
        for params in parameter_budgets:
            # 对每个可用的计算预算模型进行估算
            min_compute = float('inf')
            best_model = None
            
            for model_name, model_data in self.fitted_models.items():
                try:
                    # 提取计算预算
                    if 'compute_budget' in model_data:
                        compute_budget = model_data['compute_budget']
                    else:
                        # 从模型名称提取（如果是 "budget_1e18" 格式）
                        if model_name.startswith('budget_'):
                            compute_budget = float(model_name.split('_')[1])
                        else:
                            continue
                    
                    # 预测该参数数量下的损失
                    predicted_loss = self.predict_loss(params, compute_budget, model_name)
                    
                    # 如果预测损失达到目标，且计算预算更小
                    if predicted_loss <= target_loss and compute_budget < min_compute:
                        min_compute = compute_budget
                        best_model = model_name
                        
                except Exception as e:
                    logger.warning(f"处理模型 {model_name} 时出错: {e}")
                    continue
            
            if best_model:
                compute_estimates.append({
                    'parameters': params,
                    'compute_budget': min_compute,
                    'model_used': best_model,
                    'predicted_loss': self.predict_loss(params, min_compute, best_model)
                })
        
        if not compute_estimates:
            logger.warning("无法找到满足目标损失的配置")
            return {
                'target_loss': target_loss,
                'estimates': [],
                'status': 'no_solution_found'
            }
        
        # 按计算预算排序
        compute_estimates.sort(key=lambda x: x['compute_budget'])
        
        # 找到最经济的配置
        most_efficient = min(compute_estimates, key=lambda x: x['compute_budget'])
        
        results = {
            'target_loss': target_loss,
            'estimates': compute_estimates,
            'most_efficient': most_efficient,
            'status': 'success'
        }
        
        logger.info(f"最经济配置: {most_efficient['parameters']:.2e} 参数, "
                   f"{most_efficient['compute_budget']:.2e} FLOPs")
        
        return results

    def predict_scaling_trajectory(
        self, 
        compute_budgets: List[float],
        parameter_strategy: str = 'optimal'
    ) -> Dict[str, List]:
        """
        预测scaling轨迹
        
        参数:
            compute_budgets: List[float]
                计算预算序列
            parameter_strategy: str
                参数选择策略：'optimal'（最优）或'fixed_ratio'（固定比例）
        
        返回:
            Dict[str, List]: 包含轨迹信息的字典
        """
        logger.info(f"预测scaling轨迹，策略: {parameter_strategy}")
        
        trajectory = {
            'compute_budgets': [],
            'optimal_parameters': [],
            'predicted_losses': [],
            'efficiency_scores': []
        }
        
        prev_loss = None
        prev_params = None
        
        for compute_budget in sorted(compute_budgets):
            try:
                # 寻找最优参数配置
                optimal_config = self.find_optimal_parameters(compute_budget)
                
                if optimal_config['status'] in ['optimal_found', 'threshold_achieved']:
                    params = optimal_config['optimal_parameters']
                    loss = optimal_config['predicted_loss']
                    
                    # 计算效率分数
                    if prev_loss is not None and prev_params is not None:
                        efficiency = self._calculate_efficiency_score(
                            prev_params, prev_loss, params, loss
                        )
                    else:
                        efficiency = 0.0
                    
                    trajectory['compute_budgets'].append(compute_budget)
                    trajectory['optimal_parameters'].append(params)
                    trajectory['predicted_losses'].append(loss)
                    trajectory['efficiency_scores'].append(efficiency)
                    
                    prev_loss = loss
                    prev_params = params
                    
                else:
                    logger.warning(f"无法找到预算 {compute_budget:.2e} 的最优配置")
                    
            except Exception as e:
                logger.warning(f"预测预算 {compute_budget:.2e} 时出错: {e}")
                continue
        
        # 计算总体统计
        if trajectory['predicted_losses']:
            trajectory['summary'] = {
                'total_points': len(trajectory['predicted_losses']),
                'loss_improvement': trajectory['predicted_losses'][0] - trajectory['predicted_losses'][-1],
                'parameter_growth': trajectory['optimal_parameters'][-1] / trajectory['optimal_parameters'][0],
                'average_efficiency': np.mean(trajectory['efficiency_scores'][1:]) if len(trajectory['efficiency_scores']) > 1 else 0
            }
        
        return trajectory

    def compare_strategies(
        self, 
        compute_budget: float,
        strategies: Dict[str, Dict]
    ) -> Dict[str, Dict]:
        """
        比较不同的scaling策略
        
        参数:
            compute_budget: float
                目标计算预算
            strategies: Dict[str, Dict]
                策略字典，每个策略包含参数配置
        
        返回:
            Dict[str, Dict]: 策略比较结果
        """
        logger.info(f"比较 {len(strategies)} 种策略在预算 {compute_budget:.2e} 下的表现")
        
        comparison = {}
        
        for strategy_name, strategy_config in strategies.items():
            try:
                if 'parameters' in strategy_config:
                    params = strategy_config['parameters']
                    predicted_loss = self.predict_loss(params, compute_budget)
                    
                    comparison[strategy_name] = {
                        'parameters': params,
                        'predicted_loss': predicted_loss,
                        'compute_budget': compute_budget,
                        'efficiency_ratio': compute_budget / params,  # FLOPs per parameter
                        'status': 'success'
                    }
                    
                elif 'loss_target' in strategy_config:
                    loss_target = strategy_config['loss_target']
                    optimal_config = self.find_optimal_parameters(
                        compute_budget, 
                        loss_threshold=loss_target
                    )
                    
                    comparison[strategy_name] = optimal_config
                    comparison[strategy_name]['strategy_type'] = 'loss_target'
                    
            except Exception as e:
                logger.warning(f"评估策略 {strategy_name} 时出错: {e}")
                comparison[strategy_name] = {
                    'status': 'error',
                    'error_message': str(e)
                }
        
        # 排序结果（按预测损失）
        successful_strategies = {k: v for k, v in comparison.items() if v.get('status') == 'success'}
        if successful_strategies:
            best_strategy = min(successful_strategies.items(), key=lambda x: x[1]['predicted_loss'])
            comparison['_best_strategy'] = {
                'name': best_strategy[0],
                'details': best_strategy[1]
            }
        
        return comparison

    def _find_closest_budget_model(self, target_budget: float) -> str:
        """找到最接近目标计算预算的模型"""
        min_diff = float('inf')
        closest_model = None
        
        for model_name, model_data in self.fitted_models.items():
            try:
                if 'compute_budget' in model_data:
                    budget = model_data['compute_budget']
                elif model_name.startswith('budget_'):
                    budget = float(model_name.split('_')[1])
                else:
                    continue
                
                diff = abs(budget - target_budget)
                if diff < min_diff:
                    min_diff = diff
                    closest_model = model_name
                    
            except (ValueError, KeyError):
                continue
        
        if closest_model is None:
            available_models = list(self.fitted_models.keys())
            raise ValueError(f"无法找到合适的预算模型。可用模型: {available_models}")
        
        return closest_model

    def _binary_search_parameters(
        self, 
        loss_function, 
        target_loss: float, 
        min_params: float, 
        max_params: float,
        tolerance: float = 1e-6
    ) -> float:
        """使用二分法搜索达到目标损失的参数数量"""
        left, right = min_params, max_params
        
        while right - left > tolerance:
            mid = (left + right) / 2
            mid_loss = loss_function(mid)
            
            if mid_loss > target_loss:
                left = mid
            else:
                right = mid
        
        return (left + right) / 2

    def _calculate_efficiency_score(
        self, 
        params1: float, 
        loss1: float, 
        params2: float, 
        loss2: float
    ) -> float:
        """计算效率分数"""
        if params1 <= 0 or params2 <= 0 or params1 >= params2:
            return 0.0
        
        loss_improvement = (loss1 - loss2) / loss1
        param_ratio = params2 / params1
        
        return loss_improvement / (param_ratio - 1) if param_ratio > 1 else 0.0

    def generate_recommendations(
        self, 
        available_compute: float,
        target_loss: Optional[float] = None,
        time_constraint: Optional[float] = None
    ) -> Dict[str, Union[str, float, Dict]]:
        """
        生成scaling推荐
        
        参数:
            available_compute: float
                可用计算预算 (FLOPs)
            target_loss: Optional[float]
                目标损失值
            time_constraint: Optional[float]
                时间约束（小时）
        
        返回:
            Dict: 推荐配置和建议
        """
        logger.info("生成scaling推荐")
        
        recommendations = {
            'available_compute': available_compute,
            'target_loss': target_loss,
            'time_constraint': time_constraint
        }
        
        try:
            # 找到最优配置
            optimal_config = self.find_optimal_parameters(
                available_compute, 
                loss_threshold=target_loss
            )
            
            recommendations['optimal_configuration'] = optimal_config
            
            # 生成不同的替代方案
            alternatives = []
            
            # 方案1：保守配置（较小模型）
            conservative_params = optimal_config['optimal_parameters'] * 0.5
            conservative_loss = self.predict_loss(conservative_params, available_compute)
            alternatives.append({
                'name': '保守配置',
                'parameters': conservative_params,
                'predicted_loss': conservative_loss,
                'description': '使用较小模型，降低风险'
            })
            
            # 方案2：激进配置（较大模型）
            if 'optimization_success' in optimal_config and optimal_config['optimization_success']:
                aggressive_params = optimal_config['optimal_parameters'] * 1.5
                aggressive_loss = self.predict_loss(aggressive_params, available_compute)
                alternatives.append({
                    'name': '激进配置',
                    'parameters': aggressive_params,
                    'predicted_loss': aggressive_loss,
                    'description': '使用较大模型，追求更好性能'
                })
            
            recommendations['alternatives'] = alternatives
            
            # 生成文字建议
            suggestions = []
            
            if target_loss and optimal_config.get('status') == 'threshold_achieved':
                suggestions.append(f"推荐使用 {optimal_config['optimal_parameters']:.2e} 参数的模型来达到目标损失 {target_loss}")
            elif optimal_config.get('status') == 'optimal_found':
                suggestions.append(f"在给定预算下，推荐使用 {optimal_config['optimal_parameters']:.2e} 参数的模型")
            
            # 基于历史数据的建议
            if len(self.fitted_models) > 1:
                suggestions.append("建议进行多个不同规模的实验来验证scaling趋势")
            
            recommendations['suggestions'] = suggestions
            recommendations['status'] = 'success'
            
        except Exception as e:
            logger.error(f"生成推荐时出错: {e}")
            recommendations['status'] = 'error'
            recommendations['error_message'] = str(e)
        
        return recommendations
