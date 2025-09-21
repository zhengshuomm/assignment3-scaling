"""
Scaling Laws分析模块

本模块实现了神经网络scaling laws的分析功能，包括：
1. 数据加载和预处理
2. Scaling law模型拟合
3. 性能预测
4. 可视化分析

基于Kaplan et al. (2020) "Scaling Laws for Neural Language Models" 论文中的方法。
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

logger = logging.getLogger(__name__)


class ScalingDataLoader:
    """
    Scaling数据加载器
    
    用于加载和预处理scaling law实验数据，支持从JSON文件或直接从数据结构加载。
    """

    def __init__(self, data_path: Optional[Union[str, Path]] = None):
        """
        初始化数据加载器
        
        参数:
            data_path: Optional[Union[str, Path]]
                数据文件路径，如果为None则需要手动加载数据
        """
        self.data_path = data_path
        self.raw_data: List[Dict] = []
        self.processed_data: Dict[str, np.ndarray] = {}
        
        if data_path:
            self.load_data(data_path)

    def load_data(self, data_path: Union[str, Path]) -> None:
        """
        从JSON文件加载scaling数据
        
        参数:
            data_path: Union[str, Path]
                数据文件路径
        """
        data_path = Path(data_path)
        
        if not data_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {data_path}")
            
        logger.info(f"正在加载数据从: {data_path}")
        
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                self.raw_data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON文件格式错误: {e}")
        except Exception as e:
            raise RuntimeError(f"加载数据时发生错误: {e}")
            
        logger.info(f"成功加载 {len(self.raw_data)} 条数据记录")
        self._process_data()

    def load_from_list(self, data: List[Dict]) -> None:
        """
        从数据列表直接加载
        
        参数:
            data: List[Dict]
                包含scaling实验结果的字典列表
                每个字典应包含: parameters, compute_budget, final_loss
        """
        self.raw_data = data
        logger.info(f"从列表加载 {len(self.raw_data)} 条数据记录")
        self._process_data()

    def _process_data(self) -> None:
        """
        处理原始数据，提取并转换为numpy数组
        """
        if not self.raw_data:
            logger.warning("没有可处理的数据")
            return
            
        # 提取各个字段
        parameters = []
        compute_budgets = []
        final_losses = []
        
        for item in self.raw_data:
            try:
                parameters.append(float(item['parameters']))
                compute_budgets.append(float(item['compute_budget']))
                final_losses.append(float(item['final_loss']))
            except (KeyError, ValueError, TypeError) as e:
                logger.warning(f"跳过无效数据记录: {item}, 错误: {e}")
                continue
        
        # 转换为numpy数组
        self.processed_data = {
            'parameters': np.array(parameters),
            'compute_budget': np.array(compute_budgets),
            'final_loss': np.array(final_losses)
        }
        
        logger.info(f"成功处理 {len(parameters)} 条有效数据记录")
        
        # 打印基本统计信息
        self._print_statistics()

    def _print_statistics(self) -> None:
        """打印数据集的基本统计信息"""
        if not self.processed_data:
            return
            
        logger.info("=== 数据集统计信息 ===")
        for key, values in self.processed_data.items():
            logger.info(f"{key}:")
            logger.info(f"  数量: {len(values)}")
            logger.info(f"  最小值: {values.min():.2e}")
            logger.info(f"  最大值: {values.max():.2e}")
            logger.info(f"  平均值: {values.mean():.2e}")
            logger.info(f"  标准差: {values.std():.2e}")

    def get_data(self) -> Dict[str, np.ndarray]:
        """
        获取处理后的数据
        
        返回:
            Dict[str, np.ndarray]: 包含parameters, compute_budget, final_loss的字典
        """
        return self.processed_data.copy()

    def get_unique_compute_budgets(self) -> np.ndarray:
        """
        获取所有唯一的计算预算值
        
        返回:
            np.ndarray: 排序后的唯一计算预算值
        """
        if 'compute_budget' not in self.processed_data:
            return np.array([])
        return np.unique(self.processed_data['compute_budget'])

    def filter_by_compute_budget(self, compute_budget: float) -> Dict[str, np.ndarray]:
        """
        按计算预算筛选数据
        
        参数:
            compute_budget: float
                目标计算预算值
        
        返回:
            Dict[str, np.ndarray]: 筛选后的数据
        """
        if not self.processed_data:
            return {}
            
        mask = self.processed_data['compute_budget'] == compute_budget
        
        return {
            'parameters': self.processed_data['parameters'][mask],
            'compute_budget': self.processed_data['compute_budget'][mask],
            'final_loss': self.processed_data['final_loss'][mask]
        }


class ScalingLawAnalyzer:
    """
    Scaling Law分析器
    
    实现各种scaling law模型的拟合和分析，包括：
    - 幂律模型 (Power Law)
    - Chinchilla scaling law
    - 计算最优scaling
    """

    def __init__(self):
        """初始化分析器"""
        self.fitted_models: Dict[str, Dict] = {}
        
    @staticmethod
    def power_law(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
        """
        幂律函数: L(N) = a * N^(-b) + c
        
        参数:
            x: np.ndarray
                输入变量（通常是参数数量）
            a: float
                幂律系数
            b: float
                幂律指数
            c: float
                偏移常数
        
        返回:
            np.ndarray: 预测的损失值
        """
        return a * np.power(x, -b) + c

    @staticmethod
    def compute_optimal_scaling(
        params: np.ndarray, 
        losses: np.ndarray, 
        target_compute: float
    ) -> Tuple[float, float]:
        """
        计算给定计算预算下的最优模型大小
        
        基于Chinchilla论文的发现：对于固定的计算预算，
        最优的模型大小和训练数据大小比例约为1:1
        
        参数:
            params: np.ndarray
                模型参数数量
            losses: np.ndarray
                对应的损失值
            target_compute: float
                目标计算预算
        
        返回:
            Tuple[float, float]: (最优参数数量, 预测损失)
        """
        # 找到损失最低的模型配置
        min_loss_idx = np.argmin(losses)
        optimal_params = params[min_loss_idx]
        optimal_loss = losses[min_loss_idx]
        
        return optimal_params, optimal_loss

    def fit_power_law(
        self, 
        x: np.ndarray, 
        y: np.ndarray, 
        model_name: str = "power_law"
    ) -> Dict:
        """
        拟合幂律模型
        
        参数:
            x: np.ndarray
                自变量（如参数数量）
            y: np.ndarray
                因变量（如损失值）
            model_name: str
                模型名称，用于存储
        
        返回:
            Dict: 包含拟合结果的字典
        """
        logger.info(f"开始拟合幂律模型: {model_name}")
        
        # 数据预处理：确保没有零值或负值
        valid_mask = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
        x_clean = x[valid_mask]
        y_clean = y[valid_mask]
        
        if len(x_clean) < 3:
            raise ValueError("有效数据点不足，无法进行拟合")
        
        # 初始参数估计
        # 使用线性回归在对数空间估计初始参数
        log_x = np.log(x_clean)
        log_y = np.log(y_clean - y_clean.min() + 1e-8)  # 避免对数为负无穷
        
        # 线性拟合 log(y) = log(a) - b * log(x)
        coeffs = np.polyfit(log_x, log_y, 1)
        initial_b = -coeffs[0]
        initial_a = np.exp(coeffs[1])
        initial_c = y_clean.min() * 0.1  # 小的偏移量
        
        initial_guess = [initial_a, initial_b, initial_c]
        
        try:
            # 使用curve_fit进行非线性拟合
            popt, pcov = curve_fit(
                self.power_law, 
                x_clean, 
                y_clean, 
                p0=initial_guess,
                maxfev=10000,
                bounds=([1e-10, 0, -np.inf], [np.inf, np.inf, np.inf])
            )
            
            # 计算拟合质量指标
            y_pred = self.power_law(x_clean, *popt)
            r2 = r2_score(y_clean, y_pred)
            rmse = np.sqrt(np.mean((y_clean - y_pred) ** 2))
            
            # 计算参数的标准误差
            param_errors = np.sqrt(np.diag(pcov))
            
            result = {
                'parameters': {'a': popt[0], 'b': popt[1], 'c': popt[2]},
                'parameter_errors': {'a': param_errors[0], 'b': param_errors[1], 'c': param_errors[2]},
                'r2_score': r2,
                'rmse': rmse,
                'n_points': len(x_clean),
                'x_range': (x_clean.min(), x_clean.max()),
                'y_range': (y_clean.min(), y_clean.max())
            }
            
            self.fitted_models[model_name] = result
            
            logger.info(f"拟合完成 - R²: {r2:.4f}, RMSE: {rmse:.4f}")
            logger.info(f"参数: a={popt[0]:.4e}, b={popt[1]:.4f}, c={popt[2]:.4e}")
            
            return result
            
        except Exception as e:
            logger.error(f"拟合失败: {e}")
            raise RuntimeError(f"幂律拟合失败: {e}")

    def predict(self, model_name: str, x: np.ndarray) -> np.ndarray:
        """
        使用拟合的模型进行预测
        
        参数:
            model_name: str
                模型名称
            x: np.ndarray
                预测点的自变量值
        
        返回:
            np.ndarray: 预测值
        """
        if model_name not in self.fitted_models:
            raise ValueError(f"模型 '{model_name}' 尚未拟合")
            
        params = self.fitted_models[model_name]['parameters']
        return self.power_law(x, params['a'], params['b'], params['c'])

    def analyze_compute_efficiency(
        self, 
        data: Dict[str, np.ndarray]
    ) -> Dict[str, Dict]:
        """
        分析不同计算预算下的效率
        
        参数:
            data: Dict[str, np.ndarray]
                包含parameters, compute_budget, final_loss的数据
        
        返回:
            Dict[str, Dict]: 每个计算预算的分析结果
        """
        logger.info("开始分析计算效率")
        
        unique_budgets = np.unique(data['compute_budget'])
        results = {}
        
        for budget in unique_budgets:
            mask = data['compute_budget'] == budget
            params = data['parameters'][mask]
            losses = data['final_loss'][mask]
            
            if len(params) < 3:
                logger.warning(f"计算预算 {budget:.2e} 的数据点不足，跳过")
                continue
            
            # 按参数数量排序
            sorted_indices = np.argsort(params)
            params_sorted = params[sorted_indices]
            losses_sorted = losses[sorted_indices]
            
            try:
                # 拟合该计算预算下的scaling law
                model_name = f"budget_{budget:.0e}"
                fit_result = self.fit_power_law(params_sorted, losses_sorted, model_name)
                
                # 找到最优模型大小
                optimal_params, optimal_loss = self.compute_optimal_scaling(
                    params_sorted, losses_sorted, budget
                )
                
                results[f"{budget:.0e}"] = {
                    'compute_budget': budget,
                    'fit_result': fit_result,
                    'optimal_parameters': optimal_params,
                    'optimal_loss': optimal_loss,
                    'parameter_range': (params_sorted.min(), params_sorted.max()),
                    'loss_range': (losses_sorted.min(), losses_sorted.max())
                }
                
                logger.info(f"预算 {budget:.2e}: 最优参数数量 {optimal_params:.2e}, 最优损失 {optimal_loss:.4f}")
                
            except Exception as e:
                logger.warning(f"分析预算 {budget:.2e} 时失败: {e}")
                continue
        
        return results

    def get_scaling_efficiency_score(
        self, 
        params1: float, 
        loss1: float, 
        params2: float, 
        loss2: float
    ) -> float:
        """
        计算scaling效率分数
        
        比较两个模型配置的参数效率。分数越高表示第二个配置相对第一个配置更高效。
        
        参数:
            params1, loss1: float
                第一个模型的参数数量和损失
            params2, loss2: float
                第二个模型的参数数量和损失
        
        返回:
            float: 效率分数（>1表示第二个配置更高效）
        """
        if params1 <= 0 or params2 <= 0 or loss1 <= 0 or loss2 <= 0:
            raise ValueError("参数数量和损失必须为正数")
            
        # 计算每个参数的损失改善
        loss_improvement = (loss1 - loss2) / loss1
        param_ratio = params2 / params1
        
        # 效率分数 = 损失改善率 / 参数增长率
        if param_ratio <= 1:
            return float('inf') if loss_improvement > 0 else 0
        
        efficiency = loss_improvement / (param_ratio - 1)
        return max(0, efficiency)

    def get_model_summary(self) -> Dict:
        """
        获取所有拟合模型的摘要
        
        返回:
            Dict: 模型摘要信息
        """
        summary = {
            'total_models': len(self.fitted_models),
            'models': {}
        }
        
        for name, model in self.fitted_models.items():
            summary['models'][name] = {
                'parameters': model['parameters'],
                'r2_score': model['r2_score'],
                'rmse': model['rmse'],
                'n_points': model['n_points']
            }
        
        return summary
