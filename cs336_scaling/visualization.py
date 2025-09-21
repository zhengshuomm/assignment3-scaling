"""
Scaling Laws可视化模块

本模块提供了comprehensive的可视化功能，用于分析和展示scaling laws实验结果，包括：
1. Scaling curves绘制
2. 模型对比分析图
3. 计算效率分析图
4. 预测结果可视化
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.axes import Axes

# 设置图表样式
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_palette("husl")

logger = logging.getLogger(__name__)


class ScalingVisualizer:
    """
    Scaling Laws可视化器
    
    提供丰富的可视化功能来分析scaling law实验结果和模型性能。
    """

    def __init__(self, figsize: Tuple[int, int] = (12, 8), dpi: int = 100):
        """
        初始化可视化器
        
        参数:
            figsize: Tuple[int, int]
                默认图片尺寸 (宽度, 高度)
            dpi: int
                图片分辨率
        """
        self.figsize = figsize
        self.dpi = dpi
        self.color_palette = sns.color_palette("husl", 10)
        
        # 设置matplotlib的样式
        plt.style.use('default')
        plt.rcParams.update({
            'figure.figsize': figsize,
            'figure.dpi': dpi,
            'axes.grid': True,
            'grid.alpha': 0.3,
            'axes.axisbelow': True,
            'font.size': 12,
            'axes.titlesize': 14,
            'axes.labelsize': 12,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 11
        })

    def plot_scaling_curves(
        self, 
        data: Dict[str, np.ndarray],
        fitted_models: Optional[Dict] = None,
        group_by: str = 'compute_budget',
        x_axis: str = 'parameters',
        y_axis: str = 'final_loss',
        log_scale: bool = True,
        show_predictions: bool = True,
        save_path: Optional[Union[str, Path]] = None
    ) -> Figure:
        """
        绘制scaling curves
        
        参数:
            data: Dict[str, np.ndarray]
                包含实验数据的字典
            fitted_models: Optional[Dict]
                拟合的模型字典，用于绘制预测曲线
            group_by: str
                分组依据，默认按计算预算分组
            x_axis: str
                X轴变量名
            y_axis: str
                Y轴变量名
            log_scale: bool
                是否使用对数坐标
            show_predictions: bool
                是否显示模型预测曲线
            save_path: Optional[Union[str, Path]]
                保存图片的路径
        
        返回:
            Figure: matplotlib图形对象
        """
        logger.info(f"开始绘制scaling curves - X轴: {x_axis}, Y轴: {y_axis}")
        
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # 获取分组的唯一值
        unique_groups = np.unique(data[group_by])
        colors = sns.color_palette("husl", len(unique_groups))
        
        # 为每个组绘制数据点和拟合曲线
        for i, group_value in enumerate(unique_groups):
            mask = data[group_by] == group_value
            x_data = data[x_axis][mask]
            y_data = data[y_axis][mask]
            
            # 按x值排序
            sorted_indices = np.argsort(x_data)
            x_sorted = x_data[sorted_indices]
            y_sorted = y_data[sorted_indices]
            
            # 绘制实验数据点
            ax.scatter(
                x_sorted, y_sorted, 
                color=colors[i], 
                alpha=0.7, 
                s=60,
                label=f'{group_by}={group_value:.1e}',
                edgecolors='white',
                linewidth=1
            )
            
            # 绘制连接线
            ax.plot(x_sorted, y_sorted, color=colors[i], alpha=0.3, linewidth=1)
            
            # 如果有拟合模型，绘制预测曲线
            if show_predictions and fitted_models:
                model_name = f"budget_{group_value:.0e}"
                if model_name in fitted_models:
                    x_pred = np.logspace(
                        np.log10(x_sorted.min()), 
                        np.log10(x_sorted.max()), 
                        100
                    )
                    
                    params = fitted_models[model_name]['fit_result']['parameters']
                    y_pred = params['a'] * np.power(x_pred, -params['b']) + params['c']
                    
                    ax.plot(
                        x_pred, y_pred, 
                        color=colors[i], 
                        linestyle='--', 
                        linewidth=2,
                        alpha=0.8
                    )
        
        # 设置坐标轴
        if log_scale:
            ax.set_xscale('log')
            ax.set_yscale('log')
        
        # 设置标签和标题
        x_label = self._get_axis_label(x_axis)
        y_label = self._get_axis_label(y_axis)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(f'Scaling Laws: {y_label} vs {x_label}')
        
        # 设置图例
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 美化图表
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # 保存图片
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"图片已保存到: {save_path}")
        
        return fig

    def plot_compute_efficiency(
        self,
        analysis_results: Dict[str, Dict],
        save_path: Optional[Union[str, Path]] = None
    ) -> Figure:
        """
        绘制计算效率分析图
        
        参数:
            analysis_results: Dict[str, Dict]
                计算效率分析结果
            save_path: Optional[Union[str, Path]]
                保存路径
        
        返回:
            Figure: matplotlib图形对象
        """
        logger.info("开始绘制计算效率分析图")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12), dpi=self.dpi)
        
        # 提取数据
        budgets = []
        optimal_params = []
        optimal_losses = []
        r2_scores = []
        
        for budget_str, result in analysis_results.items():
            budgets.append(result['compute_budget'])
            optimal_params.append(result['optimal_parameters'])
            optimal_losses.append(result['optimal_loss'])
            r2_scores.append(result['fit_result']['r2_score'])
        
        budgets = np.array(budgets)
        optimal_params = np.array(optimal_params)
        optimal_losses = np.array(optimal_losses)
        r2_scores = np.array(r2_scores)
        
        # 1. 最优参数数量 vs 计算预算
        ax1.loglog(budgets, optimal_params, 'bo-', linewidth=2, markersize=8)
        ax1.set_xlabel('Compute Budget (FLOPs)')
        ax1.set_ylabel('Optimal Parameters')
        ax1.set_title('Optimal Model Size vs Compute Budget')
        ax1.grid(True, alpha=0.3)
        
        # 2. 最优损失 vs 计算预算
        ax2.semilogx(budgets, optimal_losses, 'ro-', linewidth=2, markersize=8)
        ax2.set_xlabel('Compute Budget (FLOPs)')
        ax2.set_ylabel('Optimal Loss')
        ax2.set_title('Optimal Performance vs Compute Budget')
        ax2.grid(True, alpha=0.3)
        
        # 3. 拟合质量 (R²) vs 计算预算
        ax3.semilogx(budgets, r2_scores, 'go-', linewidth=2, markersize=8)
        ax3.set_xlabel('Compute Budget (FLOPs)')
        ax3.set_ylabel('R² Score')
        ax3.set_title('Model Fit Quality vs Compute Budget')
        ax3.set_ylim(0, 1)
        ax3.grid(True, alpha=0.3)
        
        # 4. 参数效率：损失改善 vs 参数增长
        if len(budgets) > 1:
            param_ratios = optimal_params[1:] / optimal_params[:-1]
            loss_improvements = (optimal_losses[:-1] - optimal_losses[1:]) / optimal_losses[:-1]
            
            ax4.scatter(param_ratios, loss_improvements, s=100, alpha=0.7, 
                       c=budgets[1:], cmap='viridis')
            ax4.set_xlabel('Parameter Ratio (Next/Prev)')
            ax4.set_ylabel('Loss Improvement Rate')
            ax4.set_title('Parameter Efficiency Analysis')
            ax4.grid(True, alpha=0.3)
            
            # 添加颜色条
            cbar = plt.colorbar(ax4.scatter(param_ratios, loss_improvements, s=100, 
                                          c=budgets[1:], cmap='viridis'), ax=ax4)
            cbar.set_label('Compute Budget (FLOPs)')
        
        plt.tight_layout()
        
        # 保存图片
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"图片已保存到: {save_path}")
        
        return fig

    def plot_model_comparison(
        self,
        models_data: Dict[str, Dict[str, np.ndarray]],
        model_names: Optional[List[str]] = None,
        save_path: Optional[Union[str, Path]] = None
    ) -> Figure:
        """
        绘制多个模型的对比图
        
        参数:
            models_data: Dict[str, Dict[str, np.ndarray]]
                多个模型的数据，键为模型名称
            model_names: Optional[List[str]]
                模型名称列表，用于显示
            save_path: Optional[Union[str, Path]]
                保存路径
        
        返回:
            Figure: matplotlib图形对象
        """
        logger.info("开始绘制模型对比图")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=self.dpi)
        
        colors = sns.color_palette("husl", len(models_data))
        
        for i, (model_key, data) in enumerate(models_data.items()):
            display_name = model_names[i] if model_names and i < len(model_names) else model_key
            
            # 按参数数量排序
            sorted_indices = np.argsort(data['parameters'])
            params_sorted = data['parameters'][sorted_indices]
            losses_sorted = data['final_loss'][sorted_indices]
            
            # 左图：参数数量 vs 损失
            ax1.loglog(params_sorted, losses_sorted, 'o-', 
                      color=colors[i], label=display_name, 
                      linewidth=2, markersize=6, alpha=0.8)
            
            # 右图：参数效率（每个参数的损失改善）
            if len(params_sorted) > 1:
                param_efficiency = np.diff(losses_sorted) / np.diff(params_sorted)
                param_centers = (params_sorted[1:] + params_sorted[:-1]) / 2
                
                ax2.semilogx(param_centers, -param_efficiency, 'o-', 
                           color=colors[i], label=display_name,
                           linewidth=2, markersize=6, alpha=0.8)
        
        # 设置左图
        ax1.set_xlabel('模型参数数量')
        ax1.set_ylabel('损失值')
        ax1.set_title('模型性能对比')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # 设置右图
        ax2.set_xlabel('模型参数数量')
        ax2.set_ylabel('参数效率 (损失改善/参数增长)')
        ax2.set_title('参数效率对比')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.tight_layout()
        
        # 保存图片
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"图片已保存到: {save_path}")
        
        return fig

    def plot_prediction_accuracy(
        self,
        true_values: np.ndarray,
        predicted_values: np.ndarray,
        model_name: str = "模型",
        save_path: Optional[Union[str, Path]] = None
    ) -> Figure:
        """
        绘制预测准确性分析图
        
        参数:
            true_values: np.ndarray
                真实值
            predicted_values: np.ndarray
                预测值
            model_name: str
                模型名称
            save_path: Optional[Union[str, Path]]
                保存路径
        
        返回:
            Figure: matplotlib图形对象
        """
        logger.info(f"开始绘制 {model_name} 预测准确性分析图")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10), dpi=self.dpi)
        
        # 计算误差
        errors = predicted_values - true_values
        relative_errors = errors / true_values * 100
        
        # 1. 预测值 vs 真实值散点图
        min_val = min(true_values.min(), predicted_values.min())
        max_val = max(true_values.max(), predicted_values.max())
        
        ax1.scatter(true_values, predicted_values, alpha=0.6, s=50)
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='完美预测')
        ax1.set_xlabel('真实值')
        ax1.set_ylabel('预测值')
        ax1.set_title(f'{model_name} - 预测 vs 真实值')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 残差图
        ax2.scatter(true_values, errors, alpha=0.6, s=50)
        ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax2.set_xlabel('真实值')
        ax2.set_ylabel('残差 (预测值 - 真实值)')
        ax2.set_title(f'{model_name} - 残差分析')
        ax2.grid(True, alpha=0.3)
        
        # 3. 误差分布直方图
        ax3.hist(relative_errors, bins=20, alpha=0.7, edgecolor='black')
        ax3.axvline(x=0, color='r', linestyle='--', linewidth=2)
        ax3.set_xlabel('相对误差 (%)')
        ax3.set_ylabel('频次')
        ax3.set_title(f'{model_name} - 相对误差分布')
        ax3.grid(True, alpha=0.3)
        
        # 4. Q-Q图（检验正态性）
        from scipy import stats
        stats.probplot(relative_errors, dist="norm", plot=ax4)
        ax4.set_title(f'{model_name} - Q-Q图 (正态性检验)')
        ax4.grid(True, alpha=0.3)
        
        # 添加统计信息
        r2 = 1 - np.sum(errors**2) / np.sum((true_values - true_values.mean())**2)
        rmse = np.sqrt(np.mean(errors**2))
        mae = np.mean(np.abs(errors))
        mape = np.mean(np.abs(relative_errors))
        
        stats_text = f'R² = {r2:.4f}\\nRMSE = {rmse:.4f}\\nMAE = {mae:.4f}\\nMAPE = {mape:.2f}%'
        fig.text(0.02, 0.98, stats_text, transform=fig.transFigure, 
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
        # 保存图片
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"图片已保存到: {save_path}")
        
        return fig

    def create_scaling_dashboard(
        self,
        data: Dict[str, np.ndarray],
        analysis_results: Dict[str, Dict],
        fitted_models: Optional[Dict] = None,
        save_path: Optional[Union[str, Path]] = None
    ) -> Figure:
        """
        创建综合的scaling分析仪表板
        
        参数:
            data: Dict[str, np.ndarray]
                原始实验数据
            analysis_results: Dict[str, Dict]
                分析结果
            fitted_models: Optional[Dict]
                拟合的模型
            save_path: Optional[Union[str, Path]]
                保存路径
        
        返回:
            Figure: matplotlib图形对象
        """
        logger.info("开始创建scaling分析仪表板")
        
        fig = plt.figure(figsize=(20, 16), dpi=self.dpi)
        
        # 创建网格布局
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. 主要scaling curves (左上，2x2)
        ax_main = fig.add_subplot(gs[:2, :2])
        self._plot_main_scaling_curves(ax_main, data, fitted_models)
        
        # 2. 计算预算效率 (右上)
        ax_budget = fig.add_subplot(gs[0, 2])
        self._plot_budget_efficiency(ax_budget, analysis_results)
        
        # 3. 拟合质量 (右中)
        ax_quality = fig.add_subplot(gs[1, 2])
        self._plot_fit_quality(ax_quality, analysis_results)
        
        # 4. 参数数量分布 (左下)
        ax_params = fig.add_subplot(gs[2, 0])
        self._plot_parameter_distribution(ax_params, data)
        
        # 5. 损失分布 (中下)
        ax_loss = fig.add_subplot(gs[2, 1])
        self._plot_loss_distribution(ax_loss, data)
        
        # 6. 效率总结 (右下)
        ax_summary = fig.add_subplot(gs[2, 2])
        self._plot_efficiency_summary(ax_summary, analysis_results)
        
        # 添加总标题
        fig.suptitle('Scaling Laws Analysis Dashboard', fontsize=20, fontweight='bold')
        
        # 保存图片
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"仪表板已保存到: {save_path}")
        
        return fig

    def _plot_main_scaling_curves(self, ax: Axes, data: Dict[str, np.ndarray], fitted_models: Optional[Dict]):
        """绘制主要的scaling curves"""
        unique_budgets = np.unique(data['compute_budget'])
        colors = sns.color_palette("husl", len(unique_budgets))
        
        for i, budget in enumerate(unique_budgets):
            mask = data['compute_budget'] == budget
            params = data['parameters'][mask]
            losses = data['final_loss'][mask]
            
            sorted_indices = np.argsort(params)
            ax.loglog(params[sorted_indices], losses[sorted_indices], 
                     'o-', color=colors[i], label=f'{budget:.1e} FLOPs',
                     linewidth=2, markersize=6, alpha=0.8)
        
        ax.set_xlabel('Model Parameters')
        ax.set_ylabel('Loss')
        ax.set_title('Scaling Laws: Loss vs Parameters')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)

    def _plot_budget_efficiency(self, ax: Axes, analysis_results: Dict[str, Dict]):
        """绘制计算预算效率"""
        budgets = [result['compute_budget'] for result in analysis_results.values()]
        optimal_losses = [result['optimal_loss'] for result in analysis_results.values()]
        
        ax.semilogx(budgets, optimal_losses, 'ro-', linewidth=2, markersize=8)
        ax.set_xlabel('Compute Budget (FLOPs)')
        ax.set_ylabel('Optimal Loss')
        ax.set_title('Compute Budget Efficiency')
        ax.grid(True, alpha=0.3)

    def _plot_fit_quality(self, ax: Axes, analysis_results: Dict[str, Dict]):
        """绘制拟合质量"""
        budgets = [result['compute_budget'] for result in analysis_results.values()]
        r2_scores = [result['fit_result']['r2_score'] for result in analysis_results.values()]
        
        ax.semilogx(budgets, r2_scores, 'go-', linewidth=2, markersize=8)
        ax.set_xlabel('Compute Budget (FLOPs)')
        ax.set_ylabel('R² Score')
        ax.set_title('Model Fit Quality')
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)

    def _plot_parameter_distribution(self, ax: Axes, data: Dict[str, np.ndarray]):
        """绘制参数数量分布"""
        ax.hist(np.log10(data['parameters']), bins=20, alpha=0.7, edgecolor='black')
        ax.set_xlabel('log₁₀(Parameters)')
        ax.set_ylabel('Frequency')
        ax.set_title('Parameter Distribution')
        ax.grid(True, alpha=0.3)

    def _plot_loss_distribution(self, ax: Axes, data: Dict[str, np.ndarray]):
        """绘制损失分布"""
        ax.hist(data['final_loss'], bins=20, alpha=0.7, edgecolor='black', color='orange')
        ax.set_xlabel('Loss')
        ax.set_ylabel('Frequency')
        ax.set_title('Loss Distribution')
        ax.grid(True, alpha=0.3)

    def _plot_efficiency_summary(self, ax: Axes, analysis_results: Dict[str, Dict]):
        """绘制效率总结"""
        budgets = list(analysis_results.keys())
        r2_scores = [result['fit_result']['r2_score'] for result in analysis_results.values()]
        
        # 创建条形图
        bars = ax.bar(range(len(budgets)), r2_scores, alpha=0.7, color='skyblue')
        ax.set_xlabel('Compute Budget')
        ax.set_ylabel('R² Score')
        ax.set_title('Fit Quality Summary')
        ax.set_xticks(range(len(budgets)))
        ax.set_xticklabels([f'{b}' for b in budgets], rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for bar, score in zip(bars, r2_scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{score:.3f}', ha='center', va='bottom', fontsize=8)

    @staticmethod
    def _get_axis_label(axis_name: str) -> str:
        """获取坐标轴标签"""
        label_map = {
            'parameters': 'Model Parameters',
            'compute_budget': 'Compute Budget (FLOPs)', 
            'final_loss': 'Loss',
            'training_steps': 'Training Steps',
            'tokens': 'Tokens'
        }
        return label_map.get(axis_name, axis_name)

    def save_all_figures(self, figures: List[Figure], base_path: Union[str, Path]) -> None:
        """
        批量保存所有图形
        
        参数:
            figures: List[Figure]
                图形列表
            base_path: Union[str, Path]
                基础保存路径
        """
        base_path = Path(base_path)
        base_path.mkdir(parents=True, exist_ok=True)
        
        for i, fig in enumerate(figures):
            save_path = base_path / f"figure_{i+1}.png"
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"图形 {i+1} 已保存到: {save_path}")
