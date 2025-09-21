#!/usr/bin/env python3
"""
Scaling Laws分析示例脚本

这个示例演示了如何使用cs336_scaling模块进行完整的scaling law分析，包括：
1. 加载实验数据
2. 数据质量验证
3. Scaling law模型拟合
4. 性能预测
5. 结果可视化
6. 生成报告

运行方式:
    python examples/scaling_analysis_example.py
"""

import logging
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from cs336_scaling.scaling_analysis import ScalingDataLoader, ScalingLawAnalyzer
from cs336_scaling.visualization import ScalingVisualizer
from cs336_scaling.prediction import ScalingPredictor
from cs336_scaling.utils import (
    validate_scaling_data, 
    save_analysis_results, 
    format_number,
    generate_model_configs
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('scaling_analysis.log')
    ]
)

logger = logging.getLogger(__name__)


def main():
    """主函数：运行完整的scaling laws分析流程"""
    
    logger.info("开始Scaling Laws分析示例")
    logger.info("=" * 60)
    
    # 1. 数据加载和验证
    logger.info("步骤 1: 加载和验证数据")
    data_path = project_root / "data" / "isoflops_curves.json"
    
    # 加载数据
    data_loader = ScalingDataLoader(data_path)
    raw_data = data_loader.get_data()
    
    # 验证数据质量
    validation_results = validate_scaling_data(raw_data)
    
    if not validation_results['is_valid']:
        logger.error("数据验证失败:")
        for issue in validation_results['issues']:
            logger.error(f"  - {issue}")
        return
    
    logger.info("数据验证通过！")
    if validation_results['warnings']:
        for warning in validation_results['warnings']:
            logger.warning(f"  - {warning}")
    
    # 打印数据统计
    stats = validation_results['statistics']
    logger.info(f"数据集包含 {stats['total_points']} 个数据点")
    logger.info(f"参数范围: {format_number(stats['parameters']['min'])} - {format_number(stats['parameters']['max'])}")
    logger.info(f"计算预算数量: {stats['compute_budget']['unique_values']} 个不同预算")
    
    # 2. Scaling Law分析
    logger.info("\n步骤 2: Scaling Law模型拟合")
    analyzer = ScalingLawAnalyzer()
    
    # 分析不同计算预算下的效率
    efficiency_results = analyzer.analyze_compute_efficiency(raw_data)
    
    logger.info(f"成功拟合 {len(efficiency_results)} 个计算预算的scaling law模型")
    
    # 打印拟合结果摘要
    for budget_str, result in efficiency_results.items():
        budget = result['compute_budget']
        r2 = result['fit_result']['r2_score']
        optimal_params = result['optimal_parameters']
        optimal_loss = result['optimal_loss']
        
        logger.info(f"预算 {format_number(budget)}: R²={r2:.4f}, "
                   f"最优参数={format_number(optimal_params)}, "
                   f"最优损失={optimal_loss:.4f}")
    
    # 3. 预测分析
    logger.info("\n步骤 3: 性能预测分析")
    
    # 创建预测器
    predictor = ScalingPredictor(efficiency_results)
    
    # 示例预测：不同计算预算下的性能
    test_budgets = [6e18, 1e19, 3e19, 6e19, 1e20]
    
    logger.info("预测分析结果:")
    for budget in test_budgets:
        try:
            optimal_config = predictor.find_optimal_parameters(budget)
            params = optimal_config['optimal_parameters']
            loss = optimal_config['predicted_loss']
            
            logger.info(f"预算 {format_number(budget)}: 最优参数={format_number(params)}, "
                       f"预测损失={loss:.4f}")
        except Exception as e:
            logger.warning(f"预测预算 {format_number(budget)} 时出错: {e}")
    
    # 4. 生成scaling轨迹
    logger.info("\n步骤 4: 生成Scaling轨迹")
    trajectory = predictor.predict_scaling_trajectory(test_budgets)
    
    if trajectory['summary']:
        summary = trajectory['summary']
        logger.info(f"轨迹分析摘要:")
        logger.info(f"  - 总数据点: {summary['total_points']}")
        logger.info(f"  - 损失改善: {summary['loss_improvement']:.4f}")
        logger.info(f"  - 参数增长倍数: {summary['parameter_growth']:.2f}")
        logger.info(f"  - 平均效率: {summary['average_efficiency']:.4f}")
    
    # 5. 计算预算估算
    logger.info("\n步骤 5: 计算预算估算")
    target_losses = [5.0, 4.5, 4.0]
    
    for target_loss in target_losses:
        try:
            requirement = predictor.estimate_compute_requirement(target_loss)
            if requirement['status'] == 'success':
                efficient = requirement['most_efficient']
                logger.info(f"达到损失 {target_loss}:")
                logger.info(f"  - 最经济配置: {format_number(efficient['parameters'])} 参数")
                logger.info(f"  - 所需计算: {format_number(efficient['compute_budget'])}")
        except Exception as e:
            logger.warning(f"估算损失 {target_loss} 时出错: {e}")
    
    # 6. 可视化
    logger.info("\n步骤 6: 生成可视化图表")
    visualizer = ScalingVisualizer()
    
    # 创建输出目录
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    
    try:
        # 绘制主要scaling curves
        fig1 = visualizer.plot_scaling_curves(
            raw_data,
            fitted_models=efficiency_results,
            save_path=output_dir / "scaling_curves.png"
        )
        logger.info("✓ 保存scaling curves图")
        
        # 绘制计算效率分析
        fig2 = visualizer.plot_compute_efficiency(
            efficiency_results,
            save_path=output_dir / "compute_efficiency.png"
        )
        logger.info("✓ 保存计算效率分析图")
        
        # 创建综合仪表板
        fig3 = visualizer.create_scaling_dashboard(
            raw_data,
            efficiency_results,
            fitted_models=efficiency_results,
            save_path=output_dir / "scaling_dashboard.png"
        )
        logger.info("✓ 保存综合分析仪表板")
        
    except Exception as e:
        logger.error(f"生成可视化图表时出错: {e}")
    
    # 7. 保存分析结果
    logger.info("\n步骤 7: 保存分析结果")
    
    # 准备完整的分析结果
    complete_results = {
        'data_validation': validation_results,
        'efficiency_analysis': efficiency_results,
        'scaling_trajectory': trajectory,
        'model_summary': analyzer.get_model_summary(),
        'metadata': {
            'data_source': str(data_path),
            'total_experiments': len(raw_data['parameters']),
            'analysis_timestamp': str(Path(__file__).stat().st_mtime)
        }
    }
    
    try:
        # 保存为JSON格式
        save_analysis_results(
            complete_results,
            output_dir / "analysis_results.json",
            format='json'
        )
        logger.info("✓ 保存分析结果 (JSON格式)")
        
        # 保存为pickle格式（包含numpy数组）
        save_analysis_results(
            complete_results,
            output_dir / "analysis_results.pkl",
            format='pickle'
        )
        logger.info("✓ 保存分析结果 (Pickle格式)")
        
    except Exception as e:
        logger.error(f"保存结果时出错: {e}")
    
    # 8. 生成建议
    logger.info("\n步骤 8: 生成Scaling建议")
    
    # 为不同的计算预算生成建议
    test_budget = 1e20  # 100 EFLOPs
    recommendations = predictor.generate_recommendations(
        available_compute=test_budget,
        target_loss=4.0
    )
    
    if recommendations['status'] == 'success':
        logger.info(f"针对预算 {format_number(test_budget)} 的建议:")
        
        optimal = recommendations['optimal_configuration']
        logger.info(f"  - 推荐配置: {format_number(optimal['optimal_parameters'])} 参数")
        logger.info(f"  - 预期损失: {optimal['predicted_loss']:.4f}")
        
        for suggestion in recommendations.get('suggestions', []):
            logger.info(f"  - {suggestion}")
        
        # 显示替代方案
        if 'alternatives' in recommendations:
            logger.info("  替代方案:")
            for alt in recommendations['alternatives']:
                logger.info(f"    * {alt['name']}: {format_number(alt['parameters'])} 参数, "
                           f"损失 {alt['predicted_loss']:.4f}")
    
    # 9. 模型配置生成示例
    logger.info("\n步骤 9: 生成模型配置示例")
    
    # 生成几个不同大小的模型配置
    target_parameters = [1e8, 5e8, 1e9, 5e9, 1e10]  # 从100M到10B参数
    
    model_configs = generate_model_configs(
        target_parameters,
        scaling_strategy='balanced'
    )
    
    logger.info("生成的模型配置:")
    for i, config in enumerate(model_configs):
        logger.info(f"  配置 {i+1}: {format_number(config['estimated_parameters'])} 参数")
        logger.info(f"    - 层数: {config['num_layers']}")
        logger.info(f"    - 模型维度: {config['d_model']}")
        logger.info(f"    - 注意力头数: {config['num_heads']}")
        logger.info(f"    - FFN维度: {config['d_ff']}")
    
    logger.info("\n" + "=" * 60)
    logger.info("Scaling Laws分析完成！")
    logger.info(f"所有结果已保存到: {output_dir.absolute()}")
    logger.info("请查看生成的图表和分析报告。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("分析被用户中断")
    except Exception as e:
        logger.error(f"分析过程中发生错误: {e}")
        raise
