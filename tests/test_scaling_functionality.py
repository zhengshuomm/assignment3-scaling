#!/usr/bin/env python3
"""
Scaling Laws功能测试脚本

这个脚本测试cs336_scaling模块的所有主要功能，确保代码正确运行。

运行方式:
    python tests/test_scaling_functionality.py
"""

import logging
import sys
import traceback
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def test_model_imports():
    """测试模型模块导入"""
    logger.info("测试模型模块导入...")
    
    try:
        from cs336_scaling.model import BasicsTransformerLM, TransformerBlock, FFN
        logger.info("✓ 模型模块导入成功")
        
        # 测试模型创建
        model = BasicsTransformerLM(
            vocab_size=1000,
            context_length=128,
            d_model=256,
            num_layers=4,
            num_heads=8,
            d_ff=1024
        )
        
        # 测试参数计算
        params = model.get_num_params()
        logger.info(f"✓ 测试模型参数数量: {params:,}")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ 模型模块测试失败: {e}")
        traceback.print_exc()
        return False


def test_data_loading():
    """测试数据加载功能"""
    logger.info("测试数据加载功能...")
    
    try:
        from cs336_scaling.scaling_analysis import ScalingDataLoader
        
        # 测试从文件加载
        data_path = project_root / "data" / "isoflops_curves.json"
        loader = ScalingDataLoader(data_path)
        data = loader.get_data()
        
        logger.info(f"✓ 从文件加载数据成功，数据点数量: {len(data['parameters'])}")
        
        # 测试从列表加载
        test_data = [
            {"parameters": 1e6, "compute_budget": 1e18, "final_loss": 6.0},
            {"parameters": 1e7, "compute_budget": 1e18, "final_loss": 5.5},
            {"parameters": 1e8, "compute_budget": 1e18, "final_loss": 5.0}
        ]
        
        loader2 = ScalingDataLoader()
        loader2.load_from_list(test_data)
        data2 = loader2.get_data()
        
        logger.info(f"✓ 从列表加载数据成功，数据点数量: {len(data2['parameters'])}")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ 数据加载测试失败: {e}")
        traceback.print_exc()
        return False


def test_scaling_analysis():
    """测试scaling law分析功能"""
    logger.info("测试scaling law分析功能...")
    
    try:
        from cs336_scaling.scaling_analysis import ScalingDataLoader, ScalingLawAnalyzer
        
        # 加载数据
        data_path = project_root / "data" / "isoflops_curves.json"
        loader = ScalingDataLoader(data_path)
        data = loader.get_data()
        
        # 创建分析器
        analyzer = ScalingLawAnalyzer()
        
        # 测试单个幂律拟合
        budget_mask = data['compute_budget'] == 6e18
        params = data['parameters'][budget_mask]
        losses = data['final_loss'][budget_mask]
        
        if len(params) > 3:
            fit_result = analyzer.fit_power_law(params, losses, "test_model")
            logger.info(f"✓ 幂律拟合成功，R² = {fit_result['r2_score']:.4f}")
        
        # 测试计算效率分析
        efficiency_results = analyzer.analyze_compute_efficiency(data)
        logger.info(f"✓ 计算效率分析成功，分析了 {len(efficiency_results)} 个预算")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ scaling law分析测试失败: {e}")
        traceback.print_exc()
        return False


def test_prediction():
    """测试预测功能"""
    logger.info("测试预测功能...")
    
    try:
        from cs336_scaling.scaling_analysis import ScalingDataLoader, ScalingLawAnalyzer
        from cs336_scaling.prediction import ScalingPredictor
        
        # 准备数据和模型
        data_path = project_root / "data" / "isoflops_curves.json"
        loader = ScalingDataLoader(data_path)
        data = loader.get_data()
        
        analyzer = ScalingLawAnalyzer()
        efficiency_results = analyzer.analyze_compute_efficiency(data)
        
        # 创建预测器
        predictor = ScalingPredictor(efficiency_results)
        
        # 测试损失预测
        test_params = 1e9
        test_budget = 1e19
        predicted_loss = predictor.predict_loss(test_params, test_budget)
        logger.info(f"✓ 损失预测成功: 参数={test_params:.0e}, 预测损失={predicted_loss:.4f}")
        
        # 测试最优参数查找
        optimal_config = predictor.find_optimal_parameters(test_budget)
        logger.info(f"✓ 最优参数查找成功: {optimal_config['optimal_parameters']:.2e}")
        
        # 测试计算预算估算
        requirement = predictor.estimate_compute_requirement(5.0)
        if requirement['status'] == 'success':
            logger.info(f"✓ 计算预算估算成功")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ 预测功能测试失败: {e}")
        traceback.print_exc()
        return False


def test_visualization():
    """测试可视化功能"""
    logger.info("测试可视化功能...")
    
    try:
        from cs336_scaling.scaling_analysis import ScalingDataLoader, ScalingLawAnalyzer
        from cs336_scaling.visualization import ScalingVisualizer
        
        # 准备数据
        data_path = project_root / "data" / "isoflops_curves.json"
        loader = ScalingDataLoader(data_path)
        data = loader.get_data()
        
        analyzer = ScalingLawAnalyzer()
        efficiency_results = analyzer.analyze_compute_efficiency(data)
        
        # 创建可视化器
        visualizer = ScalingVisualizer(figsize=(10, 6))
        
        # 测试scaling curves绘制
        fig1 = visualizer.plot_scaling_curves(data, fitted_models=efficiency_results)
        logger.info("✓ scaling curves绘制成功")
        
        # 测试效率分析图
        fig2 = visualizer.plot_compute_efficiency(efficiency_results)
        logger.info("✓ 计算效率分析图绘制成功")
        
        # 清理图形
        import matplotlib.pyplot as plt
        plt.close('all')
        
        return True
        
    except Exception as e:
        logger.error(f"✗ 可视化功能测试失败: {e}")
        traceback.print_exc()
        return False


def test_utilities():
    """测试实用工具功能"""
    logger.info("测试实用工具功能...")
    
    try:
        from cs336_scaling.utils import (
            calculate_model_flops,
            estimate_model_parameters,
            generate_model_configs,
            validate_scaling_data
        )
        
        # 测试FLOPs计算
        flops_result = calculate_model_flops(
            vocab_size=50257,
            context_length=1024,
            d_model=768,
            num_layers=12,
            num_heads=12,
            d_ff=3072,
            sequence_length=512
        )
        logger.info(f"✓ FLOPs计算成功: {flops_result['total_flops']:.2e}")
        
        # 测试参数估算
        config = {
            'vocab_size': 50257,
            'context_length': 1024,
            'd_model': 768,
            'num_layers': 12,
            'd_ff': 3072
        }
        params = estimate_model_parameters(config)
        logger.info(f"✓ 参数估算成功: {params:,}")
        
        # 测试模型配置生成
        configs = generate_model_configs([1e8, 1e9], scaling_strategy='balanced')
        logger.info(f"✓ 模型配置生成成功，生成了 {len(configs)} 个配置")
        
        # 测试数据验证
        test_data = {
            'parameters': np.array([1e6, 1e7, 1e8]),
            'compute_budget': np.array([1e18, 1e18, 1e18]),
            'final_loss': np.array([6.0, 5.5, 5.0])
        }
        validation = validate_scaling_data(test_data)
        logger.info(f"✓ 数据验证成功: {'通过' if validation['is_valid'] else '失败'}")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ 实用工具测试失败: {e}")
        traceback.print_exc()
        return False


def test_end_to_end():
    """端到端集成测试"""
    logger.info("执行端到端集成测试...")
    
    try:
        from cs336_scaling.scaling_analysis import ScalingDataLoader, ScalingLawAnalyzer
        from cs336_scaling.prediction import ScalingPredictor
        from cs336_scaling.visualization import ScalingVisualizer
        from cs336_scaling.utils import save_analysis_results
        
        # 创建临时目录
        temp_dir = Path("temp_test_outputs")
        temp_dir.mkdir(exist_ok=True)
        
        # 1. 加载数据
        data_path = project_root / "data" / "isoflops_curves.json"
        loader = ScalingDataLoader(data_path)
        data = loader.get_data()
        
        # 2. 分析
        analyzer = ScalingLawAnalyzer()
        efficiency_results = analyzer.analyze_compute_efficiency(data)
        
        # 3. 预测
        predictor = ScalingPredictor(efficiency_results)
        trajectory = predictor.predict_scaling_trajectory([6e18, 1e19, 3e19])
        
        # 4. 可视化
        visualizer = ScalingVisualizer()
        fig = visualizer.plot_scaling_curves(data, fitted_models=efficiency_results)
        
        # 5. 保存结果
        results = {
            'efficiency_analysis': efficiency_results,
            'trajectory': trajectory
        }
        save_analysis_results(results, temp_dir / "test_results.json")
        
        # 清理
        import matplotlib.pyplot as plt
        plt.close('all')
        
        # 删除临时文件
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)
        
        logger.info("✓ 端到端集成测试成功")
        return True
        
    except Exception as e:
        logger.error(f"✗ 端到端集成测试失败: {e}")
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    logger.info("开始运行Scaling Laws功能测试")
    logger.info("=" * 60)
    
    test_functions = [
        ("模型模块", test_model_imports),
        ("数据加载", test_data_loading),
        ("Scaling分析", test_scaling_analysis),
        ("预测功能", test_prediction),
        ("可视化", test_visualization),
        ("实用工具", test_utilities),
        ("端到端集成", test_end_to_end)
    ]
    
    passed_tests = 0
    total_tests = len(test_functions)
    
    for test_name, test_func in test_functions:
        logger.info(f"\n正在测试: {test_name}")
        logger.info("-" * 40)
        
        try:
            if test_func():
                passed_tests += 1
                logger.info(f"✓ {test_name} 测试通过")
            else:
                logger.error(f"✗ {test_name} 测试失败")
        except Exception as e:
            logger.error(f"✗ {test_name} 测试出现异常: {e}")
    
    # 测试总结
    logger.info("\n" + "=" * 60)
    logger.info(f"测试完成！通过: {passed_tests}/{total_tests}")
    
    if passed_tests == total_tests:
        logger.info("🎉 所有测试都通过了！cs336_scaling模块工作正常。")
        return True
    else:
        logger.error(f"❌ 有 {total_tests - passed_tests} 个测试失败。请检查错误信息。")
        return False


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("测试被用户中断")
        sys.exit(1)
    except Exception as e:
        logger.error(f"测试过程中发生严重错误: {e}")
        traceback.print_exc()
        sys.exit(1)
