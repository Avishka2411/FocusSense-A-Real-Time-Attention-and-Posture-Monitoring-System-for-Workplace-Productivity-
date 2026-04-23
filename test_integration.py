#!/usr/bin/env python3
"""
FocusSense Enhanced Integration Test
===================================
Test script to verify all enhanced components work together correctly.
Tests configuration management, performance optimization, and integration.
"""

import sys
import os
import time
import tempfile
import shutil
from datetime import datetime

def test_config_manager():
    """Test configuration manager functionality"""
    print("Testing ConfigManager...")
    
    try:
        from config_manager import ConfigManager
        
        # Test with temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
            config_file = tmp.name
        
        # Initialize config manager
        config = ConfigManager(config_file)
        
        # Test basic get/set operations
        assert config.get('attention_thresholds', 'head_tilt_normal') == 35
        config.set('attention_thresholds', 'head_tilt_normal', 40)
        assert config.get('attention_thresholds', 'head_tilt_normal') == 40
        
        # Test scenario updates
        config.update_for_work_scenario('programming')
        programming_tolerance = config.get('movement_analysis', 'typing_tolerance')
        assert programming_tolerance == 0.20  # Programming scenario value
        
        # Test validation
        valid, errors = config.validate_config()
        assert valid, f"Config validation failed: {errors}"
        
        # Test save/load
        config.save_config()
        
        # Load new instance
        config2 = ConfigManager(config_file)
        assert config2.get('attention_thresholds', 'head_tilt_normal') == 40
        
        # Cleanup
        os.unlink(config_file)
        
        print("✓ ConfigManager tests passed")
        return True
        
    except Exception as e:
        print(f"❌ ConfigManager test failed: {e}")
        return False

def test_performance_optimizer():
    """Test performance optimizer functionality"""
    print("Testing PerformanceOptimizer...")
    
    try:
        from performance_optimizer import PerformanceOptimizer
        
        # Initialize optimizer
        optimizer = PerformanceOptimizer()
        
        # Test system detection
        assert optimizer.detect_system_capabilities()
        assert 'cpu_count' in optimizer.system_info
        assert 'memory_total' in optimizer.system_info
        
        # Test optimal settings detection
        optimizer.detect_optimal_settings()
        assert optimizer.performance_level in ['high', 'balanced', 'power_saver']
        
        # Test optimized settings
        settings = optimizer.get_optimized_settings()
        required_keys = ['detection_confidence', 'gui_update_ms', 'frame_skip', 
                        'camera_width', 'camera_height']
        for key in required_keys:
            assert key in settings, f"Missing setting: {key}"
        
        # Test performance monitoring (brief test)
        optimizer.start_monitoring()
        time.sleep(2)  # Monitor for 2 seconds
        optimizer.stop_monitoring()
        
        # Check metrics were collected
        assert hasattr(optimizer, 'current_metrics')
        assert optimizer.current_metrics.timestamp is not None
        
        # Test scenario optimization
        optimizer.optimize_for_scenario('programming')
        
        # Test performance report generation
        report = optimizer.get_performance_report()
        assert 'PERFORMANCE REPORT' in report
        assert 'SYSTEM INFORMATION' in report
        
        print("✓ PerformanceOptimizer tests passed")
        return True
        
    except Exception as e:
        print(f"❌ PerformanceOptimizer test failed: {e}")
        return False

def test_enhanced_pose_detector():
    """Test enhanced pose detector functionality"""
    print("Testing Enhanced PoseDetector...")
    
    try:
        from config_manager import ConfigManager
        from performance_optimizer import PerformanceOptimizer
        from pose_detector_enhanced import PoseDetector
        
        # Initialize components
        config = ConfigManager()
        optimizer = PerformanceOptimizer()
        optimizer.detect_optimal_settings()
        
        pose_detector = PoseDetector(config, optimizer)
        
        # Test that pose detector was initialized with optimized settings
        assert pose_detector.config_manager is config
        assert pose_detector.performance_optimizer is optimizer
        assert hasattr(pose_detector, 'frame_skip_factor')
        
        # Test performance settings update
        pose_detector.update_performance_settings(optimizer)
        
        # Test cleanup
        pose_detector.cleanup()
        
        print("✓ Enhanced PoseDetector tests passed")
        return True
        
    except Exception as e:
        print(f"❌ Enhanced PoseDetector test failed: {e}")
        return False

def test_enhanced_attention_analyzer():
    """Test enhanced attention analyzer functionality"""
    print("Testing Enhanced AttentionAnalyzer...")
    
    try:
        from config_manager import ConfigManager
        from improved_attention_analyzer_enhanced import ImprovedAttentionAnalyzer
        
        # Initialize components
        config = ConfigManager()
        analyzer = ImprovedAttentionAnalyzer(config)
        
        # Test that analyzer was initialized with config
        assert analyzer.config_manager is config
        assert analyzer.head_tilt_threshold == config.get('attention_thresholds', 'head_tilt_normal')
        
        # Test config update
        config.set('attention_thresholds', 'head_tilt_normal', 45)
        analyzer.update_config(config)
        assert analyzer.head_tilt_threshold == 45
        
        # Test scenario-based configuration
        config.update_for_work_scenario('reading')
        analyzer.update_config(config)
        
        print("✓ Enhanced AttentionAnalyzer tests passed")
        return True
        
    except Exception as e:
        print(f"❌ Enhanced AttentionAnalyzer test failed: {e}")
        return False

def test_integration():
    """Test integration between all components"""
    print("Testing Component Integration...")
    
    try:
        from config_manager import ConfigManager
        from performance_optimizer import PerformanceOptimizer
        from pose_detector_enhanced import PoseDetector
        from improved_attention_analyzer_enhanced import ImprovedAttentionAnalyzer
        from data_logger import DataLogger
        
        # Initialize all components
        config = ConfigManager()
        optimizer = PerformanceOptimizer()
        optimizer.detect_optimal_settings()
        
        pose_detector = PoseDetector(config, optimizer)
        analyzer = ImprovedAttentionAnalyzer(config)
        data_logger = DataLogger()
        
        # Test scenario change integration
        config.update_for_work_scenario('programming')
        analyzer.update_config(config)
        pose_detector.update_performance_settings(optimizer)
        
        # Verify configuration propagation
        assert analyzer.typing_movement_tolerance == config.get('movement_analysis', 'typing_tolerance')
        
        # Test performance level changes
        original_level = optimizer.performance_level
        optimizer.performance_level = 'power_saver'
        settings = optimizer.get_optimized_settings()
        
        # Verify performance settings are applied
        assert settings['frame_skip'] >= 2  # Power saver should have higher frame skip
        assert settings['gui_update_ms'] >= 750  # Power saver should have slower updates
        
        # Restore original level
        optimizer.performance_level = original_level
        
        # Test data logging integration
        session_name = data_logger.start_session("integration_test")
        assert session_name is not None
        
        # Cleanup
        pose_detector.cleanup()
        
        print("✓ Component integration tests passed")
        return True
        
    except Exception as e:
        print(f"❌ Component integration test failed: {e}")
        return False

def test_configuration_persistence():
    """Test configuration file persistence and scenarios"""
    print("Testing Configuration Persistence...")
    
    try:
        from config_manager import ConfigManager
        
        # Test with temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            config_file = os.path.join(temp_dir, "test_config.json")
            
            # Create and configure
            config1 = ConfigManager(config_file)
            config1.update_for_work_scenario('programming')
            config1.set('attention_thresholds', 'head_tilt_normal', 42)
            config1.save_config()
            
            # Load in new instance
            config2 = ConfigManager(config_file)
            
            # Verify settings persisted
            assert config2.get('attention_thresholds', 'head_tilt_normal') == 42
            assert config2.get('metadata', 'current_scenario') == 'programming'
            assert config2.get('movement_analysis', 'typing_tolerance') == 0.20  # Programming value
            
            # Test export/import
            export_file = os.path.join(temp_dir, "exported_config.json")
            config2.export_config(export_file)
            
            config3 = ConfigManager()
            config3.import_config(export_file)
            assert config3.get('attention_thresholds', 'head_tilt_normal') == 42
        
        print("✓ Configuration persistence tests passed")
        return True
        
    except Exception as e:
        print(f"❌ Configuration persistence test failed: {e}")
        return False

def test_performance_adaptation():
    """Test performance adaptation under different conditions"""
    print("Testing Performance Adaptation...")
    
    try:
        from performance_optimizer import PerformanceOptimizer
        
        optimizer = PerformanceOptimizer()
        optimizer.detect_optimal_settings()
        
        # Test high CPU scenario
        optimizer.current_metrics.cpu_usage = 85.0  # High CPU
        optimizer.current_metrics.memory_usage = 90.0  # High memory
        
        # Manually trigger adaptation (normally done in monitoring loop)
        optimizer._adaptive_optimization()
        
        # Should have downgraded performance
        degraded_settings = optimizer.get_optimized_settings()
        assert degraded_settings['frame_skip'] >= 2
        assert degraded_settings['gui_update_ms'] >= 600
        
        # Test low resource scenario
        optimizer.current_metrics.cpu_usage = 30.0  # Low CPU
        optimizer.current_metrics.memory_usage = 40.0  # Low memory
        
        # Fill some history to enable upgrade
        for _ in range(10):
            optimizer.cpu_history.append(30.0)
            optimizer.memory_history.append(40.0)
            optimizer.fps_history.append(20.0)
        
        optimizer._adaptive_optimization()
        
        print("✓ Performance adaptation tests passed")
        return True
        
    except Exception as e:
        print(f"❌ Performance adaptation test failed: {e}")
        return False

def run_all_tests():
    """Run all integration tests"""
    print("🧪 FocusSense Enhanced Integration Test Suite")
    print("=" * 60)
    
    tests = [
        test_config_manager,
        test_performance_optimizer,
        test_enhanced_pose_detector,
        test_enhanced_attention_analyzer,
        test_integration,
        test_configuration_persistence,
        test_performance_adaptation
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"❌ Test {test.__name__} crashed: {e}")
            failed += 1
        print()
    
    print("=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All tests passed! FocusSense Enhanced is ready.")
    else:
        print(f"⚠️ {failed} tests failed. Please check the issues above.")
    
    return failed == 0

def check_dependencies():
    """Check if all required dependencies are available"""
    print("Checking dependencies...")
    
    required_modules = [
        'cv2', 'mediapipe', 'numpy', 'pandas', 
        'matplotlib', 'PIL', 'tkinter', 'psutil'
    ]
    
    missing = []
    
    for module in required_modules:
        try:
            if module == 'cv2':
                import cv2
            elif module == 'PIL':
                from PIL import Image
            elif module == 'tkinter':
                import tkinter
            else:
                __import__(module)
        except ImportError:
            missing.append(module)
    
    if missing:
        print(f"❌ Missing dependencies: {', '.join(missing)}")
        print("Install with: pip install opencv-python mediapipe numpy pandas matplotlib Pillow psutil")
        return False
    
    print("✓ All dependencies available")
    return True

if __name__ == "__main__":
    print("FocusSense Enhanced - Integration Test Suite")
    print(f"Test started at: {datetime.now()}")
    print()
    
    # Check dependencies first
    if not check_dependencies():
        sys.exit(1)
    
    # Add current directory to Python path for imports
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    
    # Run tests
    success = run_all_tests()
    
    if success:
        print("\n🚀 FocusSense Enhanced is ready to run!")
        print("Execute: python main_enhanced.py")
        sys.exit(0)
    else:
        print("\n💥 Some tests failed. Please fix issues before running.")
        sys.exit(1)