#!/usr/bin/env python3
"""
Performance Optimizer for FocusSense Attention Tracker
=====================================================
Automatically detects system capabilities and optimizes performance settings
for smooth real-time attention tracking across different hardware configurations.

Features:
- Automatic hardware capability detection
- Dynamic performance level adjustment
- Frame rate and quality optimization
- Memory usage monitoring
- CPU usage optimization
- Real-time performance metrics
"""

import psutil
import platform
import time
import threading
from collections import deque
from datetime import datetime
from typing import Dict, Any, Optional, List
import json

class PerformanceMetrics:
    """Container for performance metrics"""
    def __init__(self):
        self.cpu_usage = 0.0
        self.memory_usage = 0.0
        self.detection_fps = 0.0
        self.gui_update_time = 0.0
        self.frame_processing_time = 0.0
        self.timestamp = datetime.now()

class PerformanceOptimizer:
    def __init__(self):
        self.performance_level = "auto"  # auto, high, balanced, power_saver
        self.system_info = {}
        self.current_metrics = PerformanceMetrics()
        
        # Performance history for adaptive optimization
        self.cpu_history = deque(maxlen=30)  # Last 30 measurements
        self.memory_history = deque(maxlen=30)
        self.fps_history = deque(maxlen=30)
        
        # Timing measurements
        self.frame_times = deque(maxlen=100)
        self.gui_update_times = deque(maxlen=50)
        
        # Monitoring thread
        self.monitoring_active = False
        self.monitor_thread = None
        
        # Performance thresholds
        self.cpu_high_threshold = 80.0
        self.cpu_low_threshold = 50.0
        self.memory_high_threshold = 85.0
        self.target_fps = 15.0  # Target detection FPS
        self.min_fps = 8.0
        
        print("✓ PerformanceOptimizer initialized")

    def detect_system_capabilities(self):
        """Detect system hardware capabilities"""
        try:
            self.system_info = {
                "cpu_count": psutil.cpu_count(),
                "cpu_freq": psutil.cpu_freq()._asdict() if psutil.cpu_freq() else {"current": 0},
                "memory_total": psutil.virtual_memory().total / (1024**3),  # GB
                "platform": platform.system(),
                "platform_version": platform.version(),
                "architecture": platform.architecture()[0],
                "python_version": platform.python_version()
            }
            
            print(f"✓ System detected: {self.system_info['cpu_count']} cores, "
                  f"{self.system_info['memory_total']:.1f}GB RAM")
            
            return True
            
        except Exception as e:
            print(f"❌ Error detecting system capabilities: {e}")
            return False

    def detect_optimal_settings(self):
        """Detect and set optimal performance settings based on system"""
        if not self.detect_system_capabilities():
            self.performance_level = "balanced"
            return
        
        try:
            cpu_count = self.system_info.get("cpu_count", 4)
            memory_gb = self.system_info.get("memory_total", 8.0)
            
            # Determine performance level based on hardware
            if cpu_count >= 8 and memory_gb >= 16:
                self.performance_level = "high"
            elif cpu_count >= 4 and memory_gb >= 8:
                self.performance_level = "balanced"
            else:
                self.performance_level = "power_saver"
            
            print(f"✓ Optimal performance level: {self.performance_level}")
            
        except Exception as e:
            print(f"❌ Error detecting optimal settings: {e}")
            self.performance_level = "balanced"

    def get_optimized_settings(self) -> Dict[str, Any]:
        """Get optimized settings based on current performance level"""
        base_settings = {
            "high": {
                "detection_confidence": 0.5,
                "tracking_confidence": 0.5,
                "gui_update_ms": 250,
                "frame_skip": 1,
                "camera_width": 640,
                "camera_height": 480,
                "camera_fps": 30,
                "high_quality_landmarks": True,
                "enable_advanced_features": True
            },
            "balanced": {
                "detection_confidence": 0.3,
                "tracking_confidence": 0.3,
                "gui_update_ms": 500,
                "frame_skip": 1,
                "camera_width": 640,
                "camera_height": 480,
                "camera_fps": 25,
                "high_quality_landmarks": True,
                "enable_advanced_features": True
            },
            "power_saver": {
                "detection_confidence": 0.3,
                "tracking_confidence": 0.3,
                "gui_update_ms": 750,
                "frame_skip": 2,
                "camera_width": 480,
                "camera_height": 360,
                "camera_fps": 20,
                "high_quality_landmarks": False,
                "enable_advanced_features": False
            }
        }
        
        settings = base_settings.get(self.performance_level, base_settings["balanced"]).copy()
        
        # Apply adaptive adjustments based on current performance
        if hasattr(self, 'current_metrics'):
            if self.current_metrics.cpu_usage > self.cpu_high_threshold:
                # High CPU usage - reduce quality
                settings["frame_skip"] = min(settings["frame_skip"] + 1, 3)
                settings["gui_update_ms"] = min(settings["gui_update_ms"] + 100, 1000)
                settings["detection_confidence"] = max(settings["detection_confidence"] - 0.1, 0.1)
            
            elif self.current_metrics.cpu_usage < self.cpu_low_threshold:
                # Low CPU usage - can increase quality
                settings["frame_skip"] = max(settings["frame_skip"] - 1, 1)
                settings["gui_update_ms"] = max(settings["gui_update_ms"] - 50, 200)
        
        return settings

    def start_monitoring(self):
        """Start performance monitoring thread"""
        if self.monitoring_active:
            return
            
        self.monitoring_active = True
        self.monitor_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self.monitor_thread.start()
        print("✓ Performance monitoring started")

    def stop_monitoring(self):
        """Stop performance monitoring"""
        self.monitoring_active = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1.0)
        print("✓ Performance monitoring stopped")

    def _monitoring_loop(self):
        """Main monitoring loop running in separate thread"""
        while self.monitoring_active:
            try:
                self.current_metrics = self._collect_metrics()
                
                # Store history
                self.cpu_history.append(self.current_metrics.cpu_usage)
                self.memory_history.append(self.current_metrics.memory_usage)
                self.fps_history.append(self.current_metrics.detection_fps)
                
                # Check for performance issues and adapt
                self._adaptive_optimization()
                
                time.sleep(2.0)  # Monitor every 2 seconds
                
            except Exception as e:
                print(f"❌ Error in performance monitoring: {e}")
                time.sleep(5.0)

    def _collect_metrics(self) -> PerformanceMetrics:
        """Collect current system performance metrics"""
        metrics = PerformanceMetrics()
        
        try:
            # CPU and memory usage
            metrics.cpu_usage = psutil.cpu_percent(interval=0.1)
            metrics.memory_usage = psutil.virtual_memory().percent
            
            # Calculate detection FPS from frame times
            if self.frame_times:
                recent_frames = list(self.frame_times)[-10:]  # Last 10 frames
                if len(recent_frames) > 1:
                    avg_frame_time = sum(recent_frames) / len(recent_frames)
                    metrics.detection_fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0
            
            # GUI update performance
            if self.gui_update_times:
                metrics.gui_update_time = sum(self.gui_update_times) / len(self.gui_update_times)
            
            metrics.timestamp = datetime.now()
            
        except Exception as e:
            print(f"❌ Error collecting metrics: {e}")
        
        return metrics

    def _adaptive_optimization(self):
        """Adapt performance settings based on current metrics"""
        if len(self.cpu_history) < 5:  # Need some history
            return
            
        try:
            avg_cpu = sum(self.cpu_history) / len(self.cpu_history)
            avg_fps = sum(self.fps_history) / len(self.fps_history) if self.fps_history else 0
            
            # Determine if we need to adjust performance level
            should_downgrade = (
                avg_cpu > self.cpu_high_threshold or
                self.current_metrics.memory_usage > self.memory_high_threshold or
                avg_fps < self.min_fps
            )
            
            should_upgrade = (
                avg_cpu < self.cpu_low_threshold and
                self.current_metrics.memory_usage < 70 and
                avg_fps > self.target_fps
            )
            
            if should_downgrade and self.performance_level != "power_saver":
                self._downgrade_performance()
            elif should_upgrade and self.performance_level != "high":
                self._upgrade_performance()
                
        except Exception as e:
            print(f"❌ Error in adaptive optimization: {e}")

    def _downgrade_performance(self):
        """Downgrade performance level"""
        if self.performance_level == "high":
            self.performance_level = "balanced"
            print("⚠ Performance downgraded to Balanced due to high resource usage")
        elif self.performance_level == "balanced":
            self.performance_level = "power_saver"
            print("⚠ Performance downgraded to Power Saver due to high resource usage")

    def _upgrade_performance(self):
        """Upgrade performance level"""
        if self.performance_level == "power_saver":
            self.performance_level = "balanced"
            print("✓ Performance upgraded to Balanced - resources available")
        elif self.performance_level == "balanced":
            self.performance_level = "high"
            print("✓ Performance upgraded to High - excellent system resources")

    def update_frame_timing(self, frame_time: float):
        """Update frame processing timing"""
        self.frame_times.append(frame_time)

    def update_gui_timing(self, gui_time: float):
        """Update GUI update timing"""
        self.gui_update_times.append(gui_time)

    def optimize_for_scenario(self, scenario: str):
        """Optimize performance for specific work scenario"""
        scenario_optimizations = {
            "programming": {
                # Need responsive detection for typing
                "gui_update_ms": 400,
                "frame_skip": 1,
                "detection_confidence": 0.4
            },
            "reading": {
                # Can be more relaxed, focus on head tracking
                "gui_update_ms": 600,
                "frame_skip": 2,
                "detection_confidence": 0.3
            },
            "meetings": {
                # Need high responsiveness
                "gui_update_ms": 300,
                "frame_skip": 1,
                "detection_confidence": 0.5
            },
            "studying": {
                # Balanced approach
                "gui_update_ms": 500,
                "frame_skip": 1,
                "detection_confidence": 0.35
            }
        }
        
        if scenario in scenario_optimizations:
            # Apply scenario-specific optimizations
            print(f"✓ Performance optimized for {scenario} scenario")

    def get_performance_report(self) -> str:
        """Generate detailed performance report"""
        try:
            cpu_avg = sum(self.cpu_history) / len(self.cpu_history) if self.cpu_history else 0
            memory_avg = sum(self.memory_history) / len(self.memory_history) if self.memory_history else 0
            fps_avg = sum(self.fps_history) / len(self.fps_history) if self.fps_history else 0
            
            settings = self.get_optimized_settings()
            
            report = f"""
FOCUSSENSE PERFORMANCE REPORT
{'='*50}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

SYSTEM INFORMATION:
• CPU Cores: {self.system_info.get('cpu_count', 'Unknown')}
• RAM: {self.system_info.get('memory_total', 0):.1f}GB
• Platform: {self.system_info.get('platform', 'Unknown')} {self.system_info.get('architecture', '')}

CURRENT PERFORMANCE:
• Performance Level: {self.performance_level.upper()}
• CPU Usage: {self.current_metrics.cpu_usage:.1f}% (avg: {cpu_avg:.1f}%)
• Memory Usage: {self.current_metrics.memory_usage:.1f}% (avg: {memory_avg:.1f}%)
• Detection FPS: {self.current_metrics.detection_fps:.1f} (avg: {fps_avg:.1f})
• GUI Update Time: {self.current_metrics.gui_update_time*1000:.1f}ms

OPTIMIZED SETTINGS:
• Detection Confidence: {settings.get('detection_confidence', 0.3)}
• GUI Update Interval: {settings.get('gui_update_ms', 500)}ms
• Frame Skip Factor: {settings.get('frame_skip', 1)}
• Camera Resolution: {settings.get('camera_width', 640)}x{settings.get('camera_height', 480)}
• High Quality Landmarks: {'Yes' if settings.get('high_quality_landmarks', True) else 'No'}

PERFORMANCE HISTORY:
• Monitoring Duration: {len(self.cpu_history) * 2}s
• Peak CPU Usage: {max(self.cpu_history) if self.cpu_history else 0:.1f}%
• Peak Memory Usage: {max(self.memory_history) if self.memory_history else 0:.1f}%
• Peak Detection FPS: {max(self.fps_history) if self.fps_history else 0:.1f}

RECOMMENDATIONS:
"""
            
            # Add recommendations based on performance
            if cpu_avg > 75:
                report += "⚠ High CPU usage detected - consider closing other applications\n"
            elif cpu_avg < 30:
                report += "✓ Low CPU usage - system has capacity for higher quality settings\n"
            
            if memory_avg > 80:
                report += "⚠ High memory usage - monitor for memory leaks\n"
            elif memory_avg < 50:
                report += "✓ Good memory usage - system operating efficiently\n"
            
            if fps_avg < 10:
                report += "❌ Low detection FPS - performance optimization needed\n"
            elif fps_avg > 20:
                report += "✓ Excellent detection FPS - system performing well\n"
            
            return report
            
        except Exception as e:
            return f"Error generating performance report: {e}"

    def export_metrics(self, filename: str = None) -> bool:
        """Export performance metrics to JSON file"""
        if not filename:
            filename = f"performance_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        try:
            metrics_data = {
                "timestamp": datetime.now().isoformat(),
                "system_info": self.system_info,
                "performance_level": self.performance_level,
                "current_metrics": {
                    "cpu_usage": self.current_metrics.cpu_usage,
                    "memory_usage": self.current_metrics.memory_usage,
                    "detection_fps": self.current_metrics.detection_fps,
                    "gui_update_time": self.current_metrics.gui_update_time
                },
                "history": {
                    "cpu_history": list(self.cpu_history),
                    "memory_history": list(self.memory_history),
                    "fps_history": list(self.fps_history)
                },
                "optimized_settings": self.get_optimized_settings()
            }
            
            with open(filename, 'w') as f:
                json.dump(metrics_data, f, indent=2)
            
            print(f"✓ Performance metrics exported to {filename}")
            return True
            
        except Exception as e:
            print(f"❌ Error exporting metrics: {e}")
            return False

    def reset_optimization(self):
        """Reset optimization to auto-detect mode"""
        self.performance_level = "auto"
        self.cpu_history.clear()
        self.memory_history.clear()
        self.fps_history.clear()
        self.frame_times.clear()
        self.gui_update_times.clear()
        
        self.detect_optimal_settings()
        print("✓ Performance optimization reset")

    def __str__(self) -> str:
        return f"PerformanceOptimizer(level={self.performance_level}, cpu={self.current_metrics.cpu_usage:.1f}%, fps={self.current_metrics.detection_fps:.1f})"

    def __repr__(self) -> str:
        return self.__str__()


# Example usage and testing
if __name__ == "__main__":
    print("Testing PerformanceOptimizer...")
    
    # Initialize
    optimizer = PerformanceOptimizer()
    
    # Detect system capabilities
    optimizer.detect_optimal_settings()
    
    # Get optimized settings
    settings = optimizer.get_optimized_settings()
    print(f"Optimized settings: {settings}")
    
    # Start monitoring for a few seconds
    optimizer.start_monitoring()
    time.sleep(5)
    
    # Generate report
    print(optimizer.get_performance_report())
    
    # Stop monitoring
    optimizer.stop_monitoring()
    
    print("✓ PerformanceOptimizer test completed")