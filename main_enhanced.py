#!/usr/bin/env python3
"""
FocusSense Enhanced - Complete Attention Tracker with Configuration & Performance Optimization
===============================================================================================

A computer vision-based application that tracks attention levels by analyzing
posture, head position, and movement patterns during work or study sessions.

ENHANCED VERSION FEATURES:
- Configuration management with work scenario presets
- Performance optimization for different hardware
- Better tolerance for normal work movements (typing, reading)
- Personalized posture calibration
- Forgiveness for brief distractions
- Work-context aware scoring
- Real-time performance monitoring

Author: AI Assistant (Enhanced Version)
Date: 2025
"""

import sys
import os
import traceback
import time
from datetime import datetime

# Import our custom modules
from config_manager import ConfigManager
from performance_optimizer import PerformanceOptimizer
from pose_detector_enhanced import PoseDetector
from improved_attention_analyzer_enhanced import ImprovedAttentionAnalyzer as AttentionAnalyzer
from data_logger import DataLogger

# GUI modules
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
from PIL import Image, ImageTk
import threading
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
from datetime import datetime, timedelta

class EnhancedFocusSenseGUI:
    def __init__(self, pose_detector, attention_analyzer, data_logger, config_manager, performance_optimizer):
        self.pose_detector = pose_detector
        self.attention_analyzer = attention_analyzer
        self.data_logger = data_logger
        self.config_manager = config_manager
        self.performance_optimizer = performance_optimizer
        
        self.root = tk.Tk()
        self.root.title("FocusSense Enhanced - Intelligent Attention Tracker")
        self.root.geometry("1500x1000")
        self.root.configure(bg='#f0f0f0')
        
        # Video capture
        self.cap = None
        self.is_running = False
        self.current_frame = None
        
        # Session management
        self.current_session = None
        self.session_start_time = None
        
        # Statistics
        self.current_attention_score = 0
        self.current_posture_score = 0
        self.current_movement_score = 0
        self.current_head_analysis = None
        self.current_posture_analysis = None
        self.current_movement_analysis = None
        
        # GUI update flag
        self.gui_update_running = False
        self.update_gui_interval = 500  # Default, can be optimized
        
        self.setup_gui()

    def setup_gui(self):
        """Setup the enhanced GUI components"""
        # Create main frames
        self.control_frame = ttk.Frame(self.root)
        self.control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.main_content_frame = ttk.Frame(self.root)
        self.main_content_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.stats_frame = ttk.Frame(self.root)
        self.stats_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.setup_control_panel()
        self.setup_main_content()
        self.setup_stats_panel()

    def setup_control_panel(self):
        """Setup the enhanced control panel with buttons and status info"""
        # Control buttons frame
        button_frame = ttk.Frame(self.control_frame)
        button_frame.pack(side=tk.LEFT)
        
        self.start_button = ttk.Button(button_frame, text="🎥 Start Tracking", 
                                      command=self.start_tracking, style='Success.TButton')
        self.start_button.pack(side=tk.LEFT, padx=5)
        
        self.stop_button = ttk.Button(button_frame, text="⏹ Stop Tracking", 
                                     command=self.stop_tracking, state=tk.DISABLED, 
                                     style='Danger.TButton')
        self.stop_button.pack(side=tk.LEFT, padx=5)
        
        self.save_button = ttk.Button(button_frame, text="💾 Save Session", 
                                     command=self.save_session, state=tk.DISABLED)
        self.save_button.pack(side=tk.LEFT, padx=5)
        
        self.load_button = ttk.Button(button_frame, text="📁 Load Session", 
                                     command=self.load_session)
        self.load_button.pack(side=tk.LEFT, padx=5)
        
        self.export_button = ttk.Button(button_frame, text="📊 Export CSV", 
                                       command=self.export_session, state=tk.DISABLED)
        self.export_button.pack(side=tk.LEFT, padx=5)
        
        # Scenario selection frame
        scenario_frame = ttk.Frame(self.control_frame)
        scenario_frame.pack(side=tk.LEFT, padx=(20, 10))
        
        ttk.Label(scenario_frame, text="Work Scenario:", font=('Arial', 9, 'bold')).pack(side=tk.LEFT)
        
        self.scenario_var = tk.StringVar(value="default")
        scenario_combo = ttk.Combobox(scenario_frame, textvariable=self.scenario_var, 
                                     values=["default", "programming", "reading", "meetings", "studying"],
                                     state="readonly", width=12)
        scenario_combo.pack(side=tk.LEFT, padx=(5, 0))
        scenario_combo.bind("<<ComboboxSelected>>", self.change_scenario)
        
        # Status info frame
        info_frame = ttk.Frame(self.control_frame)
        info_frame.pack(side=tk.RIGHT)
        
        # Performance level display
        self.perf_level_label = ttk.Label(info_frame, text="Performance: Auto", 
                                         font=('Arial', 9), foreground='blue')
        self.perf_level_label.pack(side=tk.RIGHT, padx=10)
        
        # Calibration status
        self.calibration_label = ttk.Label(info_frame, text="Ready to calibrate", 
                                          font=('Arial', 9), foreground='orange')
        self.calibration_label.pack(side=tk.RIGHT, padx=10)
        
        self.session_label = ttk.Label(info_frame, text="No active session", 
                                      font=('Arial', 10, 'bold'))
        self.session_label.pack(side=tk.RIGHT, padx=5)
        
        self.status_label = ttk.Label(info_frame, text="Ready", foreground='green')
        self.status_label.pack(side=tk.RIGHT, padx=5)

    def setup_main_content(self):
        """Setup the main content area with enhanced video and stats"""
        # Left side - Video display
        video_container = ttk.LabelFrame(self.main_content_frame, text="Live Camera Feed", padding=10)
        video_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        self.video_label = ttk.Label(video_container, 
                                    text="🚀 FocusSense Enhanced Ready!\n\nClick 'Start Tracking' to begin intelligent monitoring\n\n✨ NEW FEATURES:\n• Smart work scenario detection\n• Performance auto-optimization\n• Personalized posture calibration\n• Context-aware scoring\n• Real-time adaptation", 
                                    justify=tk.CENTER, font=('Arial', 12))
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        # Right side - Enhanced statistics
        stats_container = ttk.LabelFrame(self.main_content_frame, text="Intelligent Analytics", padding=10)
        stats_container.pack(side=tk.RIGHT, fill=tk.Y, padx=(5, 0))
        
        # Overall attention score with trend
        ttk.Label(stats_container, text="Overall Attention Score", 
                 font=('Arial', 12, 'bold')).pack(pady=(0, 5))
        
        self.attention_score_frame = ttk.Frame(stats_container)
        self.attention_score_frame.pack(pady=(0, 15))
        
        self.attention_score_label = ttk.Label(self.attention_score_frame, text="0%", 
                                              font=('Arial', 28, 'bold'), foreground='blue')
        self.attention_score_label.pack()
        
        self.attention_status_label = ttk.Label(self.attention_score_frame, text="Not tracking")
        self.attention_status_label.pack()
        
        self.trend_label = ttk.Label(self.attention_score_frame, text="", font=('Arial', 9))
        self.trend_label.pack()
        
        # Individual metrics with enhanced context
        metrics_frame = ttk.LabelFrame(stats_container, text="Smart Metrics", padding=10)
        metrics_frame.pack(fill=tk.X, pady=(0, 15))
        
        # Head Position
        ttk.Label(metrics_frame, text="Head Position:", font=('Arial', 10, 'bold')).pack(anchor='w')
        self.head_status_label = ttk.Label(metrics_frame, text="Unknown")
        self.head_status_label.pack(anchor='w', pady=(0, 3))
        
        self.head_progress = ttk.Progressbar(metrics_frame, length=220, mode='determinate')
        self.head_progress.pack(anchor='w', pady=(0, 8))
        
        # Posture
        ttk.Label(metrics_frame, text="Posture Quality:", font=('Arial', 10, 'bold')).pack(anchor='w')
        self.posture_status_label = ttk.Label(metrics_frame, text="Unknown")
        self.posture_status_label.pack(anchor='w', pady=(0, 3))
        
        self.posture_progress = ttk.Progressbar(metrics_frame, length=220, mode='determinate')
        self.posture_progress.pack(anchor='w', pady=(0, 8))
        
        # Movement
        ttk.Label(metrics_frame, text="Movement Analysis:", font=('Arial', 10, 'bold')).pack(anchor='w')
        self.movement_status_label = ttk.Label(metrics_frame, text="Unknown")
        self.movement_status_label.pack(anchor='w', pady=(0, 3))
        
        self.movement_progress = ttk.Progressbar(metrics_frame, length=220, mode='determinate')
        self.movement_progress.pack(anchor='w', pady=(0, 15))
        
        # Enhanced session statistics
        session_frame = ttk.LabelFrame(stats_container, text="Session Intelligence", padding=10)
        session_frame.pack(fill=tk.X)
        
        self.session_time_label = ttk.Label(session_frame, text="Duration: 00:00:00")
        self.session_time_label.pack(anchor='w', pady=1)
        
        self.avg_attention_label = ttk.Label(session_frame, text="Avg Attention: 0%")
        self.avg_attention_label.pack(anchor='w', pady=1)
        
        self.excellent_focus_label = ttk.Label(session_frame, text="Excellent Focus: 0%")
        self.excellent_focus_label.pack(anchor='w', pady=1)
        
        self.moderate_focus_label = ttk.Label(session_frame, text="Good Focus: 0%")
        self.moderate_focus_label.pack(anchor='w', pady=1)
        
        self.poor_focus_label = ttk.Label(session_frame, text="Needs Attention: 0%")
        self.poor_focus_label.pack(anchor='w', pady=1)
        
        self.data_points_label = ttk.Label(session_frame, text="Data Points: 0")
        self.data_points_label.pack(anchor='w', pady=1)

    def setup_stats_panel(self):
        """Setup the enhanced statistics and graph panel"""
        notebook = ttk.Notebook(self.stats_frame)
        notebook.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Real-time Graph tab
        graph_tab = ttk.Frame(notebook)
        notebook.add(graph_tab, text="📊 Live Analytics")
        
        # Create matplotlib figure for real-time graph
        plt.style.use('default')
        self.fig, self.ax = plt.subplots(figsize=(15, 6))
        self.fig.patch.set_facecolor('white')
        
        self.canvas = FigureCanvasTkAgg(self.fig, graph_tab)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Initialize empty graph
        self.attention_line, = self.ax.plot([], [], 'b-', linewidth=3, label='Attention Score', alpha=0.8)
        self.posture_line, = self.ax.plot([], [], 'g-', linewidth=2, label='Posture Score', alpha=0.7)
        self.movement_line, = self.ax.plot([], [], 'r-', linewidth=2, label='Movement Score', alpha=0.7)
        
        self.ax.set_ylim(0, 100)
        self.ax.set_ylabel('Score (%)', fontsize=12)
        self.ax.set_xlabel('Time', fontsize=12)
        self.ax.set_title('FocusSense Enhanced - Real-time Intelligence', fontsize=14, fontweight='bold')
        self.ax.legend(loc='upper right')
        self.ax.grid(True, alpha=0.3)
        
        # Add enhanced reference lines
        self.ax.axhline(y=70, color='green', linestyle='--', alpha=0.6, label='Excellent threshold')
        self.ax.axhline(y=50, color='orange', linestyle='--', alpha=0.6, label='Good threshold')
        
        # Detailed Statistics tab
        stats_tab = ttk.Frame(notebook)
        notebook.add(stats_tab, text="📈 Detailed Analytics")
        
        stats_scroll_frame = ttk.Frame(stats_tab)
        stats_scroll_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.stats_text = tk.Text(stats_scroll_frame, height=10, wrap=tk.WORD, font=('Consolas', 10))
        stats_scrollbar = ttk.Scrollbar(stats_scroll_frame, orient=tk.VERTICAL, command=self.stats_text.yview)
        self.stats_text.configure(yscrollcommand=stats_scrollbar.set)
        
        self.stats_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        stats_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Configuration & Performance tab
        config_tab = ttk.Frame(notebook)
        notebook.add(config_tab, text="⚙️ Configuration & Performance")
        
        # Create two columns for config tab
        left_config_frame = ttk.LabelFrame(config_tab, text="Performance Monitor", padding=10)
        left_config_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5, 2.5), pady=5)
        
        right_config_frame = ttk.LabelFrame(config_tab, text="Quick Settings", padding=10)
        right_config_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(2.5, 5), pady=5)
        
        self.setup_performance_display(left_config_frame)
        self.setup_configuration_controls(right_config_frame)

    def setup_performance_display(self, parent_frame):
        """Setup performance monitoring display"""
        # Performance metrics
        self.perf_cpu_label = ttk.Label(parent_frame, text="CPU: ---%")
        self.perf_cpu_label.pack(anchor='w', pady=2)
        
        self.perf_memory_label = ttk.Label(parent_frame, text="Memory: ---%")
        self.perf_memory_label.pack(anchor='w', pady=2)
        
        self.perf_fps_label = ttk.Label(parent_frame, text="Detection FPS: ---")
        self.perf_fps_label.pack(anchor='w', pady=2)
        
        self.perf_current_level_label = ttk.Label(parent_frame, text="Current Level: Auto", 
                                                 font=('Arial', 10, 'bold'))
        self.perf_current_level_label.pack(anchor='w', pady=(10, 2))
        
        # Performance controls
        control_frame = ttk.Frame(parent_frame)
        control_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Button(control_frame, text="📊 Full Report", 
                   command=self.show_performance_report).pack(side=tk.LEFT, padx=(0, 5))
        
        ttk.Button(control_frame, text="🔄 Reset Optimization", 
                   command=self.reset_performance).pack(side=tk.LEFT)

    def setup_configuration_controls(self, parent_frame):
        """Setup configuration control interface"""
        # Threshold controls
        ttk.Label(parent_frame, text="Quick Adjustments:", font=('Arial', 10, 'bold')).pack(anchor='w')
        
        # Head tilt threshold
        ttk.Label(parent_frame, text="Head Tilt Tolerance:").pack(anchor='w', pady=(10, 0))
        self.head_tilt_var = tk.IntVar(value=self.config_manager.get('attention_thresholds', 'head_tilt_normal', 35))
        head_tilt_scale = ttk.Scale(parent_frame, from_=20, to=50, 
                                   variable=self.head_tilt_var, orient='horizontal',
                                   command=self.update_head_tilt)
        head_tilt_scale.pack(fill=tk.X, padx=(0, 20))
        self.head_tilt_value_label = ttk.Label(parent_frame, text=f"{self.head_tilt_var.get()}°")
        self.head_tilt_value_label.pack(anchor='w')
        
        # Movement tolerance
        ttk.Label(parent_frame, text="Movement Tolerance:").pack(anchor='w', pady=(10, 0))
        self.movement_var = tk.DoubleVar(value=self.config_manager.get('movement_analysis', 'typing_tolerance', 0.15))
        movement_scale = ttk.Scale(parent_frame, from_=0.05, to=0.25, 
                                  variable=self.movement_var, orient='horizontal',
                                  command=self.update_movement)
        movement_scale.pack(fill=tk.X, padx=(0, 20))
        self.movement_value_label = ttk.Label(parent_frame, text=f"{self.movement_var.get():.2f}")
        self.movement_value_label.pack(anchor='w')
        
        # Action buttons
        button_frame = ttk.Frame(parent_frame)
        button_frame.pack(fill=tk.X, pady=(15, 0))
        
        ttk.Button(button_frame, text="💾 Save Config", 
                   command=self.save_config).pack(side=tk.LEFT, padx=(0, 5))
        
        ttk.Button(button_frame, text="🔄 Reset Defaults", 
                   command=self.reset_config).pack(side=tk.LEFT)

    def change_scenario(self, event=None):
        """Handle scenario change"""
        scenario = self.scenario_var.get()
        if scenario != "default":
            self.config_manager.update_for_work_scenario(scenario)
            self.attention_analyzer.update_config(self.config_manager)
            if self.performance_optimizer:
                self.performance_optimizer.optimize_for_scenario(scenario)
            self.status_label.config(text=f"Scenario: {scenario.title()}", foreground='blue')
            self.update_ui_from_config()

    def update_head_tilt(self, value):
        """Update head tilt threshold"""
        val = int(float(value))
        self.head_tilt_value_label.config(text=f"{val}°")
        self.config_manager.set('attention_thresholds', 'head_tilt_normal', val)
        self.attention_analyzer.update_config(self.config_manager)

    def update_movement(self, value):
        """Update movement tolerance"""
        val = round(float(value), 2)
        self.movement_value_label.config(text=f"{val}")
        self.config_manager.set('movement_analysis', 'typing_tolerance', val)
        self.attention_analyzer.update_config(self.config_manager)

    def update_ui_from_config(self):
        """Update UI controls from current config"""
        head_tilt = self.config_manager.get('attention_thresholds', 'head_tilt_normal', 35)
        movement = self.config_manager.get('movement_analysis', 'typing_tolerance', 0.15)
        
        self.head_tilt_var.set(head_tilt)
        self.movement_var.set(movement)
        self.head_tilt_value_label.config(text=f"{head_tilt}°")
        self.movement_value_label.config(text=f"{movement:.2f}")

    def save_config(self):
        """Save current configuration"""
        self.config_manager.save_config()
        messagebox.showinfo("Configuration", "Settings saved successfully!")

    def reset_config(self):
        """Reset configuration to defaults"""
        self.config_manager.reset_to_defaults()
        self.attention_analyzer.update_config(self.config_manager)
        self.update_ui_from_config()
        self.scenario_var.set("default")
        messagebox.showinfo("Configuration", "Settings reset to defaults!")

    def show_performance_report(self):
        """Show detailed performance report"""
        report = self.performance_optimizer.get_performance_report()
        
        # Create report window
        report_window = tk.Toplevel(self.root)
        report_window.title("Performance Report")
        report_window.geometry("700x600")
        
        text_widget = tk.Text(report_window, wrap=tk.WORD, font=('Consolas', 10))
        scrollbar = ttk.Scrollbar(report_window, orient=tk.VERTICAL, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        
        text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=10)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 10), pady=10)
        
        text_widget.insert(tk.END, report)
        text_widget.config(state=tk.DISABLED)

    def reset_performance(self):
        """Reset performance optimization"""
        self.performance_optimizer.detect_optimal_settings()
        self.pose_detector.update_performance_settings(self.performance_optimizer)
        messagebox.showinfo("Performance", "Performance optimization reset!")

    def start_tracking(self):
        """Start the enhanced attention tracking"""
        try:
            # Get optimized camera settings
            optimized_settings = self.performance_optimizer.get_optimized_settings()
            
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Cannot open camera. Please check your webcam connection.")
                return
            
            # Set optimized camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, optimized_settings.get('camera_width', 640))
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, optimized_settings.get('camera_height', 480))
            self.cap.set(cv2.CAP_PROP_FPS, optimized_settings.get('camera_fps', 30))
            
            self.is_running = True
            self.current_session = self.data_logger.start_session()
            self.session_start_time = datetime.now()
            
            # Reset analyzer with current config
            self.attention_analyzer = AttentionAnalyzer(self.config_manager)
            
            # Start performance monitoring
            self.performance_optimizer.start_monitoring()
            
            # Update GUI state
            self.start_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            self.save_button.config(state=tk.NORMAL)
            self.export_button.config(state=tk.NORMAL)
            self.session_label.config(text=f"Active Session: {self.current_session}")
            self.status_label.config(text="Enhanced Tracking...", foreground='green')
            self.calibration_label.config(text="Auto-calibrating...", foreground='orange')
            
            # Get optimized GUI update interval
            self.update_gui_interval = optimized_settings.get('gui_update_ms', 500)
            
            # Clear previous data
            self.stats_text.delete(1.0, tk.END)
            
            # Start video processing thread
            self.video_thread = threading.Thread(target=self.process_video, daemon=True)
            self.video_thread.start()
            
            # Start GUI update timer
            if not self.gui_update_running:
                self.gui_update_running = True
                self.update_gui()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start enhanced tracking: {str(e)}")
            self.status_label.config(text="Error", foreground='red')

    def stop_tracking(self):
        """Stop the enhanced attention tracking"""
        self.is_running = False
        self.gui_update_running = False
        
        if self.cap:
            self.cap.release()
        
        # Stop performance monitoring
        self.performance_optimizer.stop_monitoring()
        
        # Update GUI state
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.status_label.config(text="Stopped", foreground='orange')
        self.calibration_label.config(text="")
        
        # Show final session summary
        self.show_enhanced_session_summary()

    def process_video(self):
        """Process video frames with enhanced performance monitoring"""
        try:
            while self.is_running and self.cap and self.cap.isOpened():
                frame_start_time = time.time()
                
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to read frame from camera")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Detect pose with performance optimization
                results = self.pose_detector.detect_pose(frame)
                
                # Draw landmarks
                frame = self.pose_detector.draw_landmarks(frame, results)
                
                # Analyze attention with enhanced analyzer
                head_analysis = self.attention_analyzer.analyze_head_pose(results)
                posture_analysis = self.attention_analyzer.analyze_posture(results, self.pose_detector)
                movement_analysis = self.attention_analyzer.analyze_movement(results)
                
                # Calculate overall attention score
                overall_score = self.attention_analyzer.calculate_overall_attention(
                    head_analysis, posture_analysis, movement_analysis
                )
                
                # Update current analysis data
                self.current_head_analysis = head_analysis
                self.current_posture_analysis = posture_analysis
                self.current_movement_analysis = movement_analysis
                
                # Update history
                attention_score = head_analysis['attention_score'] if head_analysis else 75
                posture_score = posture_analysis['posture_score'] if posture_analysis else 75
                movement_score = movement_analysis['stability_score'] if movement_analysis else 75
                
                self.attention_analyzer.update_history(attention_score, posture_score, movement_score)
                
                # Log data
                self.data_logger.log_data_point(
                    attention_score, head_analysis, posture_analysis, movement_analysis, overall_score
                )
                
                # Store current scores for GUI update
                self.current_attention_score = overall_score
                self.current_posture_score = posture_score
                self.current_movement_score = movement_score
                
                # Store current frame for display
                self.current_frame = frame.copy()
                
                # Update performance timing
                frame_time = time.time() - frame_start_time
                self.performance_optimizer.update_frame_timing(frame_time)
                
        except Exception as e:
            print(f"Error in enhanced video processing: {e}")
            self.is_running = False

    def update_gui(self):
        """Update GUI elements with enhanced data and performance metrics"""
        if not self.gui_update_running:
            return
        
        gui_start_time = time.time()
        
        try:
            # Update calibration status
            calibration_status = self.attention_analyzer.get_calibration_status()
            if calibration_status['is_calibrated']:
                self.calibration_label.config(text="✓ Smart Calibrated", foreground='green')
            else:
                progress = calibration_status['calibration_progress']
                self.calibration_label.config(text=f"Learning... {progress}/30", foreground='orange')
            
            # Update performance level display
            if hasattr(self.performance_optimizer, 'performance_level'):
                level = self.performance_optimizer.performance_level.upper()
                color = {'HIGH': 'green', 'BALANCED': 'orange', 'POWER_SAVER': 'red'}.get(level, 'blue')
                self.perf_level_label.config(text=f"Performance: {level}", foreground=color)
            
            # Update video display
            if self.current_frame is not None:
                frame_rgb = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                frame_pil = frame_pil.resize((640, 480), Image.Resampling.LANCZOS)
                frame_tk = ImageTk.PhotoImage(frame_pil)
                
                self.video_label.config(image=frame_tk)
                self.video_label.image = frame_tk
            
            # Update attention score with trend
            self.attention_score_label.config(text=f"{self.current_attention_score:.0f}%")
            
            # Update status with enhanced ranges
            if self.current_attention_score >= 70:
                self.attention_score_label.config(foreground='green')
                self.attention_status_label.config(text="🌟 Excellent Focus", foreground='green')
            elif self.current_attention_score >= 50:
                self.attention_score_label.config(foreground='#ff8c00')
                self.attention_status_label.config(text="✅ Good Focus", foreground='#ff8c00')
            else:
                self.attention_score_label.config(foreground='red')
                self.attention_status_label.config(text="⚠️ Needs Attention", foreground='red')
            
            # Update trend indicator
            stats = self.attention_analyzer.get_statistics()
            if stats and stats['last_15min']['data_points'] > 10:
                trend = stats['last_15min']['focus_trend']
                trend_text = {'improving': '📈 Improving', 'declining': '📉 Declining', 'stable': '➡️ Stable'}
                self.trend_label.config(text=trend_text.get(trend, ''))
            
            # Update individual metrics
            self.update_enhanced_individual_metrics()
            
            # Update progress bars
            self.head_progress['value'] = self.current_attention_score
            self.posture_progress['value'] = self.current_posture_score
            self.movement_progress['value'] = self.current_movement_score
            
            # Update session statistics
            self.update_enhanced_session_stats()
            
            # Update detailed statistics
            self.update_enhanced_detailed_stats()
            
            # Update performance display
            self.update_performance_display()
            
            # Update graph
            self.update_enhanced_graph()
            
        except Exception as e:
            print(f"Error updating enhanced GUI: {e}")
        
        # Update performance timing
        gui_update_time = time.time() - gui_start_time
        self.performance_optimizer.update_gui_timing(gui_update_time)
        
        # Schedule next update with optimized interval
        if self.gui_update_running:
            self.root.after(self.update_gui_interval, self.update_gui)

    def update_enhanced_individual_metrics(self):
        """Update individual metric displays with enhanced context"""
        # Head position with enhanced context
        if self.current_head_analysis:
            movement_type = self.current_head_analysis.get('movement_type', 'unknown')
            if movement_type == 'reading':
                self.head_status_label.config(text="📖 Reading Position", foreground='green')
            elif self.current_head_analysis['is_looking_away']:
                self.head_status_label.config(text="👀 Looking Away", foreground='red')
            else:
                self.head_status_label.config(text="👁️ Focused Forward", foreground='green')
        else:
            self.head_status_label.config(text="🔍 Analyzing...", foreground='gray')
        
        # Posture with baseline awareness
        if self.current_posture_analysis:
            baseline_dev = self.current_posture_analysis.get('baseline_deviation', 0)
            if self.current_posture_analysis['is_slouching']:
                self.posture_status_label.config(text="📉 Slouching Detected", foreground='red')
            elif baseline_dev < 10:
                self.posture_status_label.config(text="🎯 Optimal Posture", foreground='green')
            else:
                self.posture_status_label.config(text="📏 Good Posture", foreground='green')
        else:
            self.posture_status_label.config(text="📐 Calibrating...", foreground='gray')
        
        # Movement with work context
        if self.current_movement_analysis:
            movement_type = self.current_movement_analysis.get('movement_type', 'unknown')
            if movement_type == 'typing':
                self.movement_status_label.config(text="⌨️ Active Typing", foreground='blue')
            elif movement_type == 'excessive':
                self.movement_status_label.config(text="🔄 High Movement", foreground='red')
            elif movement_type == 'moderate':
                self.movement_status_label.config(text="🤏 Moderate Activity", foreground='orange')
            else:
                self.movement_status_label.config(text="🧘 Stable Position", foreground='green')
        else:
            self.movement_status_label.config(text="⚡ Analyzing...", foreground='gray')

    def update_enhanced_session_stats(self):
        """Update session statistics with enhanced metrics"""
        if self.session_start_time:
            duration = datetime.now() - self.session_start_time
            duration_str = str(duration).split('.')[0]
            self.session_time_label.config(text=f"Duration: {duration_str}")
        
        # Get enhanced statistics
        stats = self.attention_analyzer.get_statistics()
        if stats and stats['last_5min']['data_points'] > 0:
            recent_stats = stats['last_5min']
            self.avg_attention_label.config(text=f"Avg Attention: {recent_stats['avg_attention']:.1f}%")
            self.excellent_focus_label.config(text=f"Excellent: {recent_stats['excellent_focus_percentage']:.0f}%")
            self.moderate_focus_label.config(text=f"Good: {recent_stats['moderate_focus_percentage']:.0f}%")
            self.poor_focus_label.config(text=f"Needs Attention: {recent_stats['poor_focus_percentage']:.0f}%")
            self.data_points_label.config(text=f"Data Points: {recent_stats['data_points']}")

    def update_enhanced_detailed_stats(self):
        """Update detailed statistics with enhanced insights"""
        stats = self.attention_analyzer.get_statistics()
        if not stats:
            return
        
        stats_text = "FOCUSSENSE ENHANCED - INTELLIGENT ANALYTICS\n"
        stats_text += "=" * 70 + "\n\n"
        
        # Current configuration info
        current_scenario = self.config_manager.get('metadata', 'current_scenario', 'default')
        stats_text += f"ACTIVE CONFIGURATION\n"
        stats_text += f"Scenario: {current_scenario.title()}\n"
        stats_text += f"Head Tilt Tolerance: {self.config_manager.get('attention_thresholds', 'head_tilt_normal')}°\n"
        stats_text += f"Movement Tolerance: {self.config_manager.get('movement_analysis', 'typing_tolerance'):.2f}\n\n"
        
        # Performance information
        if hasattr(self.performance_optimizer, 'performance_level'):
            stats_text += f"PERFORMANCE STATUS\n"
            stats_text += f"Level: {self.performance_optimizer.performance_level.upper()}\n"
            if hasattr(self.performance_optimizer, 'current_metrics'):
                metrics = self.performance_optimizer.current_metrics
                stats_text += f"CPU Usage: {metrics.cpu_usage:.1f}%\n"
                stats_text += f"Detection FPS: {metrics.detection_fps:.1f}\n\n"
        
        # Time window analysis
        time_windows = [('Last 5 minutes', 'last_5min'), ('Last 15 minutes', 'last_15min'), 
                       ('Last 30 minutes', 'last_30min'), ('Last hour', 'last_hour')]
        
        for window_name, key in time_windows:
            if key in stats and stats[key]['data_points'] > 0:
                data = stats[key]
                stats_text += f"{window_name.upper()}:\n"
                stats_text += f"  📊 Average Attention: {data['avg_attention']:.1f}%\n"
                stats_text += f"  🌟 Excellent Focus: {data['excellent_focus_percentage']:.1f}%\n"
                stats_text += f"  ✅ Good Focus: {data['moderate_focus_percentage']:.1f}%\n"
                stats_text += f"  ⚠️ Needs Attention: {data['poor_focus_percentage']:.1f}%\n"
                stats_text += f"  📈 Trend: {data['focus_trend'].title()}\n"
                stats_text += f"  🔢 Data Points: {data['data_points']}\n\n"
        
        # Current frame analysis
        if self.current_head_analysis or self.current_posture_analysis or self.current_movement_analysis:
            stats_text += "CURRENT FRAME INTELLIGENCE\n"
            stats_text += "-" * 45 + "\n"
            
            if self.current_head_analysis:
                movement_type = self.current_head_analysis.get('movement_type', 'unknown')
                stats_text += f"Head Tilt: {self.current_head_analysis['head_tilt']:.1f}°\n"
                stats_text += f"Head Activity: {movement_type.title()}\n"
                stats_text += f"Looking Away: {'Yes' if self.current_head_analysis['is_looking_away'] else 'No'}\n"
            
            if self.current_posture_analysis:
                baseline_dev = self.current_posture_analysis.get('baseline_deviation', 0)
                stats_text += f"Spine Angle: {self.current_posture_analysis['spine_angle']:.1f}°\n"
                stats_text += f"Baseline Deviation: {baseline_dev:.1f}°\n"
                stats_text += f"Slouching: {'Yes' if self.current_posture_analysis['is_slouching'] else 'No'}\n"
            
            if self.current_movement_analysis:
                movement_type = self.current_movement_analysis.get('movement_type', 'unknown')
                stats_text += f"Movement Type: {movement_type.title()}\n"
                stats_text += f"Movement Score: {self.current_movement_analysis['movement_score']:.4f}\n"
                stats_text += f"Fidgeting: {'Yes' if self.current_movement_analysis['is_fidgeting'] else 'No'}\n"
        
        # Calibration status
        calibration_status = self.attention_analyzer.get_calibration_status()
        stats_text += f"\nCALIBRATION STATUS\n"
        stats_text += f"Calibrated: {'Yes' if calibration_status['is_calibrated'] else 'No'}\n"
        if calibration_status['baseline_posture']:
            stats_text += f"Personal Baseline: {calibration_status['baseline_posture']:.1f}°\n"
        
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(tk.END, stats_text)

    def update_performance_display(self):
        """Update performance metrics in GUI"""
        try:
            if hasattr(self.performance_optimizer, 'current_metrics'):
                metrics = self.performance_optimizer.current_metrics
                
                # Update performance labels if they exist
                if hasattr(self, 'perf_cpu_label'):
                    self.perf_cpu_label.config(text=f"CPU: {metrics.cpu_usage:.1f}%")
                if hasattr(self, 'perf_memory_label'):
                    self.perf_memory_label.config(text=f"Memory: {metrics.memory_usage:.1f}%")
                if hasattr(self, 'perf_fps_label'):
                    self.perf_fps_label.config(text=f"Detection FPS: {metrics.detection_fps:.1f}")
                
                # Update current level display
                if hasattr(self, 'perf_current_level_label') and hasattr(self.performance_optimizer, 'performance_level'):
                    level = self.performance_optimizer.performance_level.upper()
                    color = {'HIGH': 'green', 'BALANCED': 'orange', 'POWER_SAVER': 'red'}.get(level, 'blue')
                    self.perf_current_level_label.config(text=f"Current: {level}", foreground=color)
                    
        except Exception as e:
            print(f"Error updating performance display: {e}")

    def update_enhanced_graph(self):
        """Update the enhanced real-time attention graph"""
        try:
            if len(self.attention_analyzer.timestamps) < 2:
                return
            
            # Get recent data (last 10 minutes for enhanced view)
            current_time = datetime.now()
            cutoff_time = current_time - timedelta(minutes=10)
            
            times = []
            attention_scores = []
            posture_scores = []
            movement_scores = []
            
            for i, timestamp in enumerate(self.attention_analyzer.timestamps):
                if timestamp >= cutoff_time:
                    times.append(timestamp)
                    attention_scores.append(self.attention_analyzer.attention_history[i])
                    posture_scores.append(self.attention_analyzer.posture_history[i])
                    movement_scores.append(self.attention_analyzer.movement_history[i])
            
            if times and len(times) > 1:
                # Convert timestamps to matplotlib format
                import matplotlib.dates as mdates
                times_mpl = mdates.date2num(times)
                
                # Update line data
                self.attention_line.set_data(times_mpl, attention_scores)
                self.posture_line.set_data(times_mpl, posture_scores)
                self.movement_line.set_data(times_mpl, movement_scores)
                
                # Update axis limits
                self.ax.set_xlim(mdates.date2num(cutoff_time), mdates.date2num(current_time))
                
                # Format x-axis to show time
                self.ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
                self.ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=2))
                
                # Rotate x-axis labels
                plt.setp(self.ax.xaxis.get_majorticklabels(), rotation=45)
                
                # Redraw canvas
                self.canvas.draw()
                
        except Exception as e:
            print(f"Error updating enhanced graph: {e}")

    def show_enhanced_session_summary(self):
        """Show enhanced session summary"""
        if not self.session_start_time:
            return
            
        try:
            stats = self.attention_analyzer.get_statistics()
            if stats and stats['last_hour']['data_points'] > 0:
                session_stats = stats['last_hour']
                duration = datetime.now() - self.session_start_time
                
                summary_text = f"""FOCUSSENSE ENHANCED SESSION SUMMARY
{'=' * 60}

Duration: {str(duration).split('.')[0]}
Data Points Collected: {session_stats['data_points']}
Active Scenario: {self.config_manager.get('metadata', 'current_scenario', 'default').title()}

INTELLIGENT ATTENTION METRICS
Average Attention: {session_stats['avg_attention']:.1f}%
Average Posture: {session_stats['avg_posture']:.1f}%
Average Movement: {session_stats['avg_movement']:.1f}%

FOCUS QUALITY ANALYSIS
Excellent Focus (≥70%): {session_stats['excellent_focus_percentage']:.1f}%
Good Focus (50-69%): {session_stats['moderate_focus_percentage']:.1f}%
Needs Attention (<50%): {session_stats['poor_focus_percentage']:.1f}%

TREND ANALYSIS
Focus Trend: {session_stats['focus_trend'].title()}

ENHANCED FEATURES ACTIVE
✓ Smart work scenario detection
✓ Personalized posture baseline
✓ Context-aware movement analysis
✓ Performance auto-optimization
✓ Intelligent distraction forgiveness

Performance Level: {getattr(self.performance_optimizer, 'performance_level', 'Unknown').upper()}

Session ended at: {datetime.now().strftime('%H:%M:%S')}
"""
                
                self.stats_text.delete(1.0, tk.END)
                self.stats_text.insert(tk.END, summary_text)
                
        except Exception as e:
            print(f"Error showing enhanced session summary: {e}")

    def save_session(self):
        """Save the current session with enhanced metadata"""
        if self.current_session:
            try:
                saved_file = self.data_logger.save_session()
                if saved_file:
                    messagebox.showinfo("Success", f"Enhanced session saved!\n\nFile: {os.path.basename(saved_file)}")
                    self.status_label.config(text="Session saved", foreground='blue')
                else:
                    messagebox.showerror("Error", "Failed to save session")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save session: {str(e)}")

    def export_session(self):
        """Export current session to CSV with enhanced data"""
        if self.current_session:
            try:
                saved_file = self.data_logger.save_session()
                if saved_file:
                    csv_file = self.data_logger.export_to_csv(saved_file)
                    if csv_file:
                        messagebox.showinfo("Success", f"Enhanced data exported to CSV!\n\nFile: {os.path.basename(csv_file)}")
                    else:
                        messagebox.showerror("Error", "Failed to export to CSV")
                else:
                    messagebox.showerror("Error", "Failed to save session before export")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export session: {str(e)}")

    def load_session(self):
        """Load and display a previous session with enhanced analysis"""
        try:
            file_path = filedialog.askopenfilename(
                title="Select session file",
                initialdir=self.data_logger.log_directory,
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
            )
            
            if file_path:
                session_data = self.data_logger.load_session(file_path)
                if session_data:
                    self.display_enhanced_session_analysis(session_data, file_path)
                    messagebox.showinfo("Success", f"Enhanced session loaded: {os.path.basename(file_path)}")
                else:
                    messagebox.showerror("Error", "Failed to load session file")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load session: {str(e)}")

    def display_enhanced_session_analysis(self, session_data, file_path):
        """Display enhanced analysis of a loaded session"""
        try:
            summary = self.data_logger.get_session_summary(file_path)
            
            if summary:
                analysis_text = f"""FOCUSSENSE ENHANCED SESSION ANALYSIS
{'=' * 70}

Session: {summary['session_name']}
Duration: {summary['duration_minutes']:.1f} minutes
Total Data Points: {summary['total_data_points']}

INTELLIGENT ATTENTION SCORES
Average: {summary['average_attention_score']:.1f}%
Minimum: {summary['min_attention_score']:.1f}%
Maximum: {summary['max_attention_score']:.1f}%

ENHANCED FOCUS ANALYSIS
This analysis uses FocusSense Enhanced algorithms that:
• Recognize work activities (typing, reading)
• Adapt to personal posture baselines
• Forgive brief distractions (<3 seconds)
• Apply context-aware scoring bonuses

SESSION TIMELINE
Start: {summary['start_time']}
End: {summary['end_time']}

INTELLIGENT RECOMMENDATIONS
"""
                
                # Enhanced recommendations
                avg_score = summary['average_attention_score']
                if avg_score >= 75:
                    analysis_text += "🌟 Outstanding performance! Excellent focus and work habits.\n"
                elif avg_score >= 60:
                    analysis_text += "✅ Good performance with solid concentration patterns.\n"
                elif avg_score >= 45:
                    analysis_text += "⚠️ Moderate performance - consider optimizing work environment.\n"
                else:
                    analysis_text += "💡 Room for improvement - review posture, breaks, and distractions.\n"
                
                self.stats_text.delete(1.0, tk.END)
                self.stats_text.insert(tk.END, analysis_text)
                
        except Exception as e:
            print(f"Error displaying enhanced session analysis: {e}")

    def configure_styles(self):
        """Configure enhanced custom styles"""
        style = ttk.Style()
        
        # Enhanced success button style
        style.configure('Success.TButton',
                       foreground='white',
                       background='#28a745',
                       focuscolor='none')
        style.map('Success.TButton',
                 background=[('active', '#218838')])
        
        # Enhanced danger button style
        style.configure('Danger.TButton',
                       foreground='white',
                       background='#dc3545',
                       focuscolor='none')
        style.map('Danger.TButton',
                 background=[('active', '#c82333')])

    def on_closing(self):
        """Handle enhanced application closing"""
        if self.is_running:
            if messagebox.askyesno("Save Session", "Save current enhanced session before closing?"):
                self.save_session()
            self.stop_tracking()
        
        # Cleanup enhanced resources
        if self.cap:
            self.cap.release()
        
        # Clean up pose detector resources
        if hasattr(self.pose_detector, 'cleanup'):
            self.pose_detector.cleanup()
        
        cv2.destroyAllWindows()
        
        self.root.quit()
        self.root.destroy()

    def run(self):
        """Start the enhanced GUI application"""
        try:
            self.configure_styles()
            
            # Handle window closing
            self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
            
            # Center window
            self.center_window()
            
            print("🚀 FocusSense Enhanced GUI ready!")
            
            # Start the main loop
            self.root.mainloop()
            
        except Exception as e:
            print(f"Error running enhanced application: {e}")
            messagebox.showerror("Application Error", f"Failed to start FocusSense Enhanced: {str(e)}")
        
        finally:
            # Enhanced cleanup
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()

    def center_window(self):
        """Center the enhanced application window"""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')


def check_enhanced_dependencies():
    """Check enhanced dependencies including psutil"""
    required_packages = [
        'cv2', 'mediapipe', 'numpy', 'pandas', 
        'matplotlib', 'PIL', 'tkinter', 'psutil'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'PIL':
                from PIL import Image
            elif package == 'tkinter':
                import tkinter
            else:
                __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("Missing required packages for FocusSense Enhanced:")
        for package in missing_packages:
            print(f"  - {package}")
        print("\nPlease install missing packages using:")
        print("pip install opencv-python mediapipe numpy pandas matplotlib Pillow psutil")
        return False
    
    return True

def test_enhanced_camera():
    """Test camera with enhanced settings"""
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Warning: Camera not accessible for enhanced tracking.")
            return False
        
        # Test enhanced resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        ret, frame = cap.read()
        cap.release()
        
        return ret and frame is not None
    except Exception as e:
        print(f"Enhanced camera test failed: {e}")
        return False

def main():
    """Enhanced main application entry point"""
    print("Starting FocusSense Enhanced - Intelligent Attention Tracker")
    print("=" * 70)
    print("🚀 ENHANCED FEATURES:")
    print("   • Smart configuration management")
    print("   • Automatic performance optimization")
    print("   • Work scenario detection")
    print("   • Real-time hardware adaptation")
    print("   • Personalized baselines")
    print("=" * 70)
    
    # Check enhanced dependencies
    print("Checking enhanced dependencies...")
    if not check_enhanced_dependencies():
        print("Please install missing dependencies and try again.")
        sys.exit(1)
    
    # Test enhanced camera
    print("Testing camera for enhanced tracking...")
    if not test_enhanced_camera():
        print("Enhanced camera test failed. Please check your webcam.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            sys.exit(1)
    
    try:
        # Initialize enhanced components
        print("Initializing configuration manager...")
        config_manager = ConfigManager()
        
        print("Initializing performance optimizer...")
        performance_optimizer = PerformanceOptimizer()
        performance_optimizer.detect_optimal_settings()
        
        print("Initializing enhanced pose detector...")
        pose_detector = PoseDetector(config_manager, performance_optimizer)
        
        print("Initializing enhanced attention analyzer...")
        attention_analyzer = AttentionAnalyzer(config_manager)
        
        print("Initializing data logger...")
        data_logger = DataLogger()
        
        print("Creating FocusSense Enhanced GUI...")
        app = EnhancedFocusSenseGUI(pose_detector, attention_analyzer, data_logger, 
                                   config_manager, performance_optimizer)
        
        print("\n🎉 FocusSense Enhanced ready!")
        print("\nENHANCED CAPABILITIES:")
        print("✓ Intelligent work scenario detection")
        print("✓ Automatic performance optimization")
        print("✓ Personalized posture calibration")
        print("✓ Context-aware movement analysis")
        print("✓ Real-time system adaptation")
        print("✓ Smart distraction forgiveness")
        print("\nStarting enhanced application...")
        
        # Run the enhanced application
        app.run()
        
    except Exception as e:
        print(f"Enhanced application error: {e}")
        print("Full traceback:")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    # Enhanced command line handling
    if len(sys.argv) > 1:
        if sys.argv[1] == "--help":
            print("FocusSense Enhanced - Intelligent Attention Tracker")
            print("Usage:")
            print("  python main_enhanced.py          - Run FocusSense Enhanced")
            print("  python main_enhanced.py --help   - Show this help message")
            print("\nENHANCED FEATURES:")
            print("  • Smart configuration management with work scenarios")
            print("  • Automatic performance optimization")
            print("  • Personalized posture calibration")
            print("  • Context-aware movement analysis")
            print("  • Real-time hardware adaptation")
            print("  • Intelligent distraction forgiveness")
            sys.exit(0)
    
    # Run enhanced main application
    main()