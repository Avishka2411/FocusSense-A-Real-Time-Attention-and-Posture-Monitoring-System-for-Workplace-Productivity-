import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
from PIL import Image, ImageTk
import threading
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
from datetime import datetime, timedelta
import os

class AttentionTrackerGUI:
    def __init__(self, pose_detector, attention_analyzer, data_logger):
        self.pose_detector = pose_detector
        self.attention_analyzer = attention_analyzer
        self.data_logger = data_logger
        
        self.root = tk.Tk()
        self.root.title("Lazy Hours Calculator - Attention Tracker")
        self.root.geometry("1400x900")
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
        
        self.setup_gui()
        
    def setup_gui(self):
        """Setup the GUI components"""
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
        """Setup the control panel with buttons and session info"""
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
        
        # Session info frame
        info_frame = ttk.Frame(self.control_frame)
        info_frame.pack(side=tk.RIGHT)
        
        self.session_label = ttk.Label(info_frame, text="No active session", 
                                      font=('Arial', 10, 'bold'))
        self.session_label.pack(side=tk.RIGHT, padx=5)
        
        self.status_label = ttk.Label(info_frame, text="Ready", foreground='green')
        self.status_label.pack(side=tk.RIGHT, padx=5)
        
    def setup_main_content(self):
        """Setup the main content area with video and stats"""
        # Left side - Video display
        video_container = ttk.LabelFrame(self.main_content_frame, text="Live Camera Feed", padding=10)
        video_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        self.video_label = ttk.Label(video_container, text="Camera feed will appear here\n\nClick 'Start Tracking' to begin", 
                                    justify=tk.CENTER, font=('Arial', 12))
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        # Right side - Real-time statistics
        stats_container = ttk.LabelFrame(self.main_content_frame, text="Real-time Statistics", padding=10)
        stats_container.pack(side=tk.RIGHT, fill=tk.Y, padx=(5, 0))
        
        # Overall attention score
        ttk.Label(stats_container, text="Overall Attention Score", 
                 font=('Arial', 12, 'bold')).pack(pady=(0, 5))
        
        self.attention_score_frame = ttk.Frame(stats_container)
        self.attention_score_frame.pack(pady=(0, 20))
        
        self.attention_score_label = ttk.Label(self.attention_score_frame, text="0%", 
                                              font=('Arial', 24, 'bold'), foreground='blue')
        self.attention_score_label.pack()
        
        self.attention_status_label = ttk.Label(self.attention_score_frame, text="Not tracking")
        self.attention_status_label.pack()
        
        # Individual metrics
        metrics_frame = ttk.LabelFrame(stats_container, text="Individual Metrics", padding=10)
        metrics_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Head Position
        ttk.Label(metrics_frame, text="Head Position:", font=('Arial', 10, 'bold')).pack(anchor='w')
        self.head_status_label = ttk.Label(metrics_frame, text="Unknown")
        self.head_status_label.pack(anchor='w', pady=(0, 5))
        
        self.head_progress = ttk.Progressbar(metrics_frame, length=200, mode='determinate')
        self.head_progress.pack(anchor='w', pady=(0, 10))
        
        # Posture
        ttk.Label(metrics_frame, text="Posture Quality:", font=('Arial', 10, 'bold')).pack(anchor='w')
        self.posture_status_label = ttk.Label(metrics_frame, text="Unknown")
        self.posture_status_label.pack(anchor='w', pady=(0, 5))
        
        self.posture_progress = ttk.Progressbar(metrics_frame, length=200, mode='determinate')
        self.posture_progress.pack(anchor='w', pady=(0, 10))
        
        # Movement
        ttk.Label(metrics_frame, text="Movement Stability:", font=('Arial', 10, 'bold')).pack(anchor='w')
        self.movement_status_label = ttk.Label(metrics_frame, text="Unknown")
        self.movement_status_label.pack(anchor='w', pady=(0, 5))
        
        self.movement_progress = ttk.Progressbar(metrics_frame, length=200, mode='determinate')
        self.movement_progress.pack(anchor='w', pady=(0, 20))
        
        # Session statistics
        session_frame = ttk.LabelFrame(stats_container, text="Session Statistics", padding=10)
        session_frame.pack(fill=tk.X)
        
        self.session_time_label = ttk.Label(session_frame, text="Duration: 00:00:00")
        self.session_time_label.pack(anchor='w', pady=2)
        
        self.avg_attention_label = ttk.Label(session_frame, text="Avg Attention: 0%")
        self.avg_attention_label.pack(anchor='w', pady=2)
        
        self.distracted_time_label = ttk.Label(session_frame, text="Distracted Time: 0%")
        self.distracted_time_label.pack(anchor='w', pady=2)
        
        self.focused_time_label = ttk.Label(session_frame, text="Focused Time: 0%")
        self.focused_time_label.pack(anchor='w', pady=2)
        
        self.data_points_label = ttk.Label(session_frame, text="Data Points: 0")
        self.data_points_label.pack(anchor='w', pady=2)
        
    def setup_stats_panel(self):
        """Setup the bottom statistics and graph panel"""
        notebook = ttk.Notebook(self.stats_frame)
        notebook.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Detailed Statistics tab
        stats_tab = ttk.Frame(notebook)
        notebook.add(stats_tab, text="📈 Detailed Statistics")
        
        # Create scrollable text area
        stats_scroll_frame = ttk.Frame(stats_tab)
        stats_scroll_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.stats_text = tk.Text(stats_scroll_frame, height=8, wrap=tk.WORD, font=('Consolas', 10))
        stats_scrollbar = ttk.Scrollbar(stats_scroll_frame, orient=tk.VERTICAL, command=self.stats_text.yview)
        self.stats_text.configure(yscrollcommand=stats_scrollbar.set)
        
        self.stats_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        stats_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Real-time Graph tab
        graph_tab = ttk.Frame(notebook)
        notebook.add(graph_tab, text="📊 Attention Graph")
        
        # Create matplotlib figure for real-time graph
        plt.style.use('default')  # Use default style
        self.fig, self.ax = plt.subplots(figsize=(12, 5))
        self.fig.patch.set_facecolor('white')
        
        self.canvas = FigureCanvasTkAgg(self.fig, graph_tab)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Initialize empty graph
        self.attention_line, = self.ax.plot([], [], 'b-', linewidth=2, label='Attention Score', alpha=0.8)
        self.posture_line, = self.ax.plot([], [], 'g-', linewidth=2, label='Posture Score', alpha=0.8)
        self.movement_line, = self.ax.plot([], [], 'r-', linewidth=2, label='Movement Score', alpha=0.8)
        
        self.ax.set_ylim(0, 100)
        self.ax.set_ylabel('Score (%)', fontsize=12)
        self.ax.set_xlabel('Time', fontsize=12)
        self.ax.set_title('Real-time Attention Tracking', fontsize=14, fontweight='bold')
        self.ax.legend(loc='upper right')
        self.ax.grid(True, alpha=0.3)
        
        # Add horizontal lines for reference
        self.ax.axhline(y=70, color='green', linestyle='--', alpha=0.5, label='Good threshold')
        self.ax.axhline(y=40, color='orange', linestyle='--', alpha=0.5, label='Fair threshold')
        
        # Session Analysis tab
        analysis_tab = ttk.Frame(notebook)
        notebook.add(analysis_tab, text="📋 Session Analysis")
        
        analysis_scroll_frame = ttk.Frame(analysis_tab)
        analysis_scroll_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.analysis_text = tk.Text(analysis_scroll_frame, height=8, wrap=tk.WORD, font=('Arial', 10))
        analysis_scrollbar = ttk.Scrollbar(analysis_scroll_frame, orient=tk.VERTICAL, 
                                         command=self.analysis_text.yview)
        self.analysis_text.configure(yscrollcommand=analysis_scrollbar.set)
        
        self.analysis_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        analysis_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
    def start_tracking(self):
        """Start the attention tracking"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Cannot open camera. Please check your webcam connection.")
                return
            
            # Set camera properties for better performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            self.is_running = True
            self.current_session = self.data_logger.start_session()
            self.session_start_time = datetime.now()
            
            # Reset analyzers
            self.attention_analyzer = type(self.attention_analyzer)()  # Create new instance
            
            # Update GUI state
            self.start_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            self.save_button.config(state=tk.NORMAL)
            self.export_button.config(state=tk.NORMAL)
            self.session_label.config(text=f"Active Session: {self.current_session}")
            self.status_label.config(text="Tracking...", foreground='green')
            
            # Clear previous data
            self.stats_text.delete(1.0, tk.END)
            self.analysis_text.delete(1.0, tk.END)
            
            # Start video processing thread
            self.video_thread = threading.Thread(target=self.process_video, daemon=True)
            self.video_thread.start()
            
            # Start GUI update timer
            if not self.gui_update_running:
                self.gui_update_running = True
                self.update_gui()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start tracking: {str(e)}")
            self.status_label.config(text="Error", foreground='red')
    
    def stop_tracking(self):
        """Stop the attention tracking"""
        self.is_running = False
        self.gui_update_running = False
        
        if self.cap:
            self.cap.release()
        
        # Update GUI state
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.status_label.config(text="Stopped", foreground='orange')
        
        # Show final session summary
        self.show_session_summary()
        
    def save_session(self):
        """Save the current session"""
        if self.current_session:
            try:
                saved_file = self.data_logger.save_session()
                if saved_file:
                    messagebox.showinfo("Success", f"Session saved successfully!\n\nFile: {os.path.basename(saved_file)}")
                    self.status_label.config(text="Session saved", foreground='blue')
                else:
                    messagebox.showerror("Error", "Failed to save session")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save session: {str(e)}")
    
    def export_session(self):
        """Export current session to CSV"""
        if self.current_session:
            try:
                # First save the session
                saved_file = self.data_logger.save_session()
                if saved_file:
                    csv_file = self.data_logger.export_to_csv(saved_file)
                    if csv_file:
                        messagebox.showinfo("Success", f"Session exported to CSV!\n\nFile: {os.path.basename(csv_file)}")
                    else:
                        messagebox.showerror("Error", "Failed to export to CSV")
                else:
                    messagebox.showerror("Error", "Failed to save session before export")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export session: {str(e)}")
    
    def load_session(self):
        """Load and display a previous session"""
        try:
            file_path = filedialog.askopenfilename(
                title="Select session file",
                initialdir=self.data_logger.log_directory,
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
            )
            
            if file_path:
                session_data = self.data_logger.load_session(file_path)
                if session_data:
                    self.display_session_analysis(session_data, file_path)
                    messagebox.showinfo("Success", f"Session loaded: {os.path.basename(file_path)}")
                else:
                    messagebox.showerror("Error", "Failed to load session file")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load session: {str(e)}")
    
    def display_session_analysis(self, session_data, file_path):
        """Display analysis of a loaded session"""
        try:
            summary = self.data_logger.get_session_summary(file_path)
            
            if summary:
                analysis_text = f"""SESSION ANALYSIS REPORT
{'=' * 50}

Session: {summary['session_name']}
Duration: {summary['duration_minutes']:.1f} minutes
Total Data Points: {summary['total_data_points']}

ATTENTION SCORES
Average: {summary['average_attention_score']:.1f}%
Minimum: {summary['min_attention_score']:.1f}%
Maximum: {summary['max_attention_score']:.1f}%

TIME DISTRIBUTION
Distracted (< 50%): {summary['distracted_percentage']:.1f}%
Moderate (50-70%): {100 - summary['distracted_percentage'] - summary['focused_percentage']:.1f}%
Focused (> 70%): {summary['focused_percentage']:.1f}%

SESSION TIMELINE
Start: {summary['start_time']}
End: {summary['end_time']}

RECOMMENDATIONS
"""
                
                # Add recommendations based on scores
                avg_score = summary['average_attention_score']
                if avg_score >= 70:
                    analysis_text += "✅ Excellent attention levels maintained throughout session!\n"
                elif avg_score >= 50:
                    analysis_text += "⚠️  Moderate attention levels. Consider breaks and posture checks.\n"
                else:
                    analysis_text += "❌ Low attention detected. Review environment and posture setup.\n"
                
                distracted_pct = summary['distracted_percentage']
                if distracted_pct > 50:
                    analysis_text += "💡 High distraction rate - consider eliminating distractions.\n"
                elif distracted_pct > 25:
                    analysis_text += "💡 Moderate distraction rate - room for improvement.\n"
                else:
                    analysis_text += "✅ Low distraction rate - good focus maintenance!\n"
                
                self.analysis_text.delete(1.0, tk.END)
                self.analysis_text.insert(tk.END, analysis_text)
                
        except Exception as e:
            print(f"Error displaying session analysis: {e}")
    
    def show_session_summary(self):
        """Show summary of current session"""
        if not self.session_start_time:
            return
            
        try:
            stats = self.attention_analyzer.get_statistics()
            if stats and stats['last_hour']['data_points'] > 0:
                session_stats = stats['last_hour']
                duration = datetime.now() - self.session_start_time
                
                summary_text = f"""CURRENT SESSION SUMMARY
{'=' * 40}

Duration: {str(duration).split('.')[0]}
Data Points Collected: {session_stats['data_points']}

Average Attention: {session_stats['avg_attention']:.1f}%
Average Posture: {session_stats['avg_posture']:.1f}%
Average Movement: {session_stats['avg_movement']:.1f}%

Distracted Time: {session_stats['distracted_percentage']:.1f}%
Focused Time: {100 - session_stats['distracted_percentage']:.1f}%

Session ended at: {datetime.now().strftime('%H:%M:%S')}
"""
                
                self.analysis_text.delete(1.0, tk.END)
                self.analysis_text.insert(tk.END, summary_text)
                
        except Exception as e:
            print(f"Error showing session summary: {e}")
    
    def process_video(self):
        """Process video frames in separate thread"""
        try:
            while self.is_running and self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to read frame from camera")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Detect pose
                results = self.pose_detector.detect_pose(frame)
                
                # Draw landmarks
                frame = self.pose_detector.draw_landmarks(frame, results)
                
                # Analyze attention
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
                attention_score = head_analysis['attention_score'] if head_analysis else 50
                posture_score = posture_analysis['posture_score'] if posture_analysis else 50
                movement_score = movement_analysis['stability_score'] if movement_analysis else 50
                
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
                
        except Exception as e:
            print(f"Error in video processing: {e}")
            self.is_running = False
    
    def update_gui(self):
        """Update GUI elements with current data"""
        if not self.gui_update_running:
            return
        
        try:
            # Update video display
            if self.current_frame is not None:
                frame_rgb = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                frame_pil = frame_pil.resize((640, 480), Image.Resampling.LANCZOS)
                frame_tk = ImageTk.PhotoImage(frame_pil)
                
                self.video_label.config(image=frame_tk)
                self.video_label.image = frame_tk  # Keep a reference
            
            # Update attention score and status
            self.attention_score_label.config(text=f"{self.current_attention_score:.0f}%")
            
            # Update status color based on score
            if self.current_attention_score >= 70:
                self.attention_score_label.config(foreground='green')
                self.attention_status_label.config(text="🟢 Excellent Focus", foreground='green')
            elif self.current_attention_score >= 50:
                self.attention_score_label.config(foreground='orange')
                self.attention_status_label.config(text="🟡 Moderate Focus", foreground='orange')
            else:
                self.attention_score_label.config(foreground='red')
                self.attention_status_label.config(text="🔴 Low Focus", foreground='red')
            
            # Update individual metrics
            self.update_individual_metrics()
            
            # Update progress bars
            self.head_progress['value'] = self.current_attention_score
            self.posture_progress['value'] = self.current_posture_score
            self.movement_progress['value'] = self.current_movement_score
            
            # Update session statistics
            self.update_session_stats()
            
            # Update detailed statistics
            self.update_detailed_stats()
            
            # Update graph
            self.update_graph()
            
        except Exception as e:
            print(f"Error updating GUI: {e}")
        
        # Schedule next update
        if self.gui_update_running:
            self.root.after(500, self.update_gui)  # Update every 500ms
    
    def update_individual_metrics(self):
        """Update individual metric displays"""
        # Head position status
        if self.current_head_analysis:
            if self.current_head_analysis['is_looking_away']:
                self.head_status_label.config(text="👀 Looking Away", foreground='red')
            else:
                self.head_status_label.config(text="👁️ Looking Forward", foreground='green')
        else:
            self.head_status_label.config(text="❓ Unknown", foreground='gray')
        
        # Posture status
        if self.current_posture_analysis:
            if self.current_posture_analysis['is_slouching']:
                self.posture_status_label.config(text="📉 Slouching", foreground='red')
            else:
                self.posture_status_label.config(text="📏 Good Posture", foreground='green')
        else:
            self.posture_status_label.config(text="❓ Unknown", foreground='gray')
        
        # Movement status
        if self.current_movement_analysis:
            if self.current_movement_analysis['is_fidgeting']:
                self.movement_status_label.config(text="🔄 Fidgeting", foreground='red')
            else:
                self.movement_status_label.config(text="🧘 Stable", foreground='green')
        else:
            self.movement_status_label.config(text="❓ Unknown", foreground='gray')
    
    def update_session_stats(self):
        """Update session statistics display"""
        if self.session_start_time:
            duration = datetime.now() - self.session_start_time
            duration_str = str(duration).split('.')[0]  # Remove microseconds
            self.session_time_label.config(text=f"Duration: {duration_str}")
        
        # Get statistics from analyzer
        stats = self.attention_analyzer.get_statistics()
        if stats and stats['last_5min']['data_points'] > 0:
            recent_stats = stats['last_5min']
            self.avg_attention_label.config(text=f"Avg Attention: {recent_stats['avg_attention']:.1f}%")
            self.distracted_time_label.config(text=f"Distracted Time: {recent_stats['distracted_percentage']:.1f}%")
            self.focused_time_label.config(text=f"Focused Time: {100 - recent_stats['distracted_percentage']:.1f}%")
            self.data_points_label.config(text=f"Data Points: {recent_stats['data_points']}")
    
    def update_detailed_stats(self):
        """Update detailed statistics text"""
        stats = self.attention_analyzer.get_statistics()
        if not stats:
            return
        
        stats_text = "DETAILED STATISTICS\n"
        stats_text += "=" * 50 + "\n\n"
        
        time_windows = [('Last 5 minutes', 'last_5min'), ('Last 15 minutes', 'last_15min'), 
                       ('Last 30 minutes', 'last_30min'), ('Last hour', 'last_hour')]
        
        for window_name, key in time_windows:
            if key in stats and stats[key]['data_points'] > 0:
                data = stats[key]
                stats_text += f"{window_name}:\n"
                stats_text += f"  📊 Average Attention: {data['avg_attention']:.1f}%\n"
                stats_text += f"  🏃 Average Posture: {data['avg_posture']:.1f}%\n"
                stats_text += f"  🎯 Average Movement: {data['avg_movement']:.1f}%\n"
                stats_text += f"  ⚠️  Distracted: {data['distracted_percentage']:.1f}%\n"
                stats_text += f"  📈 Data Points: {data['data_points']}\n\n"
        
        # Add current frame analysis
        if self.current_head_analysis or self.current_posture_analysis or self.current_movement_analysis:
            stats_text += "CURRENT FRAME ANALYSIS\n"
            stats_text += "-" * 30 + "\n"
            
            if self.current_head_analysis:
                stats_text += f"Head Tilt: {self.current_head_analysis['head_tilt']:.1f}°\n"
                stats_text += f"Looking Away: {'Yes' if self.current_head_analysis['is_looking_away'] else 'No'}\n"
            
            if self.current_posture_analysis:
                stats_text += f"Spine Angle: {self.current_posture_analysis['spine_angle']:.1f}°\n"
                stats_text += f"Slouching: {'Yes' if self.current_posture_analysis['is_slouching'] else 'No'}\n"
            
            if self.current_movement_analysis:
                stats_text += f"Movement Score: {self.current_movement_analysis['movement_score']:.4f}\n"
                stats_text += f"Fidgeting: {'Yes' if self.current_movement_analysis['is_fidgeting'] else 'No'}\n"
        
        # Update text widget
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(tk.END, stats_text)
    
    def update_graph(self):
        """Update the real-time attention graph"""
        try:
            if len(self.attention_analyzer.timestamps) < 2:
                return
            
            # Get recent data (last 5 minutes)
            current_time = datetime.now()
            cutoff_time = current_time - timedelta(minutes=5)
            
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
                self.ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=1))
                
                # Rotate x-axis labels for better readability
                plt.setp(self.ax.xaxis.get_majorticklabels(), rotation=45)
                
                # Redraw canvas
                self.canvas.draw()
                
        except Exception as e:
            print(f"Error updating graph: {e}")
    
    def configure_styles(self):
        """Configure custom styles for buttons"""
        style = ttk.Style()
        
        # Configure success button style (green)
        style.configure('Success.TButton',
                       foreground='white',
                       background='#28a745',
                       focuscolor='none')
        style.map('Success.TButton',
                 background=[('active', '#218838')])
        
        # Configure danger button style (red)
        style.configure('Danger.TButton',
                       foreground='white',
                       background='#dc3545',
                       focuscolor='none')
        style.map('Danger.TButton',
                 background=[('active', '#c82333')])
    
    def on_closing(self):
        """Handle application closing"""
        if self.is_running:
            # Ask user if they want to save before closing
            if messagebox.askyesno("Save Session", "Save current session before closing?"):
                self.save_session()
            
            # Stop tracking
            self.stop_tracking()
        
        # Cleanup
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        
        # Close the application
        self.root.quit()
        self.root.destroy()
    
    def create_tooltips(self):
        """Create tooltips for buttons and UI elements"""
        try:
            # Simple tooltip implementation
            def create_tooltip(widget, text):
                def on_enter(event):
                    tooltip = tk.Toplevel()
                    tooltip.wm_overrideredirect(True)
                    tooltip.wm_geometry(f"+{event.x_root+10}+{event.y_root+10}")
                    label = tk.Label(tooltip, text=text, background="lightyellow", 
                                   relief="solid", borderwidth=1, font=("Arial", 9))
                    label.pack()
                    widget.tooltip = tooltip
                
                def on_leave(event):
                    if hasattr(widget, 'tooltip'):
                        widget.tooltip.destroy()
                        del widget.tooltip
                
                widget.bind("<Enter>", on_enter)
                widget.bind("<Leave>", on_leave)
            
            # Add tooltips to buttons
            create_tooltip(self.start_button, "Start tracking attention using webcam")
            create_tooltip(self.stop_button, "Stop the current tracking session")
            create_tooltip(self.save_button, "Save current session data to file")
            create_tooltip(self.load_button, "Load and analyze a previous session")
            create_tooltip(self.export_button, "Export session data to CSV format")
            
        except Exception as e:
            print(f"Error creating tooltips: {e}")
    
    def setup_keyboard_shortcuts(self):
        """Setup keyboard shortcuts for common actions"""
        self.root.bind('<Control-s>', lambda e: self.save_session() if self.current_session else None)
        self.root.bind('<Control-o>', lambda e: self.load_session())
        self.root.bind('<F5>', lambda e: self.start_tracking() if not self.is_running else None)
        self.root.bind('<Escape>', lambda e: self.stop_tracking() if self.is_running else None)
        self.root.bind('<Control-q>', lambda e: self.on_closing())
    
    def show_help_dialog(self):
        """Show help dialog with usage instructions"""
        help_text = """
LAZY HOURS CALCULATOR - HELP

GETTING STARTED:
1. Click 'Start Tracking' to begin monitoring
2. Position yourself 2-3 feet from the camera
3. Ensure good lighting and clear view of upper body
4. The system will track your attention in real-time

METRICS EXPLAINED:
• Attention Score: Overall focus level (0-100%)
• Head Position: Tracks if you're looking at screen vs. away
• Posture Quality: Monitors slouching vs. upright sitting
• Movement Stability: Detects fidgeting vs. steady position

SCORE RANGES:
🟢 70-100%: Excellent focus and posture
🟡 50-69%: Moderate attention, room for improvement
🔴 0-49%: Poor attention, consider break or adjustment

KEYBOARD SHORTCUTS:
• F5: Start tracking
• Escape: Stop tracking
• Ctrl+S: Save session
• Ctrl+O: Load session
• Ctrl+Q: Quit application

TIPS FOR BEST RESULTS:
• Use consistent lighting
• Maintain steady seating position
• Ensure camera captures head and shoulders
• Take breaks every 30-45 minutes

For technical support, check the documentation.
        """
        
        help_window = tk.Toplevel(self.root)
        help_window.title("Help - Lazy Hours Calculator")
        help_window.geometry("600x500")
        help_window.resizable(False, False)
        
        text_widget = tk.Text(help_window, wrap=tk.WORD, padx=20, pady=20, 
                             font=('Arial', 10), state=tk.NORMAL)
        text_widget.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(help_window, orient=tk.VERTICAL, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        text_widget.insert(tk.END, help_text)
        text_widget.config(state=tk.DISABLED)
        
        # Close button
        close_button = ttk.Button(help_window, text="Close", command=help_window.destroy)
        close_button.pack(pady=10)
    
    def create_menu_bar(self):
        """Create application menu bar"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="New Session", command=self.start_tracking)
        file_menu.add_separator()
        file_menu.add_command(label="Save Session", command=self.save_session, 
                             state=tk.DISABLED if not self.current_session else tk.NORMAL)
        file_menu.add_command(label="Load Session", command=self.load_session)
        file_menu.add_command(label="Export to CSV", command=self.export_session,
                             state=tk.DISABLED if not self.current_session else tk.NORMAL)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.on_closing)
        
        # View menu
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_command(label="Refresh Display", command=self.refresh_display)
        view_menu.add_command(label="Clear Statistics", command=self.clear_statistics)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="User Guide", command=self.show_help_dialog)
        help_menu.add_command(label="About", command=self.show_about_dialog)
    
    def refresh_display(self):
        """Refresh the display manually"""
        if self.is_running:
            self.update_gui()
    
    def clear_statistics(self):
        """Clear current statistics display"""
        self.stats_text.delete(1.0, tk.END)
        self.analysis_text.delete(1.0, tk.END)
        
        # Clear graph
        self.attention_line.set_data([], [])
        self.posture_line.set_data([], [])
        self.movement_line.set_data([], [])
        self.canvas.draw()
    
    def show_about_dialog(self):
        """Show about dialog"""
        about_text = """
Lazy Hours Calculator
Attention Tracking System

Version 1.0
Built with Python, OpenCV, and MediaPipe

This application helps monitor attention levels
and posture during work or study sessions using
computer vision and pose detection technology.

© 2025 - Educational Project
        """
        
        messagebox.showinfo("About", about_text)
    
    def run(self):
        """Start the GUI application"""
        try:
            # Configure styles
            self.configure_styles()
            
            # Create menu bar
            self.create_menu_bar()
            
            # Setup keyboard shortcuts
            self.setup_keyboard_shortcuts()
            
            # Create tooltips
            self.create_tooltips()
            
            # Handle window closing
            self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
            
            # Center the window on screen
            self.center_window()
            
            # Start the main loop
            self.root.mainloop()
            
        except Exception as e:
            print(f"Error running application: {e}")
            messagebox.showerror("Application Error", f"Failed to start application: {str(e)}")
        
        finally:
            # Cleanup
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()
    
    def center_window(self):
        """Center the application window on screen"""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')

# Additional utility functions for the GUI

def format_duration(seconds):
    """Format duration in seconds to HH:MM:SS"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

def get_attention_color(score):
    """Get color based on attention score"""
    if score >= 70:
        return '#28a745'  # Green
    elif score >= 50:
        return '#ffc107'  # Yellow/Orange
    else:
        return '#dc3545'  # Red

def validate_camera_access():
    """Validate if camera is accessible"""
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            return ret and frame is not None
        return False
    except Exception:
        return False
                 