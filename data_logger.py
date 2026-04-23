import pandas as pd
import json
from datetime import datetime
import os

class DataLogger:
    def __init__(self, log_directory="attention_logs"):
        self.log_directory = log_directory
        self.current_session_file = None
        self.session_data = []
        
        # Create log directory if it doesn't exist
        os.makedirs(log_directory, exist_ok=True)
        
    def start_session(self, session_name=None):
        """Start a new logging session"""
        if session_name is None:
            session_name = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.current_session_file = os.path.join(
            self.log_directory, f"{session_name}.json"
        )
        
        self.session_data = []
        
        # Create session metadata
        session_info = {
            'session_name': session_name,
            'start_time': datetime.now().isoformat(),
            'data_points': []
        }
        
        return session_name
    
    def log_data_point(self, attention_score, head_analysis, posture_analysis, 
                      movement_analysis, overall_score):
        """Log a single data point"""
        if self.current_session_file is None:
            self.start_session()
        
        data_point = {
            'timestamp': datetime.now().isoformat(),
            'overall_attention_score': overall_score,
            'attention_score': attention_score,
            'head_analysis': head_analysis,
            'posture_analysis': posture_analysis,
            'movement_analysis': movement_analysis
        }
        
        self.session_data.append(data_point)
    
    def save_session(self):
        """Save current session data to file"""
        if self.current_session_file and self.session_data:
            session_info = {
                'session_name': os.path.basename(self.current_session_file).replace('.json', ''),
                'start_time': self.session_data[0]['timestamp'] if self.session_data else datetime.now().isoformat(),
                'end_time': datetime.now().isoformat(),
                'total_data_points': len(self.session_data),
                'data_points': self.session_data
            }
            
            with open(self.current_session_file, 'w') as f:
                json.dump(session_info, f, indent=2)
            
            return self.current_session_file
        
        return None
    
    def load_session(self, session_file):
        """Load session data from file"""
        try:
            with open(session_file, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            return None
    
    def export_to_csv(self, session_file, output_file=None):
        """Export session data to CSV format"""
        session_data = self.load_session(session_file)
        if not session_data:
            return None
        
        # Flatten the data for CSV export
        rows = []
        for data_point in session_data['data_points']:
            row = {
                'timestamp': data_point['timestamp'],
                'overall_attention_score': data_point['overall_attention_score'],
                'attention_score': data_point['attention_score']
            }
            
            # Add head analysis data
            if data_point['head_analysis']:
                row.update({
                    'head_tilt': data_point['head_analysis']['head_tilt'],
                    'is_looking_away': data_point['head_analysis']['is_looking_away'],
                    'head_attention_score': data_point['head_analysis']['attention_score']
                })
            
            # Add posture analysis data
            if data_point['posture_analysis']:
                row.update({
                    'spine_angle': data_point['posture_analysis']['spine_angle'],
                    'is_slouching': data_point['posture_analysis']['is_slouching'],
                    'posture_score': data_point['posture_analysis']['posture_score']
                })
            
            # Add movement analysis data
            if data_point['movement_analysis']:
                row.update({
                    'movement_score': data_point['movement_analysis']['movement_score'],
                    'is_fidgeting': data_point['movement_analysis']['is_fidgeting'],
                    'stability_score': data_point['movement_analysis']['stability_score']
                })
            
            rows.append(row)
        
        # Create DataFrame and save to CSV
        df = pd.DataFrame(rows)
        
        if output_file is None:
            output_file = session_file.replace('.json', '.csv')
        
        df.to_csv(output_file, index=False)
        return output_file
    
    def get_session_summary(self, session_file):
        """Get summary statistics for a session"""
        session_data = self.load_session(session_file)
        if not session_data:
            return None
        
        data_points = session_data['data_points']
        if not data_points:
            return None
        
        # Calculate summary statistics
        attention_scores = [dp['overall_attention_score'] for dp in data_points]
        
        summary = {
            'session_name': session_data['session_name'],
            'start_time': session_data['start_time'],
            'end_time': session_data['end_time'],
            'duration_minutes': len(data_points) / 60,  # Assuming 1 data point per second
            'total_data_points': len(data_points),
            'average_attention_score': sum(attention_scores) / len(attention_scores),
            'min_attention_score': min(attention_scores),
            'max_attention_score': max(attention_scores),
            'distracted_percentage': sum(1 for score in attention_scores if score < 50) / len(attention_scores) * 100,
            'focused_percentage': sum(1 for score in attention_scores if score >= 70) / len(attention_scores) * 100
        }
        
        return summary
    
    def list_sessions(self):
        """List all available session files"""
        session_files = []
        for filename in os.listdir(self.log_directory):
            if filename.endswith('.json'):
                filepath = os.path.join(self.log_directory, filename)
                session_files.append(filepath)
        
        return sorted(session_files, key=os.path.getmtime, reverse=True)