import cv2
import mediapipe as mp
import numpy as np
import math
from datetime import datetime

class PoseDetector:
    def __init__(self, config_manager=None, performance_optimizer=None):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.config_manager = config_manager
        self.performance_optimizer = performance_optimizer
        
        # Get optimized settings or use defaults
        if performance_optimizer:
            optimized_settings = performance_optimizer.get_optimized_settings()
            detection_confidence = optimized_settings.get('detection_confidence', 0.3)
            tracking_confidence = optimized_settings.get('tracking_confidence', 0.3)
            model_complexity = 1 if optimized_settings.get('high_quality_landmarks', True) else 0
        else:
            detection_confidence = 0.3
            tracking_confidence = 0.3
            model_complexity = 1

        # Initialize MediaPipe Pose with optimized settings
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            enable_segmentation=False,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )
        
        # Performance tracking
        self.frame_skip_counter = 0
        self.frame_skip_factor = optimized_settings.get('frame_skip', 1) if performance_optimizer else 1
        
        print(f"✓ PoseDetector initialized with confidence: {detection_confidence}")
    
    def update_performance_settings(self, performance_optimizer):
        """Update performance settings during runtime"""
        self.performance_optimizer = performance_optimizer
        optimized_settings = performance_optimizer.get_optimized_settings()
        
        # Update frame skip factor
        self.frame_skip_factor = optimized_settings.get('frame_skip', 1)
        
        # Create new pose detector with updated confidence settings
        detection_confidence = optimized_settings.get('detection_confidence', 0.3)
        tracking_confidence = optimized_settings.get('tracking_confidence', 0.3)
        model_complexity = 1 if optimized_settings.get('high_quality_landmarks', True) else 0
        
        # Close old pose detector and create new one
        self.pose.close()
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            enable_segmentation=False,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )
        
        print(f"✓ Updated pose detector: confidence={detection_confidence}, skip={self.frame_skip_factor}")

    def detect_pose(self, frame):
        """Detect pose landmarks in the frame with performance optimization"""
        # Implement frame skipping for performance
        self.frame_skip_counter += 1
        if self.frame_skip_counter < self.frame_skip_factor:
            return self.last_results if hasattr(self, 'last_results') else None
        
        # Reset counter and process frame
        self.frame_skip_counter = 0
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        # Store results for frame skipping
        self.last_results = results
        
        return results

    def draw_landmarks(self, frame, results):
        """Draw pose landmarks on the frame"""
        if results and results.pose_landmarks:
            # Check if we should draw high-quality landmarks
            if self.performance_optimizer:
                optimized_settings = self.performance_optimizer.get_optimized_settings()
                if not optimized_settings.get('high_quality_landmarks', True):
                    # Draw simplified landmarks for better performance
                    self.draw_simplified_landmarks(frame, results)
                else:
                    # Draw full landmarks
                    self.mp_drawing.draw_landmarks(
                        frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
            else:
                # Default full landmarks
                self.mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
        return frame
    
    def draw_simplified_landmarks(self, frame, results):
        """Draw simplified landmarks for better performance"""
        if not results.pose_landmarks:
            return
        
        # Draw only key landmarks for basic pose tracking
        key_landmarks = [
            self.mp_pose.PoseLandmark.NOSE,
            self.mp_pose.PoseLandmark.LEFT_SHOULDER,
            self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
            self.mp_pose.PoseLandmark.LEFT_HIP,
            self.mp_pose.PoseLandmark.RIGHT_HIP,
            self.mp_pose.PoseLandmark.LEFT_WRIST,
            self.mp_pose.PoseLandmark.RIGHT_WRIST,
        ]
        
        h, w = frame.shape[:2]
        
        # Draw key landmarks as circles
        for landmark_id in key_landmarks:
            landmark = results.pose_landmarks.landmark[landmark_id]
            x, y = int(landmark.x * w), int(landmark.y * h)
            cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
        
        # Draw simplified connections
        connections = [
            (self.mp_pose.PoseLandmark.LEFT_SHOULDER, self.mp_pose.PoseLandmark.RIGHT_SHOULDER),
            (self.mp_pose.PoseLandmark.LEFT_SHOULDER, self.mp_pose.PoseLandmark.LEFT_HIP),
            (self.mp_pose.PoseLandmark.RIGHT_SHOULDER, self.mp_pose.PoseLandmark.RIGHT_HIP),
            (self.mp_pose.PoseLandmark.LEFT_HIP, self.mp_pose.PoseLandmark.RIGHT_HIP),
        ]
        
        for start_landmark, end_landmark in connections:
            start = results.pose_landmarks.landmark[start_landmark]
            end = results.pose_landmarks.landmark[end_landmark]
            start_point = (int(start.x * w), int(start.y * h))
            end_point = (int(end.x * w), int(end.y * h))
            cv2.line(frame, start_point, end_point, (255, 0, 0), 2)

    def get_landmark_coordinates(self, results, landmark_id):
        """Get x, y coordinates of a specific landmark"""
        if results and results.pose_landmarks:
            landmark = results.pose_landmarks.landmark[landmark_id]
            return landmark.x, landmark.y, landmark.z
        return None, None, None

    def calculate_angle(self, point1, point2, point3):
        """Calculate angle between three points"""
        if None in [point1, point2, point3]:
            return None

        x1, y1 = point1[0], point1[1]
        x2, y2 = point2[0], point2[1]
        x3, y3 = point3[0], point3[1]

        # Calculate vectors
        v1 = [x1 - x2, y1 - y2]
        v2 = [x3 - x2, y3 - y2]

        # Calculate angle
        dot_product = v1[0] * v2[0] + v1[1] * v2[1]
        magnitude1 = math.sqrt(v1[0]**2 + v1[1]**2)
        magnitude2 = math.sqrt(v2[0]**2 + v2[1]**2)

        if magnitude1 == 0 or magnitude2 == 0:
            return None

        cos_angle = dot_product / (magnitude1 * magnitude2)
        cos_angle = max(-1, min(1, cos_angle))  # Clamp to [-1, 1]
        angle = math.acos(cos_angle)

        return math.degrees(angle)
    
    def cleanup(self):
        """Clean up MediaPipe resources"""
        if hasattr(self, 'pose'):
            self.pose.close()