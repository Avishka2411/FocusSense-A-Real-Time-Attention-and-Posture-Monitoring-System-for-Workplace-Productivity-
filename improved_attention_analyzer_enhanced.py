import numpy as np
from datetime import datetime, timedelta
import mediapipe as mp

class ImprovedAttentionAnalyzer:
    def __init__(self, config_manager=None):
        self.mp_pose = mp.solutions.pose
        
        # Initialize with config manager or defaults
        self.config_manager = config_manager
        
        if config_manager:
            # Get configurable thresholds
            self.head_tilt_threshold = config_manager.get('attention_thresholds', 'head_tilt_normal', 35)
            self.extreme_head_tilt_threshold = config_manager.get('attention_thresholds', 'head_tilt_extreme', 60)
            self.slouch_threshold = 140  # Keep this as is for now
            self.movement_threshold = config_manager.get('movement_analysis', 'typing_tolerance', 0.15) * 0.8
            self.excessive_movement_threshold = config_manager.get('movement_analysis', 'excessive_movement_threshold', 0.25)
            self.attention_time_window = 30
            
            # Work-specific adjustments from config
            self.typing_movement_tolerance = config_manager.get('movement_analysis', 'typing_tolerance', 0.15)
            self.reading_head_movement_tolerance = config_manager.get('attention_thresholds', 'reading_tolerance', 25)
            self.brief_distraction_forgiveness = config_manager.get('attention_thresholds', 'brief_distraction_seconds', 3)
        else:
            # Fallback to original hard-coded values
            self.head_tilt_threshold = 35
            self.extreme_head_tilt_threshold = 60
            self.slouch_threshold = 140
            self.movement_threshold = 0.12
            self.excessive_movement_threshold = 0.25
            self.attention_time_window = 30
            self.typing_movement_tolerance = 0.15
            self.reading_head_movement_tolerance = 25
            self.brief_distraction_forgiveness = 3

        # Data storage
        self.attention_history = []
        self.posture_history = []
        self.movement_history = []
        self.timestamps = []

        # Movement pattern analysis
        self.previous_hand_positions = []
        self.hand_movement_buffer = []
        self.head_position_buffer = []
        self.distraction_start_time = None

        # Previous frame data
        self.prev_landmarks = None
        self.prev_time = None

        # Calibration for user's normal posture
        self.baseline_posture = None
        self.calibration_frames = []
        self.is_calibrated = False

    def update_config(self, config_manager):
        """Update thresholds from config manager during runtime"""
        self.config_manager = config_manager
        self.head_tilt_threshold = config_manager.get('attention_thresholds', 'head_tilt_normal', 35)
        self.extreme_head_tilt_threshold = config_manager.get('attention_thresholds', 'head_tilt_extreme', 60)
        self.movement_threshold = config_manager.get('movement_analysis', 'typing_tolerance', 0.15) * 0.8
        self.excessive_movement_threshold = config_manager.get('movement_analysis', 'excessive_movement_threshold', 0.25)
        self.typing_movement_tolerance = config_manager.get('movement_analysis', 'typing_tolerance', 0.15)
        self.reading_head_movement_tolerance = config_manager.get('attention_thresholds', 'reading_tolerance', 25)
        self.brief_distraction_forgiveness = config_manager.get('attention_thresholds', 'brief_distraction_seconds', 3)
        
        print(f"✓ Updated analyzer thresholds from configuration")

    def calibrate_baseline_posture(self, results, frame_count=30):
        """Calibrate user's normal sitting posture over first 30 frames"""
        if not results.pose_landmarks or len(self.calibration_frames) >= frame_count:
            if len(self.calibration_frames) >= frame_count and not self.is_calibrated:
                self._calculate_baseline()
            return

        # Get shoulder and hip positions for calibration
        left_shoulder = self._get_landmark_coords(results, self.mp_pose.PoseLandmark.LEFT_SHOULDER)
        right_shoulder = self._get_landmark_coords(results, self.mp_pose.PoseLandmark.RIGHT_SHOULDER)
        left_hip = self._get_landmark_coords(results, self.mp_pose.PoseLandmark.LEFT_HIP)
        right_hip = self._get_landmark_coords(results, self.mp_pose.PoseLandmark.RIGHT_HIP)

        if all(x is not None for x in [left_shoulder, right_shoulder, left_hip, right_hip]):
            avg_shoulder = ((left_shoulder[0] + right_shoulder[0])/2,
                           (left_shoulder[1] + right_shoulder[1])/2)
            avg_hip = ((left_hip[0] + right_hip[0])/2,
                      (left_hip[1] + right_hip[1])/2)

            spine_angle = np.arctan2(
                avg_shoulder[1] - avg_hip[1],
                avg_shoulder[0] - avg_hip[0]
            ) * 180 / np.pi

            self.calibration_frames.append(abs(90 - abs(spine_angle)))

    def _calculate_baseline(self):
        """Calculate baseline posture from calibration frames"""
        if self.calibration_frames:
            self.baseline_posture = np.median(self.calibration_frames)
            self.is_calibrated = True
            print(f"Baseline posture calibrated: {self.baseline_posture:.1f}°")

    def _get_landmark_coords(self, results, landmark_id):
        """Helper to get landmark coordinates"""
        if not results.pose_landmarks:
            return None
        landmark = results.pose_landmarks.landmark[landmark_id]
        return (landmark.x, landmark.y)

    def _is_typing_movement(self, current_landmarks, prev_landmarks):
        """Detect if movement pattern resembles typing"""
        if not current_landmarks or not prev_landmarks or len(current_landmarks) < 5:
            return False

        # Check wrist movements (indices 0, 1 in our landmark list)
        left_wrist_movement = np.sqrt((current_landmarks[0][0] - prev_landmarks[0][0])**2 +
                                     (current_landmarks[0][1] - prev_landmarks[0][1])**2)
        right_wrist_movement = np.sqrt((current_landmarks[1][0] - prev_landmarks[1][0])**2 +
                                      (current_landmarks[1][1] - prev_landmarks[1][1])**2)

        # Typing usually involves coordinated but moderate hand movements
        avg_hand_movement = (left_wrist_movement + right_wrist_movement) / 2

        # Check if movement is in typical typing range and pattern
        return (0.02 < avg_hand_movement < self.typing_movement_tolerance and
                abs(left_wrist_movement - right_wrist_movement) < 0.08)  # Balanced movement

    def analyze_head_pose(self, results):
        """Improved head pose analysis with work-context awareness"""
        if not results.pose_landmarks:
            return None

        # Get key facial landmarks
        nose = results.pose_landmarks.landmark[self.mp_pose.PoseLandmark.NOSE]
        left_ear = results.pose_landmarks.landmark[self.mp_pose.PoseLandmark.LEFT_EAR]
        right_ear = results.pose_landmarks.landmark[self.mp_pose.PoseLandmark.RIGHT_EAR]

        if left_ear and right_ear:
            ear_angle = np.arctan2(
                right_ear.y - left_ear.y,
                right_ear.x - left_ear.x
            ) * 180 / np.pi

            head_tilt = abs(ear_angle)

            # Buffer head positions for trend analysis
            self.head_position_buffer.append(head_tilt)
            if len(self.head_position_buffer) > 10:
                self.head_position_buffer.pop(0)

            # Check for sustained vs. brief head movements
            if len(self.head_position_buffer) >= 5:
                recent_avg_tilt = np.mean(self.head_position_buffer[-5:])
                is_sustained_turn = recent_avg_tilt > self.head_tilt_threshold
            else:
                is_sustained_turn = head_tilt > self.head_tilt_threshold

            # Only penalize extreme or sustained head turns
            is_distracted = head_tilt > self.extreme_head_tilt_threshold or is_sustained_turn

            # More forgiving attention score calculation
            if head_tilt <= self.reading_head_movement_tolerance:
                attention_score = 95  # High score for normal reading positions
            elif head_tilt <= self.head_tilt_threshold:
                attention_score = 85 - (head_tilt - self.reading_head_movement_tolerance) * 2
            elif head_tilt <= self.extreme_head_tilt_threshold:
                attention_score = 70 - (head_tilt - self.head_tilt_threshold) * 1.5
            else:
                attention_score = max(20, 70 - (head_tilt - self.extreme_head_tilt_threshold) * 3)

            return {
                'head_tilt': head_tilt,
                'is_looking_away': is_distracted,
                'attention_score': max(0, min(100, attention_score)),
                'movement_type': 'reading' if head_tilt <= self.reading_head_movement_tolerance else 'distracted'
            }

        return None

    def analyze_posture(self, results, pose_detector):
        """Improved posture analysis with baseline calibration"""
        if not results.pose_landmarks:
            return None

        # Continue calibration if not done
        if not self.is_calibrated:
            self.calibrate_baseline_posture(results)

        # Get shoulder and hip landmarks
        left_shoulder = pose_detector.get_landmark_coordinates(
            results, self.mp_pose.PoseLandmark.LEFT_SHOULDER)
        right_shoulder = pose_detector.get_landmark_coordinates(
            results, self.mp_pose.PoseLandmark.RIGHT_SHOULDER)
        left_hip = pose_detector.get_landmark_coordinates(
            results, self.mp_pose.PoseLandmark.LEFT_HIP)
        right_hip = pose_detector.get_landmark_coordinates(
            results, self.mp_pose.PoseLandmark.RIGHT_HIP)

        if all(x is not None for x in [left_shoulder, right_shoulder, left_hip, right_hip]):
            # Calculate average shoulder and hip positions
            avg_shoulder = ((left_shoulder[0] + right_shoulder[0])/2,
                           (left_shoulder[1] + right_shoulder[1])/2)
            avg_hip = ((left_hip[0] + right_hip[0])/2,
                      (left_hip[1] + right_hip[1])/2)

            # Calculate spine angle
            spine_angle = np.arctan2(
                avg_shoulder[1] - avg_hip[1],
                avg_shoulder[0] - avg_hip[0]
            ) * 180 / np.pi

            spine_angle = abs(90 - abs(spine_angle))

            # Use baseline for more accurate slouch detection
            if self.is_calibrated and self.baseline_posture is not None:
                posture_deviation = abs(spine_angle - self.baseline_posture)
                is_slouching = posture_deviation > 25  # 25 degrees deviation from baseline

                # Score based on deviation from personal baseline
                posture_score = max(20, 100 - (posture_deviation * 2.5))
            else:
                # Fallback to absolute thresholds during calibration
                is_slouching = spine_angle > (180 - self.slouch_threshold)
                posture_score = max(20, 100 - (spine_angle * 1.5))

            return {
                'spine_angle': spine_angle,
                'is_slouching': is_slouching,
                'posture_score': max(0, min(100, posture_score)),
                'baseline_deviation': abs(spine_angle - self.baseline_posture) if self.baseline_posture else 0
            }

        return None

    def analyze_movement(self, results):
        """Improved movement analysis that distinguishes work activities from fidgeting"""
        if not results.pose_landmarks:
            return None

        current_time = datetime.now()
        current_landmarks = []

        # Extract key landmarks for movement analysis
        key_landmarks = [
            self.mp_pose.PoseLandmark.LEFT_WRIST,
            self.mp_pose.PoseLandmark.RIGHT_WRIST,
            self.mp_pose.PoseLandmark.LEFT_SHOULDER,
            self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
            self.mp_pose.PoseLandmark.NOSE
        ]

        for landmark_id in key_landmarks:
            landmark = results.pose_landmarks.landmark[landmark_id]
            current_landmarks.append([landmark.x, landmark.y])

        movement_score = 0
        movement_type = "stable"

        if self.prev_landmarks is not None and self.prev_time is not None:
            # Calculate movement between frames
            movement_sum = 0
            hand_movement_sum = 0

            for i, (curr, prev) in enumerate(zip(current_landmarks, self.prev_landmarks)):
                movement = np.sqrt((curr[0] - prev[0])**2 + (curr[1] - prev[1])**2)
                movement_sum += movement

                # Track hand movements separately (first two landmarks are wrists)
                if i < 2:
                    hand_movement_sum += movement

            # Calculate time difference
            time_diff = (current_time - self.prev_time).total_seconds()

            if time_diff > 0:
                movement_score = movement_sum / time_diff
                hand_movement_rate = hand_movement_sum / time_diff

                # Buffer movements for pattern analysis
                self.hand_movement_buffer.append(hand_movement_rate)
                if len(self.hand_movement_buffer) > 15:
                    self.hand_movement_buffer.pop(0)

                # Determine movement type and adjust scoring
                is_typing = self._is_typing_movement(current_landmarks, self.prev_landmarks)

                if is_typing:
                    movement_type = "typing"
                    # Don't penalize typing movements
                    stability_score = max(70, 95 - (movement_score * 200))
                    is_fidgeting = False
                elif movement_score > self.excessive_movement_threshold:
                    movement_type = "excessive"
                    stability_score = max(10, 60 - (movement_score * 400))
                    is_fidgeting = True
                elif movement_score > self.movement_threshold:
                    movement_type = "moderate"
                    stability_score = max(40, 80 - (movement_score * 300))
                    is_fidgeting = False
                else:
                    movement_type = "stable"
                    stability_score = min(100, 90 + (movement_score * 50))
                    is_fidgeting = False
        else:
            is_fidgeting = False
            stability_score = 85

        self.prev_landmarks = current_landmarks
        self.prev_time = current_time

        return {
            'movement_score': movement_score,
            'is_fidgeting': is_fidgeting,
            'stability_score': max(0, min(100, stability_score)),
            'movement_type': movement_type
        }

    def calculate_overall_attention(self, head_analysis, posture_analysis, movement_analysis):
        """Improved overall attention calculation with work-context weighting"""
        scores = []
        weights = []

        if head_analysis:
            # Adjust weight based on movement type
            head_weight = 0.4 if head_analysis.get('movement_type') == 'reading' else 0.5
            scores.append(head_analysis['attention_score'])
            weights.append(head_weight)

        if posture_analysis:
            # Slightly reduce posture weight if it's within reasonable range
            posture_weight = 0.25 if posture_analysis.get('baseline_deviation', 100) < 20 else 0.35
            scores.append(posture_analysis['posture_score'])
            weights.append(posture_weight)

        if movement_analysis:
            # Reduce movement penalty for work-related activities
            movement_weight = 0.1 if movement_analysis.get('movement_type') == 'typing' else 0.2
            scores.append(movement_analysis['stability_score'])
            weights.append(movement_weight)

        if scores:
            weighted_score = sum(s * w for s, w in zip(scores, weights)) / sum(weights)

            # Apply work-context bonus (now configurable)
            bonus = 0
            if self.config_manager:
                if movement_analysis and movement_analysis.get('movement_type') == 'typing':
                    bonus += self.config_manager.get('scoring', 'typing_activity_bonus', 5)
                if head_analysis and head_analysis.get('movement_type') == 'reading':
                    bonus += self.config_manager.get('scoring', 'reading_position_bonus', 3)
            else:
                # Fallback bonuses
                if movement_analysis and movement_analysis.get('movement_type') == 'typing':
                    bonus += 5
                if head_analysis and head_analysis.get('movement_type') == 'reading':
                    bonus += 3

            final_score = min(100, weighted_score + bonus)

            # Implement brief distraction forgiveness
            final_score = self._apply_distraction_forgiveness(final_score)
            return final_score

        # Return default score from config or fallback
        return self.config_manager.get('scoring', 'default_work_score', 75) if self.config_manager else 75

    def _apply_distraction_forgiveness(self, current_score):
        """Forgive brief distractions (< configured seconds)"""
        current_time = datetime.now()
        if current_score < 50:  # Distracted
            if self.distraction_start_time is None:
                self.distraction_start_time = current_time
            else:
                distraction_duration = (current_time - self.distraction_start_time).total_seconds()
                if distraction_duration < self.brief_distraction_forgiveness:
                    # Forgive brief distractions - return higher score
                    return min(70, current_score + 20)
        else:  # Not distracted
            self.distraction_start_time = None

        return current_score

    def update_history(self, attention_score, posture_score, movement_score):
        """Update historical data with improved data management"""
        current_time = datetime.now()
        self.attention_history.append(attention_score)
        self.posture_history.append(posture_score)
        self.movement_history.append(movement_score)
        self.timestamps.append(current_time)

        # Keep only recent data (configurable hours or default 2 hours)
        keep_hours = self.config_manager.get('performance', 'max_history_hours', 2) if self.config_manager else 2
        cutoff_time = current_time - timedelta(hours=keep_hours)

        while self.timestamps and self.timestamps[0] < cutoff_time:
            self.timestamps.pop(0)
            self.attention_history.pop(0)
            self.posture_history.pop(0)
            self.movement_history.pop(0)

    def get_statistics(self):
        """Enhanced statistics with work-pattern insights"""
        if not self.attention_history:
            return None

        current_time = datetime.now()
        stats = {}

        time_windows = {
            'last_5min': 5,
            'last_15min': 15,
            'last_30min': 30,
            'last_hour': 60
        }

        for window_name, minutes in time_windows.items():
            cutoff_time = current_time - timedelta(minutes=minutes)

            # Filter data for this time window
            window_attention = []
            window_posture = []
            window_movement = []

            for i, timestamp in enumerate(self.timestamps):
                if timestamp >= cutoff_time:
                    window_attention.append(self.attention_history[i])
                    window_posture.append(self.posture_history[i])
                    window_movement.append(self.movement_history[i])

            if window_attention:
                # More nuanced distraction classification
                good_focus = sum(1 for x in window_attention if x >= 70)
                moderate_focus = sum(1 for x in window_attention if 50 <= x < 70)
                poor_focus = sum(1 for x in window_attention if x < 50)
                total = len(window_attention)

                stats[window_name] = {
                    'avg_attention': np.mean(window_attention),
                    'avg_posture': np.mean(window_posture),
                    'avg_movement': np.mean(window_movement),
                    'excellent_focus_percentage': (good_focus / total) * 100,
                    'moderate_focus_percentage': (moderate_focus / total) * 100,
                    'poor_focus_percentage': (poor_focus / total) * 100,
                    'distracted_percentage': (poor_focus / total) * 100,  # Keep for compatibility
                    'data_points': total,
                    'focus_trend': self._calculate_trend(window_attention)
                }
            else:
                stats[window_name] = {
                    'avg_attention': 0,
                    'avg_posture': 0,
                    'avg_movement': 0,
                    'excellent_focus_percentage': 0,
                    'moderate_focus_percentage': 0,
                    'poor_focus_percentage': 0,
                    'distracted_percentage': 0,
                    'data_points': 0,
                    'focus_trend': 'stable'
                }

        return stats

    def _calculate_trend(self, scores):
        """Calculate if attention is improving, declining, or stable"""
        if len(scores) < 10:
            return 'stable'

        first_half = np.mean(scores[:len(scores)//2])
        second_half = np.mean(scores[len(scores)//2:])
        diff = second_half - first_half

        if diff > 5:
            return 'improving'
        elif diff < -5:
            return 'declining'
        else:
            return 'stable'

    def get_calibration_status(self):
        """Get calibration status for GUI display"""
        return {
            'is_calibrated': self.is_calibrated,
            'calibration_progress': len(self.calibration_frames),
            'baseline_posture': self.baseline_posture
        }