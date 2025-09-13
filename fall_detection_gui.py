#!/usr/bin/env python3
"""
Modern Fall Detection GUI
- Upgraded UI with webcam toggle and camera test button
- Keeps all original detection features, improved layout and live stats

Dependencies:
    pip install opencv-python mediapipe PyQt5 numpy
    Optional: pygame for audio, tflite-runtime or tensorflow for TFLite

Save as modern_fall_detection_gui.py and run: python modern_fall_detection_gui.py
"""

import sys
import os
import time
import logging
import logging.handlers
import datetime
import threading
from pathlib import Path
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any
import requests
import cv2
import numpy as np

def setup_logging():
    """Configure logging with both console and file handlers"""
    # Create logs directory if it doesn't exist
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    # Create a custom formatter
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    formatter = logging.Formatter(log_format)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # Set root logger to capture all messages
    
    # Clear any existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Console handler (INFO level)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    # File handler (DEBUG level)
    log_file = os.path.join(log_dir, 'fall_detection.log')
    file_handler = logging.FileHandler(log_file, mode='w')  # Overwrite log file each run
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    
    # Add handlers to root logger
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    
    # Set log level for specific noisy modules
    logging.getLogger('tensorflow').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)
    
    return logging.getLogger(__name__)

# Initialize logging
logger = setup_logging()

# GUI
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton, QFileDialog, QVBoxLayout,
    QHBoxLayout, QWidget, QCheckBox, QSpinBox, QDoubleSpinBox, QGroupBox,
    QFormLayout, QTextEdit, QMessageBox, QLineEdit, QSizePolicy, QFrame
)
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import Qt, pyqtSignal, QThread, QSize

# Audio (optional)
try:
    import pygame
    AUDIO_AVAILABLE = True
except Exception:
    AUDIO_AVAILABLE = False

# TFLite import fallback
try:
    import tflite_runtime.interpreter as tflite
except Exception:
    try:
        import tensorflow as tf
        tflite = tf.lite
    except Exception:
        tflite = None

# MediaPipe
try:
    import mediapipe as mp
except Exception:
    mp = None


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("FallGUI")


@dataclass
class Config:
    # Model and detection settings
    model_path: str = 'fall_transformer.tflite'
    input_timesteps: int = 30
    fall_threshold: float = 0.97
    min_keypoint_confidence: float = 0.3
    fall_cooldown: float = 10.0
    pose_complexity: int = 0
    detection_confidence: float = 0.5
    tracking_confidence: float = 0.5
    min_consecutive_falls: int = 1  # Reduced from 5 to 1 to trigger alarm faster
    alarm_duration: float = 10.0  # Increased from 3.0 to 10.0 seconds

    # Pushover notification settings
    pushover_enabled: bool = True
    pushover_api_token: str = 'u4et9ismf1bbebfp8aqddwsphswuou'  # Your user key
    pushover_app_token: str = 'a9mtsswxmffu6qxtbayv6ti8kc6bud'  # Your application token (required)
    pushover_device: str = ''  # Empty string means send to all devices
    pushover_sound: str = 'siren'  # Notification sound

if mp is None:
    raise ImportError("mediapipe is required. Install with `pip install mediapipe`.")

class KeypointData:
    mp_to_custom = {
        mp.solutions.pose.PoseLandmark.NOSE: 'Nose',
        mp.solutions.pose.PoseLandmark.LEFT_EYE: 'Left Eye',
        mp.solutions.pose.PoseLandmark.RIGHT_EYE: 'Right Eye',
        mp.solutions.pose.PoseLandmark.LEFT_EAR: 'Left Ear',
        mp.solutions.pose.PoseLandmark.RIGHT_EAR: 'Right Ear',
        mp.solutions.pose.PoseLandmark.LEFT_SHOULDER: 'Left Shoulder',
        mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER: 'Right Shoulder',
        mp.solutions.pose.PoseLandmark.LEFT_ELBOW: 'Left Elbow',
        mp.solutions.pose.PoseLandmark.RIGHT_ELBOW: 'Right Elbow',
        mp.solutions.pose.PoseLandmark.LEFT_WRIST: 'Left Wrist',
        mp.solutions.pose.PoseLandmark.RIGHT_WRIST: 'Right Wrist',
        mp.solutions.pose.PoseLandmark.LEFT_HIP: 'Left Hip',
        mp.solutions.pose.PoseLandmark.RIGHT_HIP: 'Right Hip',
        mp.solutions.pose.PoseLandmark.LEFT_KNEE: 'Left Knee',
        mp.solutions.pose.PoseLandmark.RIGHT_KNEE: 'Right Knee',
        mp.solutions.pose.PoseLandmark.LEFT_ANKLE: 'Left Ankle',
        mp.solutions.pose.PoseLandmark.RIGHT_ANKLE: 'Right Ankle'
    }

    names = [
        'Left Ankle', 'Left Ear', 'Left Elbow', 'Left Eye', 'Left Hip',
        'Left Knee', 'Left Shoulder', 'Left Wrist', 'Nose', 'Right Ankle',
        'Right Ear', 'Right Elbow', 'Right Eye', 'Right Hip', 'Right Knee',
        'Right Shoulder', 'Right Wrist'
    ]


    name_to_idx = {name: i for i, name in enumerate(names)}
    num_features = len(names) * 3


class AudioManager:
    def __init__(self, config: Config):
        self.config = config
        self.alarm_active = False
        self.stop_alarm_flag = False
        self._alarm_thread = None
        self._audio_initialized = False
        self._init_audio()

    def _init_audio(self):
        """Initialize audio system with error handling"""
        if not AUDIO_AVAILABLE:
            logger.warning("Audio not available (pygame not installed)")
            return
            
        try:
            # Try to initialize pygame mixer
            pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            self._audio_initialized = True
            logger.info("Audio system initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize audio system: {e}")
            self._audio_initialized = False

    def _make_sound(self, duration: float = 0.5, frequency: int = 800):
        """Generate a beep sound with the specified duration and frequency"""
        if not (AUDIO_AVAILABLE and self._audio_initialized):
            return None
            
        try:
            sample_rate = 22050
            frames = int(duration * sample_rate)
            arr = np.zeros((frames, 2), dtype=np.int16)
            
            # Generate a more noticeable alarm sound (pulse pattern)
            for i in range(frames):
                # Modulate volume for a pulsing effect
                volume = 0.5 * (1 + np.sin(2 * np.pi * 2 * i / sample_rate))
                val = int(volume * 16383 * np.sin(2 * np.pi * frequency * i / sample_rate))
                arr[i, 0] = val
                arr[i, 1] = val
                
            return pygame.sndarray.make_sound(arr)
        except Exception as e:
            logger.error(f"Error generating sound: {e}")
            return None

    def start_alarm(self):
        """Start the alarm sound in a separate thread"""
        if not self._audio_initialized:
            logger.warning("Audio not initialized, cannot start alarm")
            return False
            
        # Stop any currently playing alarm
        self.stop_alarm()
        
        # Set alarm as active
        self.alarm_active = True
        self.stop_alarm_flag = False
        
        # Start the alarm thread
        self._start_threaded()
        return True

    def _start_threaded(self):
        """Start the alarm in a background thread"""
        if not self._audio_initialized or (self._alarm_thread and self._alarm_thread.is_alive()):
            return
            
        try:
            self._alarm_thread = threading.Thread(
                target=self._alarm_loop, 
                daemon=True,
                name="AlarmThread"
            )
            self._alarm_thread.start()
        except Exception as e:
            logger.error(f"Failed to start alarm thread: {e}")
            self.alarm_active = False

    def _alarm_loop(self):
        """Main alarm loop that plays the alarm sound repeatedly"""
        if not self._audio_initialized:
            return
            
        start_time = time.time()
        alarm_duration = self.config.alarm_duration
        
        try:
            # Create the alarm sound
            snd = self._make_sound(0.3, 1000)  # Shorter beep for more responsive feel
            
            while not self.stop_alarm_flag and (time.time() - start_time) < alarm_duration:
                try:
                    if snd:
                        snd.play()
                        # Wait for sound to finish or until stop is requested
                        time_elapsed = time.time() - start_time
                        time_left = max(0, alarm_duration - time_elapsed)
                        wait_time = min(0.3, time_left)  # Shorter wait for more responsive stop
                        
                        # Small sleep to prevent high CPU usage
                        for _ in range(int(wait_time * 10)):
                            if self.stop_alarm_flag:
                                break
                            time.sleep(0.1)
                except Exception as e:
                    logger.error(f"Error playing alarm sound: {e}")
                    break
                    
        except Exception as e:
            logger.error(f"Alarm loop error: {e}")
        finally:
            self.alarm_active = False

    def stop_alarm(self):
        """Stop any currently playing alarm"""
        self.stop_alarm_flag = True
        self.alarm_active = False
        
        # Give a small delay to allow the alarm thread to terminate
        if self._alarm_thread and self._alarm_thread.is_alive():
            try:
                self._alarm_thread.join(timeout=0.5)
            except Exception as e:
                logger.warning(f"Error stopping alarm thread: {e}")
        
        # Reset the stop flag for future alarms
        self.stop_alarm_flag = False


class NotificationManager:
    """Handles sending notifications via Pushover"""
    
    def __init__(self, config: Config):
        self.config = config
        self.last_notification_time = 0
        self.notification_cooldown = 300  # 5 minutes cooldown between notifications
        
        # Enable debug logging for notification manager
        logger.setLevel(logging.DEBUG)
        
        self.enabled = (
            hasattr(config, 'pushover_enabled') and 
            config.pushover_enabled and 
            hasattr(config, 'pushover_app_token') and 
            bool(config.pushover_app_token) and
            hasattr(config, 'pushover_api_token') and
            bool(config.pushover_api_token)
        )
        
        logger.debug(f"NotificationManager initialized with config: {vars(config)}")
        logger.debug(f"Pushover enabled: {self.enabled}")
        logger.debug(f"App token available: {hasattr(config, 'pushover_app_token') and bool(config.pushover_app_token)}")
        logger.debug(f"API token available: {hasattr(config, 'pushover_api_token') and bool(config.pushover_api_token)}")
        
        if self.enabled:
            logger.info("Pushover notifications are ENABLED and properly configured")
        else:
            missing = []
            if not hasattr(config, 'pushover_enabled') or not config.pushover_enabled:
                missing.append("pushover_enabled is False")
            if not hasattr(config, 'pushover_app_token') or not config.pushover_app_token:
                missing.append("missing or empty pushover_app_token")
            if not hasattr(config, 'pushover_api_token') or not config.pushover_api_token:
                missing.append("missing or empty pushover_api_token")
                
            logger.warning(f"Pushover notifications are DISABLED. Issues: {', '.join(missing)}")
    
    def send_fall_alert(self, confidence: float, timestamp: float) -> bool:
        """Send a fall detection alert via Pushover"""
        logger.info("\n=== SENDING PUSHOVER NOTIFICATION ===")
        logger.info(f"- Confidence: {confidence:.2f}")
        logger.info(f"- Timestamp: {timestamp}")
        logger.info(f"- Pushover enabled: {self.enabled}")
        logger.info(f"- App token: {'set' if hasattr(self.config, 'pushover_app_token') and self.config.pushover_app_token else 'MISSING'}")
        logger.info(f"- API token: {'set' if hasattr(self.config, 'pushover_api_token') and self.config.pushover_api_token else 'MISSING'}")
        logger.info(f"- Current time: {time.time()}")
        logger.info(f"- Last notification time: {self.last_notification_time}")
        logger.info(f"- Cooldown period: {self.notification_cooldown}s")
        logger.info(f"- Time since last notification: {time.time() - self.last_notification_time if self.last_notification_time > 0 else 'N/A'}")
        
        if not self.enabled:
            logger.error("Cannot send notification: Pushover is disabled in configuration")
            if not hasattr(self.config, 'pushover_enabled') or not self.config.pushover_enabled:
                logger.error("Reason: pushover_enabled is False")
            if not hasattr(self.config, 'pushover_app_token') or not self.config.pushover_app_token:
                logger.error("Reason: pushover_app_token is missing or empty")
            if not hasattr(self.config, 'pushover_api_token') or not self.config.pushover_api_token:
                logger.error("Reason: pushover_api_token is missing or empty")
            return False
            
        current_time = time.time()
        if current_time - self.last_notification_time < self.notification_cooldown:
            time_left = int(self.notification_cooldown - (current_time - self.last_notification_time))
            logger.warning(f"Skipping notification - in cooldown period ({time_left}s remaining)")
            return False
            
        try:
            # Format the message
            timestamp_str = datetime.datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')
            message = f"🚨 Fall Detected!\n" \
                     f"Confidence: {confidence:.2f}\n" \
                     f"Time: {timestamp_str}"
            
            # Prepare the request
            url = "https://api.pushover.net/1/messages.json"
            data = {
                "token": self.config.pushover_app_token,  
                "user": self.config.pushover_api_token,  
                "message": message,
                "title": "🚨 Fall Detection Alert",
                "sound": self.config.pushover_sound,
                "priority": 1, 
                "retry": 30,   
                "expire": 300   
            }
            
            # Add device if specified
            if self.config.pushover_device:
                data["device"] = self.config.pushover_device
            
            logger.info(f"Sending Pushover request to {url}")
            # Log the request data but mask the tokens for security
            masked_data = data.copy()
            if 'token' in masked_data:
                masked_data['token'] = f"{masked_data['token'][:4]}...{masked_data['token'][-4:]}" if masked_data['token'] else 'EMPTY'
            if 'user' in masked_data:
                masked_data['user'] = f"{masked_data['user'][:4]}...{masked_data['user'][-4:]}" if masked_data['user'] else 'EMPTY'
            logger.info(f"Request data (tokens masked): {masked_data}")
            
            # Send the request
            response = requests.post(url, data=data, timeout=10)
            response.raise_for_status()
            
            self.last_notification_time = current_time
            logger.info(f"Pushover notification sent successfully: {response.text}")
            return True
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to send Pushover notification: {e}")
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_details = e.response.json()
                    logger.error(f"Pushover API error: {error_details}")
                    logger.error(f"Status code: {e.response.status_code}")
                    logger.error(f"Response text: {e.response.text}")
                except Exception as parse_err:
                    logger.error(f"Could not parse error response: {parse_err}")
            return False
            
        except Exception as e:
            logger.error(f"Unexpected error sending Pushover notification: {e}", exc_info=True)
            return False


# ----------------------------
# Model manager
# ----------------------------
class ModelManager:
    def __init__(self, config: Config):
        self.config = config
        self.interpreter: Optional[tflite.Interpreter] = None
        self.input_details = None
        self.output_details = None

    def load_model(self) -> bool:
        if tflite is None:
            logger.error("No TFLite interpreter available (install tflite-runtime or tensorflow).")
            return False
        p = Path(self.config.model_path)
        if not p.exists():
            logger.error(f"Model file not found: {self.config.model_path}")
            return False
        try:
            self.interpreter = tflite.Interpreter(model_path=str(p))
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()

            shape = tuple(self.input_details[0]['shape'])
            # Allow flexible check: second dim should match timesteps, third should match num features
            if len(shape) >= 3:
                if shape[1] != self.config.input_timesteps or shape[2] != KeypointData.num_features:
                    logger.warning(f"Model input shape is {shape}. Expected (*, {self.config.input_timesteps}, {KeypointData.num_features}).")
                    # we won't fail outright - but warn. If your model expects different order, adjust config.
            logger.info("TFLite model loaded.")
            return True
        except Exception as e:
            logger.error(f"Failed to load tflite model: {e}")
            return False

    def predict(self, sequence: np.ndarray) -> float:
        if self.interpreter is None:
            raise RuntimeError("Model not loaded")
        try:
            inp = np.expand_dims(sequence, axis=0).astype(np.float32)
            self.interpreter.set_tensor(self.input_details[0]['index'], inp)
            self.interpreter.invoke()
            out = self.interpreter.get_tensor(self.output_details[0]['index'])
            return float(out.reshape(-1)[0])
        except Exception as e:
            logger.error(f"Model predict error: {e}")
            return 0.0


# ----------------------------
# Feature extraction
# ----------------------------
class FeatureExtractor:
    def __init__(self, config: Config):
        self.config = config
        self.keypoint_data = KeypointData()

    def get_keypoint_indices(self, name: str) -> Tuple[int, int, int]:
        if name not in self.keypoint_data.name_to_idx:
            raise ValueError(f"Unknown keypoint name: {name}")
        idx = self.keypoint_data.name_to_idx[name]
        return idx * 3, idx * 3 + 1, idx * 3 + 2

    def extract_features(self, pose_results) -> np.ndarray:
        features = np.zeros(KeypointData.num_features, dtype=np.float32)
        if not pose_results or not getattr(pose_results, 'pose_landmarks', None):
            return features
        landmarks = pose_results.pose_landmarks.landmark
        for mp_landmark, custom_name in self.keypoint_data.mp_to_custom.items():
            if custom_name in self.keypoint_data.name_to_idx:
                try:
                    lm = landmarks[mp_landmark.value]
                    xi, yi, ci = self.get_keypoint_indices(custom_name)
                    features[xi] = lm.x
                    features[yi] = lm.y
                    # Use visibility if present; fallback to 1.0
                    features[ci] = getattr(lm, 'visibility', 1.0)
                except Exception:
                    continue
        return self._normalize_features(features)

    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        normalized = features.copy()
        try:
            ref_points = {'ls': 'Left Shoulder', 'rs': 'Right Shoulder', 'lh': 'Left Hip', 'rh': 'Right Hip'}
            coords = {}
            for k, name in ref_points.items():
                xi, yi, ci = self.get_keypoint_indices(name)
                coords[k] = {'x': features[xi], 'y': features[yi], 'c': features[ci]}

            def mid(p1, p2):
                valid1 = p1['c'] > self.config.min_keypoint_confidence
                valid2 = p2['c'] > self.config.min_keypoint_confidence
                if valid1 and valid2:
                    return {'x': (p1['x'] + p2['x']) / 2.0, 'y': (p1['y'] + p2['y']) / 2.0}
                if valid1:
                    return {'x': p1['x'], 'y': p1['y']}
                if valid2:
                    return {'x': p2['x'], 'y': p2['y']}
                return None

            mid_shoulder = mid(coords['ls'], coords['rs'])
            mid_hip = mid(coords['lh'], coords['rh'])
            if mid_hip is None:
                return normalized
            reference_height = None
            if mid_shoulder is not None:
                reference_height = abs(mid_shoulder['y'] - mid_hip['y'])
                if reference_height < 1e-6:
                    reference_height = None
            for name in self.keypoint_data.names:
                xi, yi, _ = self.get_keypoint_indices(name)
                normalized[xi] -= mid_hip['x']
                normalized[yi] -= mid_hip['y']
                if reference_height:
                    normalized[xi] /= reference_height
                    normalized[yi] /= reference_height
        except Exception as e:
            logger.warning(f"Normalization error: {e}")
            return features
        return normalized


class FallDetector:
    def __init__(self, config: Config):
        self.config = config
        self.model_manager = ModelManager(config)
        self.feature_extractor = FeatureExtractor(config)
        self.audio_manager = AudioManager(config)
        self.notification_manager = NotificationManager(config)  # Add notification manager
        self.feature_sequence = deque(maxlen=config.input_timesteps)
        self.last_fall_time = 0.0
        self.last_notification_time = 0.0
        self.fall_events: List[str] = []
        self.consecutive_falls = 0
        self.current_fall_state = False
        self.sequence_ready = False

        # MediaPipe pose object will be created when initialize() is called (in worker thread)
        self.mp_pose = mp.solutions.pose
        self.pose = None

    def initialize(self) -> bool:
        if not self.model_manager.load_model():
            return False
        try:
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=self.config.pose_complexity,
                smooth_landmarks=True,
                min_detection_confidence=self.config.detection_confidence,
                min_tracking_confidence=self.config.tracking_confidence
            )
            logger.info("MediaPipe Pose initialized.")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize MediaPipe Pose: {e}")
            return False

    def process_frame(self, frame: np.ndarray, timestamp: float) -> Tuple[str, float, bool, Dict]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.pose.process(rgb)
        pose_detected = results.pose_landmarks is not None
        features = self.feature_extractor.extract_features(results)
        self.feature_sequence.append(features)
        self.sequence_ready = len(self.feature_sequence) == self.config.input_timesteps
        
        detection_info = {
            'consecutive_falls': self.consecutive_falls,
            'current_fall_state': self.current_fall_state,
            'alarm_active': self.audio_manager.alarm_active,
            'sequence_ready': self.sequence_ready,
            'frames_needed': self.config.input_timesteps - len(self.feature_sequence)
        }
        
        if self.sequence_ready:
            seq_array = np.array(self.feature_sequence, dtype=np.float32)
            prob = self.model_manager.predict(seq_array)
            
            if prob >= self.config.fall_threshold:
                self.consecutive_falls += 1
                self.current_fall_state = True
                
                # Log detection details
                logger.info(f"Fall detected! Confidence: {prob:.3f}, Consecutive falls: {self.consecutive_falls}")
                
                # Check if we've detected enough consecutive falls and cooldown has passed
                if self.consecutive_falls >= self.config.min_consecutive_falls:
                    time_since_last_fall = timestamp - self.last_fall_time
                    logger.info(f"Enough consecutive falls detected. Time since last fall: {time_since_last_fall:.1f}s (cooldown: {self.config.fall_cooldown}s)")
                    
                    if time_since_last_fall > self.config.fall_cooldown:
                        msg = f"FALL DETECTED at {timestamp:.1f}s (conf {prob:.3f})"
                        logger.warning(msg)
                        self.fall_events.append(msg)
                        self.last_fall_time = timestamp
                        
                        # Log notification manager status
                        logger.info("=== NOTIFICATION STATUS ===")
                        logger.info(f"Notification manager enabled: {self.notification_manager.enabled}")
                        logger.info(f"Pushover enabled in config: {getattr(self.config, 'pushover_enabled', 'NOT SET')}")
                        logger.info(f"Pushover app token available: {bool(getattr(self.config, 'pushover_app_token', None))}")
                        logger.info(f"Pushover API token available: {bool(getattr(self.config, 'pushover_api_token', None))}")
                        logger.info(f"Notification manager initialized: {hasattr(self, 'notification_manager')}")
                        
                        # Ensure any previous alarm is stopped before starting a new one
                        if self.audio_manager.alarm_active:
                            logger.info("Stopping previous alarm")
                            self.audio_manager.stop_alarm()
                        
                        # Start the alarm sound
                        try:
                            logger.info("Starting alarm sound")
                            self.audio_manager.start_alarm()
                            logger.info("Alarm triggered for fall detection")
                            
                            # Send push notification if enabled
                            should_send_notification = (
                                getattr(self.config, 'pushover_enabled', False) and 
                                hasattr(self.config, 'pushover_app_token') and 
                                self.config.pushover_app_token
                            )
                            
                            logger.info(f"Should send notification: {should_send_notification}")
                            
                            if should_send_notification:
                                logger.info("Attempting to send Pushover notification...")
                                notification_sent = self.notification_manager.send_fall_alert(prob, time.time())
                                if notification_sent:
                                    logger.info("Pushover notification sent successfully")
                                else:
                                    logger.warning("Failed to send fall detection notification")
                            else:
                                logger.warning("Pushover notification skipped due to configuration")
                                if not getattr(self.config, 'pushover_enabled', False):
                                    logger.warning("Reason: Pushover is not enabled in config")
                                if not hasattr(self.config, 'pushover_app_token') or not self.config.pushover_app_token:
                                    logger.warning("Reason: Missing or empty pushover_app_token")
                            
                        except Exception as e:
                            logger.error(f"Error in alarm/notification handling: {e}", exc_info=True)
                    else:
                        logger.info(f"Skipping notification - in cooldown period ({time_since_last_fall:.1f}s < {self.config.fall_cooldown}s)")
                    
                    # Return fall detected status
                    detection_info['alarm_active'] = self.audio_manager.alarm_active
                    return "FALL_DETECTED", prob, pose_detected, detection_info
                else:
                    # Fall detected but not enough consecutive frames yet
                    return "FALL_DETECTED", prob, pose_detected, detection_info
            else:
                # No fall detected, reset counters
                if self.consecutive_falls > 0:
                    logger.debug(f"Fall detection reset (prob {prob:.3f} < {self.config.fall_threshold})")
                self.consecutive_falls = 0
                self.current_fall_state = False
                return "NORMAL", 1.0 - prob, pose_detected, detection_info
        else:
            # Still collecting frames for the sequence
            return "COLLECTING", 0.0, pose_detected, detection_info

    def stop_alarm_manual(self):
        self.audio_manager.stop_alarm()
        logger.info("Alarm stopped manually")

    def get_results_summary(self) -> Dict:
        return {'total_falls': len(self.fall_events), 'fall_events': self.fall_events.copy()}

    def cleanup(self):
        try:
            if self.pose:
                self.pose.close()
        except Exception:
            pass
        self.audio_manager.stop_alarm()


# ----------------------------
# Worker thread
# ----------------------------
class VideoWorker(QThread):
    frame_ready = pyqtSignal(object)              # QImage
    status_update = pyqtSignal(str, float, bool)  # status, confidence, pose_detected
    info_update = pyqtSignal(dict)                # detection_info dict
    finished_signal = pyqtSignal(dict)            # summary

    def __init__(self, config: Config, video_path: Any, save_output: bool):
        super().__init__()
        self.config = config
        self.video_path = video_path if (video_path is not None) else 0  # 0 for webcam
        self.save_output = save_output
        self._running = True
        self.detector: Optional[FallDetector] = None
        self._writer = None

    def run(self):
        try:
            self.detector = FallDetector(self.config)
            ok = self.detector.initialize()
            if not ok:
                logger.error("Detector initialization failed inside worker.")
                self.finished_signal.emit({'error': 'Detector initialization failed'})
                return

            cap = cv2.VideoCapture(self.video_path)
            # If webcam, try to set a reasonable resolution
            if isinstance(self.video_path, int) or (isinstance(self.video_path, str) and self.video_path == '0'):
                try:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                except Exception:
                    pass

            if not cap.isOpened():
                logger.error(f"Cannot open video source: {self.video_path}")
                self.finished_signal.emit({'error': 'Cannot open video source'})
                return

            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

            if self.save_output:
                out_path = Path(str(self.video_path)).with_name(f"processed_{Path(str(self.video_path)).name}") if isinstance(self.video_path, str) else Path("processed_output.mp4")
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                try:
                    self._writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
                    logger.info(f"Saving output to {out_path}")
                except Exception as e:
                    logger.warning(f"Could not create writer: {e}")
                    self._writer = None

            frame_count = 0
            start_time = time.time()

            while self._running:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_count += 1
                timestamp = frame_count / fps if fps > 0 else (time.time() - start_time)

                status, confidence, pose_detected, detection_info = self.detector.process_frame(frame, timestamp)

                # create visualization (copied from original)
                vis_frame = self._create_visualization(frame, status, confidence, pose_detected, frame_count, timestamp, detection_info)
                # write if needed
                if self._writer:
                    try:
                        self._writer.write(vis_frame)
                    except Exception:
                        pass

                # convert to QImage
                rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                bytes_per_line = ch * w
                qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
                self.frame_ready.emit(qimg)
                self.status_update.emit(status, confidence, pose_detected)
                self.info_update.emit(detection_info)

                # Cap frame rate a little for UI responsiveness
                time.sleep(0.01)

            # cleanup
            cap.release()
            if self._writer:
                try:
                    self._writer.release()
                except Exception:
                    pass
            summary = self.detector.get_results_summary() if self.detector else {}
            elapsed = time.time() - start_time
            summary.update({'processed_frames': frame_count, 'time_s': elapsed})
            logger.info(f"Worker finished: {summary}")
            self.detector.cleanup()
            self.finished_signal.emit(summary)
        except Exception as e:
            logger.exception(f"Unexpected worker error: {e}")
            self.finished_signal.emit({'error': str(e)})

    def stop(self):
        self._running = False
        # if detector created, stop alarm immediately
        if self.detector:
            try:
                self.detector.stop_alarm_manual()
            except Exception:
                pass

    def stop_alarm(self):
        if self.detector:
            try:
                self.detector.stop_alarm_manual()
            except Exception:
                pass

    def _create_visualization(self, frame, status, confidence, pose_detected, frame_count, timestamp, detection_info):
        vis_frame = frame.copy()
        colors = {'FALL_DETECTED': (0, 0, 255), 'NORMAL': (0, 255, 0), 'COLLECTING': (0, 255, 255)}
        font = cv2.FONT_HERSHEY_DUPLEX
        small_font = cv2.FONT_HERSHEY_SIMPLEX

        status_text = f"{status} ({confidence:.3f})" if confidence > 0 else status
        text_color = colors.get(status, (255, 255, 255))
        text_size = cv2.getTextSize(status_text, font, 0.8, 2)[0]
        text_pos = (vis_frame.shape[1] - text_size[0] - 20, 40)
        cv2.putText(vis_frame, status_text, text_pos, font, 0.8, text_color, 2, cv2.LINE_AA)

        if detection_info.get('consecutive_falls', 0) > 0:
            consecutive_text = f"Consecutive: {detection_info['consecutive_falls']}/{self.config.min_consecutive_falls}"
            consecutive_color = (0, 165, 255) if detection_info['consecutive_falls'] < self.config.min_consecutive_falls else (0, 0, 255)
            cv2.putText(vis_frame, consecutive_text, (vis_frame.shape[1] - 380, 70), small_font, 0.6, consecutive_color, 2)

        if detection_info.get('alarm_active', False):
            flash_intensity = int(abs(np.sin(time.time() * 6)) * 255)
            alarm_color = (flash_intensity, flash_intensity, 255)
            alarm_text = "FALL ALARM!"
            alarm_size = cv2.getTextSize(alarm_text, font, 1.2, 3)[0]
            alarm_pos = (vis_frame.shape[1] // 2 - alarm_size[0] // 2, 100)
            cv2.putText(vis_frame, alarm_text, alarm_pos, font, 1.2, alarm_color, 3, cv2.LINE_AA)
            inst = "Press STOP ALARM in GUI"
            inst_size = cv2.getTextSize(inst, small_font, 0.6, 1)[0]
            inst_pos = (vis_frame.shape[1] // 2 - inst_size[0] // 2, 130)
            cv2.putText(vis_frame, inst, inst_pos, small_font, 0.6, (255, 255, 255), 1)

        if detection_info.get('current_fall_state', False):
            cv2.putText(vis_frame, "FALL STATE: ACTIVE", (20, 100), small_font, 0.7, (0, 0, 255), 2)

        info_text = f"Frame: {frame_count} | Time: {timestamp:.1f}s"
        cv2.putText(vis_frame, info_text, (20, 30), small_font, 0.6, (255, 255, 255), 1)

        if not detection_info.get('sequence_ready', False):
            frames_needed = detection_info.get('frames_needed', 0)
            progress_text = f"Initializing: {self.config.input_timesteps - frames_needed}/{self.config.input_timesteps}"
            cv2.putText(vis_frame, progress_text, (20, 55), small_font, 0.5, (255, 255, 0), 1)

        pose_text = "Pose: Detected" if pose_detected else "Pose: Not Detected"
        pose_color = (0, 255, 0) if pose_detected else (0, 0, 255)
        cv2.putText(vis_frame, pose_text, (20, vis_frame.shape[0] - 45), small_font, 0.6, pose_color, 1)

        accuracy_text = f"Accuracy: {self.config.min_consecutive_falls} frames required"
        cv2.putText(vis_frame, accuracy_text, (20, vis_frame.shape[0] - 20), small_font, 0.5, (200, 200, 200), 1)

        threshold_text = f"Threshold: {self.config.fall_threshold:.2f}"
        th_size = cv2.getTextSize(threshold_text, small_font, 0.5, 1)[0]
        cv2.putText(vis_frame, threshold_text, (vis_frame.shape[1] - th_size[0] - 20, vis_frame.shape[0] - 20), small_font, 0.5, (200, 200, 200), 1)

        return vis_frame


# ----------------------------
# Main Window
# ----------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Modern Fall Detection")
        self.setMinimumSize(1100, 720)
        self.config = Config()
        self.worker: Optional[VideoWorker] = None

        # runtime stats
        self.total_falls = 0
        self.processed_frames = 0
        self.last_status = None

        self._build_ui()
        self._apply_styles()

    def _build_ui(self):
        # --- Header
        header = QLabel("Modern Fall Detection")
        header.setFont(QFont("Poppins", 18) if QFont("Poppins").exactMatch() else QFont("Arial", 18))
        header.setStyleSheet("color: #e6fffa; padding: 8px;")

        # --- Left: Video display (framed)
        self.video_frame = QFrame()
        self.video_frame.setStyleSheet("background: #111; border-radius: 10px; padding: 6px;")
        self.video_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        video_layout = QVBoxLayout()
        self.video_label = QLabel("No video loaded")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)  # Set minimum size for video display
        self.video_label.setStyleSheet("background-color: #000000;")  # Black background for video
        self.video_label.setScaledContents(False)  # Don't scale contents, we'll handle scaling manually
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_label.setStyleSheet("background: transparent; color: #ddd;")
        self.video_label.setFont(QFont("Poppins", 11) if QFont("Poppins").exactMatch() else QFont("Arial", 11))
        video_layout.addWidget(self.video_label)
        self.video_frame.setLayout(video_layout)

        # --- Right: Controls
        self.btn_browse = QPushButton("Browse Video")
        self.btn_browse.clicked.connect(self.browse_video)

        self.model_path_edit = QLineEdit(self.config.model_path)
        self.btn_browse_model = QPushButton("Browse Model")
        self.btn_browse_model.clicked.connect(self.browse_model)

        self.use_webcam_cb = QCheckBox("Use Webcam")
        self.use_webcam_cb.setChecked(False)
        self.use_webcam_cb.toggled.connect(self.on_toggle_webcam)

        # self.test_cam_btn = QPushButton("Test Camera")
        # self.test_cam_btn.clicked.connect(self.test_camera)

        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self.start_processing)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_processing)
        self.stop_btn.setEnabled(False)

        self.stop_alarm_btn = QPushButton("Stop Alarm")
        self.stop_alarm_btn.clicked.connect(self.stop_alarm)
        self.stop_alarm_btn.setEnabled(False)

        self.save_output_cb = QCheckBox("Save Processed Video")
        self.save_output_cb.setChecked(False)

        # Parameters
        params_group = QGroupBox("Parameters")
        form = QFormLayout()
        self.spin_min_frames = QSpinBox()
        self.spin_min_frames.setRange(1, 50)
        self.spin_min_frames.setValue(self.config.min_consecutive_falls)

        self.spin_threshold = QDoubleSpinBox()
        self.spin_threshold.setDecimals(3)
        self.spin_threshold.setRange(0.0, 1.0)
        self.spin_threshold.setSingleStep(0.01)
        self.spin_threshold.setValue(self.config.fall_threshold)

        self.spin_alarm_dur = QDoubleSpinBox()
        self.spin_alarm_dur.setRange(0.5, 30.0)
        self.spin_alarm_dur.setValue(self.config.alarm_duration)

        self.spin_cooldown = QDoubleSpinBox()
        self.spin_cooldown.setRange(0.0, 120.0)
        self.spin_cooldown.setValue(self.config.fall_cooldown)

        form.addRow("Consecutive frames:", self.spin_min_frames)
        form.addRow("Fall threshold:", self.spin_threshold)
        form.addRow("Alarm duration (s):", self.spin_alarm_dur)
        form.addRow("Event cooldown (s):", self.spin_cooldown)
        params_group.setLayout(form)

        # Log / events
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFixedHeight(180)

        # Live small stats
        stats_group = QGroupBox("Live Stats")
        stats_layout = QVBoxLayout()
        self.status_label = QLabel("Status: Idle")
        self.confidence_label = QLabel("Confidence: 0.000")
        self.pose_label = QLabel("Pose: N/A")
        self.total_falls_label = QLabel("Total Falls: 0")
        self.processed_label = QLabel("Processed Frames: 0")
        self.alarm_label = QLabel("Alarm: Off")
        self.alarm_label.setStyleSheet("color: red; font-weight: bold;")
        for w in (self.status_label, self.confidence_label, self.pose_label, self.total_falls_label, self.processed_label, self.alarm_label):
            w.setFont(QFont("Poppins", 10) if QFont("Poppins").exactMatch() else QFont("Arial", 10))
            stats_layout.addWidget(w)
        stats_group.setLayout(stats_layout)

        # Layout assembly (right column)
        right_layout = QVBoxLayout()
        right_layout.addWidget(QLabel("Model path:"))
        row_model = QHBoxLayout()
        row_model.addWidget(self.model_path_edit)
        row_model.addWidget(self.btn_browse_model)
        right_layout.addLayout(row_model)
        right_layout.addSpacing(6)

        row_media = QHBoxLayout()
        row_media.addWidget(self.btn_browse)
        row_media.addWidget(self.use_webcam_cb)
        # row_media.addWidget(self.test_cam_btn)
        right_layout.addLayout(row_media)

        right_layout.addWidget(params_group)
        right_layout.addWidget(self.save_output_cb)

        row_btns = QHBoxLayout()
        row_btns.addWidget(self.start_btn)
        row_btns.addWidget(self.stop_btn)
        row_btns.addWidget(self.stop_alarm_btn)
        right_layout.addLayout(row_btns)

        right_layout.addWidget(stats_group)
        right_layout.addStretch()
        right_layout.addWidget(QLabel("Logs & Events:"))
        right_layout.addWidget(self.log_text)

        # main layout
        main_layout = QHBoxLayout()
        left_col = QVBoxLayout()
        left_col.addWidget(header)
        left_col.addWidget(self.video_frame, 1)
        main_layout.addLayout(left_col, 3)

        right_widget = QWidget()
        right_widget.setLayout(right_layout)
        main_layout.addWidget(right_widget, 2)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

    def _apply_styles(self):
        # modern dark theme
        self.setStyleSheet("""
            QMainWindow { background: qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:0, stop:0 #0f1720, stop:1 #071024); }
            QLabel { color: #e6eef8; }
            QPushButton { background: qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:0, stop:0 #2de0c6, stop:1 #2ab98e); padding: 8px; border-radius: 8px; color: #012; }
            QPushButton:disabled { background: #2b2b2b; color: #777; }
            QGroupBox { color: #dbeafe; border: 1px solid #21303a; border-radius: 8px; padding: 8px; }
            QTextEdit { background: #051018; color: #dfeef2; border: 1px solid #123; }
            QLineEdit { background: rgba(255,255,255,0.03); color: #e6eef8; border: 1px solid rgba(255,255,255,0.04); padding: 6px; border-radius: 6px; }
            QCheckBox { color: #dbeafe; }
        """)

    def browse_video(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select video file", str(Path.cwd()), "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)")
        if p:
            self.use_webcam_cb.setChecked(False)
            self.video_path = p
            self.log(f"Selected video: {p}")
            # show placeholder frame
            self.video_label.setText(Path(p).name)

    def browse_model(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select TFLite model", str(Path.cwd()), "TFLite Files (*.tflite);;All Files (*)")
        if p:
            self.model_path_edit.setText(p)
            self.log(f"Selected model: {p}")

    def on_toggle_webcam(self, checked: bool):
        if checked:
            # disable browsing
            try:
                self.video_path = 0
            except Exception:
                self.video_path = 0
            self.btn_browse.setEnabled(False)
            self.log("Webcam selected")
            self.video_label.setText("Webcam: Ready")
        else:
            self.video_path = None
            self.btn_browse.setEnabled(True)
            self.video_label.setText("No video loaded")

    def test_camera(self):
        # quick test that camera is available
        idx = 0
        cap = cv2.VideoCapture(idx)
        ok = cap.isOpened()
        if ok:
            ret, frame = cap.read()
            ok = ret and frame is not None
        cap.release()
        if ok:
            QMessageBox.information(self, "Camera test", "Camera OK (device 0).")
            self.log("Camera test OK")
        else:
            QMessageBox.warning(self, "Camera test", "Could not open camera (device 0).")
            self.log("Camera test failed")

    def start_processing(self):
        # read config
        model_path = Path(self.model_path_edit.text().strip() or self.config.model_path)
        if not model_path.exists():
            QMessageBox.warning(self, "Model missing", f"Model not found: {model_path}")
            return
        # video path
        if getattr(self, 'use_webcam_cb', None) and self.use_webcam_cb.isChecked():
            video_path = 0
        else:
            video_path = getattr(self, 'video_path', None)

        if not video_path and video_path != 0:
            # allow webcam
            res = QMessageBox.question(self, "No video", "No video file selected. Use webcam instead?", QMessageBox.Yes | QMessageBox.No)
            if res == QMessageBox.Yes:
                video_path = 0
            else:
                return

        # apply UI params to config
        self.config.model_path = str(model_path)
        self.config.min_consecutive_falls = int(self.spin_min_frames.value())
        self.config.fall_threshold = float(self.spin_threshold.value())
        self.config.alarm_duration = float(self.spin_alarm_dur.value())
        self.config.fall_cooldown = float(self.spin_cooldown.value())

        # disable UI
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.btn_browse.setEnabled(False)
        self.btn_browse_model.setEnabled(False)
        self.stop_alarm_btn.setEnabled(True)
        self.use_webcam_cb.setEnabled(False)
        # self.test_cam_btn.setEnabled(False)

        self.log("Starting worker...")
        self.worker = VideoWorker(self.config, video_path, save_output=self.save_output_cb.isChecked())
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.status_update.connect(self.on_status)
        self.worker.info_update.connect(self.on_info)
        self.worker.finished_signal.connect(self.on_finished)
        self.worker.start()

    def stop_processing(self):
        if self.worker:
            self.worker.stop()
            # wait up to a short time
            self.worker.wait(2000)
            self.worker = None
        self.log("Processing stopped by user.")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.btn_browse.setEnabled(True)
        self.btn_browse_model.setEnabled(True)
        self.stop_alarm_btn.setEnabled(False)
        self.use_webcam_cb.setEnabled(True)
        # self.test_cam_btn.setEnabled(True)

    def stop_alarm(self):
        if self.worker:
            self.worker.stop_alarm()
            self.log("Stop alarm requested.")
        else:
            self.log("No active worker to stop alarm for.")

    def on_frame(self, qimg):
        try:
            # Make sure we have a valid image
            if qimg.isNull():
                logger.warning("Received null image in on_frame")
                return
                
            # Convert QImage to QPixmap
            try:
                pix = QPixmap.fromImage(qimg)
                if pix.isNull():
                    logger.warning("Failed to convert QImage to QPixmap")
                    return
                    
                # Get the video label size
                label_size = self.video_label.size()
                if label_size.width() <= 0 or label_size.height() <= 0:
                    logger.warning(f"Invalid label size: {label_size}")
                    return
                
                # Scale the pixmap to fit the label while maintaining aspect ratio
                scaled = pix.scaled(
                    label_size, 
                    Qt.KeepAspectRatio, 
                    Qt.SmoothTransformation
                )
                
                # Update the label with the scaled pixmap
                self.video_label.setPixmap(scaled)
                
            except Exception as e:
                logger.error(f"Error processing frame: {str(e)}", exc_info=True)
                
        except Exception as e:
            logger.error(f"Unexpected error in on_frame: {str(e)}", exc_info=True)

    def on_status(self, status, confidence, pose_detected):
        self.last_status = status
        self.status_label.setText(f"Status: {status}")
        self.confidence_label.setText(f"Confidence: {confidence:.3f}")
        self.pose_label.setText(f"Pose: {'Detected' if pose_detected else 'Not detected'}")
        self.processed_label.setText(f"Processed Frames: {self.processed_frames}")
        self.total_falls_label.setText(f"Total Falls: {self.total_falls}")
        
        # Update alarm status with color coding
        if status == 'FALL_DETECTED':
            self.alarm_label.setText("ALARM: ON")
            self.alarm_label.setStyleSheet("color: red; font-weight: bold; font-size: 14px;")
            self.alarm_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        else:
            self.alarm_label.setText("Alarm: Off")
            self.alarm_label.setStyleSheet("color: green; font-weight: normal;")
            self.alarm_label.setAlignment(Qt.AlignmentFlag.AlignLeft)

    def on_info(self, info):
        # update small info widgets
        self.processed_frames += 1
        self.processed_label.setText(f"Processed Frames: {self.processed_frames}")
        cf = info.get('consecutive_falls', 0)
        
        # Update alarm status with consistent styling
        if info.get('alarm_active', False):
            self.alarm_label.setText("ALARM: ON")
            self.alarm_label.setStyleSheet("color: red; font-weight: bold; font-size: 14px;")
            self.alarm_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.stop_alarm_btn.setEnabled(True)
        else:
            self.alarm_label.setText("Alarm: Off")
            self.alarm_label.setStyleSheet("color: green; font-weight: normal;")
            self.alarm_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
            self.stop_alarm_btn.setEnabled(False)

        # maintain total falls by watching consecutive_falls crossing threshold
        if info.get('current_fall_state', False) and cf >= self.config.min_consecutive_falls:
            # count this as a detected fall if not same status as last logged
            # increment only when detector logs later in finished - but give immediate feedback
            self.total_falls += 0  # placeholder: final tally is provided in summary
        # show detection info in logs briefly
        self.log(f"Info: {info}", transient=True)

    def on_finished(self, summary):
        if 'error' in summary:
            self.log(f"Worker error: {summary.get('error')}")
            QMessageBox.critical(self, "Processing error", summary.get('error'))
        else:
            total = summary.get('total_falls', 0)
            processed = summary.get('processed_frames', 0)
            self.log(f"Finished. Summary: processed_frames={processed}, total_falls={total}")
            self.total_falls_label.setText(f"Total Falls: {total}")
            # show events
            events = summary.get('fall_events', [])
            if events:
                self.log("Detected events:")
                for e in events:
                    self.log(f"  - {e}")
        # re-enable UI
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.btn_browse.setEnabled(True)
        self.btn_browse_model.setEnabled(True)
        self.stop_alarm_btn.setEnabled(False)
        self.use_webcam_cb.setEnabled(True)
        # self.test_cam_btn.setEnabled(True)
        self.worker = None
        # reset processed counter
        self.processed_frames = 0

    def log(self, text: str, transient: bool = False):
        ts = time.strftime("%H:%M:%S")
        self.log_text.append(f"[{ts}] {text}")
        logger.info(text)


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
