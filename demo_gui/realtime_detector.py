"""
YOLOv8 Real-time Detection GUI for Egyptian Pound Bills
Detects: 5Egp, 10Egp, 20Egp, 50Egp, 100Egp, 200Egp
"""

# Compatibility fix for models trained with older ultralytics versions
import sys
import types
from pathlib import WindowsPath, PosixPath, Path

# Create fake pathlib._local module if it doesn't exist
if 'pathlib._local' not in sys.modules:
    fake_module = types.ModuleType('pathlib._local')
    fake_module.WindowsPath = WindowsPath
    fake_module.PosixPath = PosixPath
    fake_module.Path = Path
    sys.modules['pathlib._local'] = fake_module

import cv2
import time
import numpy as np
from ultralytics import YOLO

# Class names for Egyptian pound bills
CLASS_NAMES = ["5Egp", "10Egp", "20Egp", "50Egp", "100Egp", "200Egp"]

# Color palette for different denominations (BGR format)
COLORS = {
    "5Egp": (0, 255, 0),      # Green
    "10Egp": (255, 0, 0),     # Blue
    "20Egp": (0, 165, 255),   # Orange
    "50Egp": (0, 255, 255),   # Yellow
    "100Egp": (255, 0, 255),  # Magenta
    "200Egp": (0, 0, 255),    # Red
}


class RealtimeDetector:
    def __init__(self, model_path="best.pt", camera_index=0):
        """
        Initialize the real-time detector
        
        Args:
            model_path (str): Path to the trained YOLOv8 model
            camera_index (int): Webcam index (default: 0)
        """
        print("Loading YOLOv8 model...")
        self.model = YOLO(model_path)
        self.cap = cv2.VideoCapture(camera_index)
        
        # Check if camera opened successfully
        if not self.cap.isOpened():
            raise Exception("Error: Could not open webcam")
        
        # Set camera properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # FPS calculation
        self.prev_frame_time = 0
        self.new_frame_time = 0
        
        # Pause state
        self.paused = False
        self.last_frame = None
        
        print("Camera initialized successfully!")
        print("\nControls:")
        print("  - Press 'q' to quit")
        print("  - Press 's' to save screenshot")
        print("  - Press SPACE to pause/resume")
    
    def calculate_fps(self):
        """Calculate and return current FPS"""
        self.new_frame_time = time.time()
        fps = 1 / (self.new_frame_time - self.prev_frame_time)
        self.prev_frame_time = self.new_frame_time
        return fps
    
    def draw_detections(self, frame, results):
        """
        Draw bounding boxes and labels on the frame
        
        Args:
            frame: OpenCV frame
            results: YOLOv8 detection results
        
        Returns:
            Annotated frame with detections
        """
        detection_count = 0
        
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Get confidence and class
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                
                # Get class name
                if class_id < len(CLASS_NAMES):
                    class_name = CLASS_NAMES[class_id]
                else:
                    class_name = f"Class {class_id}"
                
                # Get color for this class
                color = COLORS.get(class_name, (255, 255, 255))
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Prepare label text
                label = f"{class_name}: {confidence:.2f}"
                
                # Calculate label background size
                (label_width, label_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )
                
                # Draw label background
                cv2.rectangle(
                    frame,
                    (x1, y1 - label_height - 10),
                    (x1 + label_width, y1),
                    color,
                    -1
                )
                
                # Draw label text
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )
                
                detection_count += 1
        
        return frame, detection_count
    
    def draw_info_overlay(self, frame, fps, detection_count):
        """
        Draw information overlay on the frame
        
        Args:
            frame: OpenCV frame
            fps: Current FPS
            detection_count: Number of detections in current frame
        """
        # Create semi-transparent overlay for info panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 110), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw FPS
        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        # Draw detection count
        cv2.putText(
            frame,
            f"Detections: {detection_count}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )
        
        # Draw status
        status = "PAUSED" if self.paused else "LIVE"
        color = (0, 165, 255) if self.paused else (0, 255, 0)
        cv2.putText(
            frame,
            f"Status: {status}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )
        
        return frame
    
    def run(self):
        """Main loop for real-time detection"""
        screenshot_count = 0
        
        try:
            while True:
                # Read frame from webcam
                if not self.paused:
                    ret, frame = self.cap.read()
                    
                    if not ret:
                        print("Error: Failed to capture frame")
                        break
                    
                    self.last_frame = frame.copy()
                else:
                    # Use last frame when paused
                    frame = self.last_frame.copy() if self.last_frame is not None else np.zeros((480, 640, 3), dtype=np.uint8)
                
                # Calculate FPS
                fps = self.calculate_fps()
                
                # Run YOLOv8 inference (only when not paused)
                detection_count = 0
                if not self.paused:
                    results = self.model(frame, verbose=False)
                    frame, detection_count = self.draw_detections(frame, results)
                
                # Draw info overlay
                frame = self.draw_info_overlay(frame, fps, detection_count)
                
                # Display the frame
                cv2.imshow("YOLOv8 Egyptian Pound Detector", frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\nQuitting...")
                    break
                elif key == ord('s'):
                    screenshot_count += 1
                    filename = f"screenshot_{screenshot_count}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"Screenshot saved: {filename}")
                elif key == ord(' '):
                    self.paused = not self.paused
                    print(f"{'Paused' if self.paused else 'Resumed'}")
        
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            # Clean up
            self.cap.release()
            cv2.destroyAllWindows()
            print("Camera released and windows closed")


def main():
    """Main function to run the detector"""
    print("=" * 50)
    print("YOLOv8 Egyptian Pound Bill Detector")
    print("=" * 50)
    
    try:
        detector = RealtimeDetector(model_path="best.pt", camera_index=0)
        detector.run()
    except Exception as e:
        print(f"Error: {e}")
        print("\nMake sure:")
        print("  1. Your webcam is connected and working")
        print("  2. The 'best.pt' model file exists in the current directory")
        print("  3. All required packages are installed (run: pip install -r requirements.txt)")


if __name__ == "__main__":
    main()

