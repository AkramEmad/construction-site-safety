import cv2
import json
from datetime import datetime
from ultralytics import YOLO
import os
import time
from collections import Counter
from pathlib import Path

# Matplotlib setup (headless + writable cache)
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.path.dirname(__file__), ".matplotlib_cache"),
)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# PPE Class Map
PPE_CLASS_MAP = {
    0: 'Hardhat',
    1: 'Mask',
    2: 'NO-Hardhat',
    3: 'NO-Mask',
    4: 'NO-Safety Vest',
    5: 'Person',
    6: 'Safety Cone',
    7: 'Safety Vest',
    8: 'machinery',
    9: 'vehicle'
}

# PPE classes (positive)
PPE_CLASSES = [0, 1, 7]  # Hardhat, Mask, Safety Vest
# Violation classes (negative)
VIOLATION_CLASSES = [2, 3, 4]  # NO-Hardhat, NO-Mask, NO-Safety Vest
PERSON_CLASS = 5

class PPEDetector:
    def __init__(self, model_path='best.pt', output_json='ppe_detections.json', detection_interval=5):
        """
        Initialize the PPE Detection system.
        
        Args:
            model_path: Path to the YOLO model file
            output_json: Path to the output JSON file
            detection_interval: Time interval in seconds between detections (default: 5)
        """
        self.model = YOLO(model_path)
        self.output_json = output_json
        self.detections_history = []
        self.detection_interval = detection_interval  # seconds between detections
        self.last_detection_time = 0  # Track last detection save time
        
        # Initialize JSON file if it doesn't exist
        if not os.path.exists(self.output_json):
            with open(self.output_json, 'w') as f:
                json.dump([], f)
    
    def load_existing_detections(self):
        """Load existing detections from JSON file."""
        try:
            with open(self.output_json, 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return []
    
    def save_detection(self, detection_data):
        """Save detection data to JSON file."""
        existing_data = self.load_existing_detections()
        existing_data.append(detection_data)
        
        with open(self.output_json, 'w') as f:
            json.dump(existing_data, f, indent=2)
    
    def detect_ppe_for_person(self, person_box, all_detections):
        """
        Detect PPE items associated with a person based on proximity.
        
        Args:
            person_box: Bounding box of the person [x1, y1, x2, y2]
            all_detections: All detections in the frame
        
        Returns:
            Dictionary with PPE status
        """
        person_center_x = (person_box[0] + person_box[2]) / 2
        person_center_y = (person_box[1] + person_box[3]) / 2
        person_width = person_box[2] - person_box[0]
        person_height = person_box[3] - person_box[1]
        
        # Define search area around person (within person's bounding box + margin)
        margin = 0.3
        search_x1 = person_box[0] - person_width * margin
        search_y1 = person_box[1] - person_height * margin
        search_x2 = person_box[2] + person_width * margin
        search_y2 = person_box[3] + person_height * margin
        
        ppe_status = {
            'Hardhat': False,
            'Mask': False,
            'Safety Vest': False,
            'NO-Hardhat': False,
            'NO-Mask': False,
            'NO-Safety Vest': False
        }
        
        # Check all detections for PPE items near the person
        for det in all_detections:
            class_id = int(det['class_id'])
            bbox = det['bbox']
            
            # Check if detection is within search area
            det_center_x = (bbox[0] + bbox[2]) / 2
            det_center_y = (bbox[1] + bbox[3]) / 2
            
            if (search_x1 <= det_center_x <= search_x2 and 
                search_y1 <= det_center_y <= search_y2):
                
                if class_id == 0:  # Hardhat
                    ppe_status['Hardhat'] = True
                elif class_id == 1:  # Mask
                    ppe_status['Mask'] = True
                elif class_id == 2:  # NO-Hardhat
                    ppe_status['NO-Hardhat'] = True
                elif class_id == 3:  # NO-Mask
                    ppe_status['NO-Mask'] = True
                elif class_id == 4:  # NO-Safety Vest
                    ppe_status['NO-Safety Vest'] = True
                elif class_id == 7:  # Safety Vest
                    ppe_status['Safety Vest'] = True
        
        return ppe_status
    
    def process_frame(self, frame):
        """
        Process a single frame and detect persons with their PPE.
        
        Args:
            frame: Input frame from camera
        
        Returns:
            Processed frame with annotations
        """
        # Run inference
        results = self.model(frame, verbose=False)
        
        # Extract detections
        all_detections = []
        persons = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                bbox = box.xyxy[0].cpu().numpy().tolist()  # [x1, y1, x2, y2]
                
                detection = {
                    'class_id': class_id,
                    'class_name': PPE_CLASS_MAP[class_id],
                    'confidence': confidence,
                    'bbox': bbox
                }
                all_detections.append(detection)
                
                # Store person detections separately
                if class_id == PERSON_CLASS:
                    persons.append({
                        'bbox': bbox,
                        'confidence': confidence
                    })
        
        # Process each detected person (only save if interval has passed)
        current_time = time.time()
        should_save = (current_time - self.last_detection_time) >= self.detection_interval
        
        for person in persons:
            ppe_status = self.detect_ppe_for_person(person['bbox'], all_detections)
            
            # Create detection record
            detection_record = {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'person': {
                    'bbox': person['bbox'],
                    'confidence': person['confidence']
                },
                'ppe_status': ppe_status,
                'compliance': {
                    'has_hardhat': ppe_status['Hardhat'] and not ppe_status['NO-Hardhat'],
                    'has_mask': ppe_status['Mask'] and not ppe_status['NO-Mask'],
                    'has_safety_vest': ppe_status['Safety Vest'] and not ppe_status['NO-Safety Vest'],
                    'is_compliant': (ppe_status['Hardhat'] and not ppe_status['NO-Hardhat'] and
                                   ppe_status['Mask'] and not ppe_status['NO-Mask'] and
                                   ppe_status['Safety Vest'] and not ppe_status['NO-Safety Vest'])
                }
            }
            
            # Save to JSON only if interval has passed
            if should_save:
                self.save_detection(detection_record)
                self.last_detection_time = current_time
                print(f"Detection saved: Person detected at {detection_record['timestamp']}")
                print(f"  Compliance: {detection_record['compliance']['is_compliant']}")
                print(f"  Hardhat: {detection_record['compliance']['has_hardhat']}, "
                      f"Mask: {detection_record['compliance']['has_mask']}, "
                      f"Vest: {detection_record['compliance']['has_safety_vest']}")
        
        # Draw annotations on frame
        annotated_frame = frame.copy()
        for det in all_detections:
            x1, y1, x2, y2 = [int(coord) for coord in det['bbox']]
            class_name = det['class_name']
            confidence = det['confidence']
            
            # Color coding
            if det['class_id'] == PERSON_CLASS:
                color = (0, 255, 0)  # Green for person
            elif det['class_id'] in PPE_CLASSES:
                color = (0, 255, 255)  # Yellow for PPE
            elif det['class_id'] in VIOLATION_CLASSES:
                color = (0, 0, 255)  # Red for violations
            else:
                color = (255, 255, 255)  # White for others
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name} {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(annotated_frame, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return annotated_frame

    def generate_plots(self):
        """Generate analysis plots from the saved detections JSON."""
        data = self.load_existing_detections()
        if not data:
            print("No detection data available to plot.")
            return

        output_prefix = Path(self.output_json).stem

        # Compliance summary
        compliant = sum(1 for d in data if d["compliance"]["is_compliant"])
        non_compliant = len(data) - compliant
        plt.figure(figsize=(5, 5))
        plt.pie(
            [compliant, non_compliant],
            labels=["Compliant", "Non-Compliant"],
            autopct="%1.1f%%",
            colors=["green", "red"],
        )
        plt.title("PPE Compliance Ratio")
        plt.savefig(f"{output_prefix}_compliance_ratio.png", bbox_inches="tight")
        plt.close()

        # Violation types
        violations = Counter()
        for d in data:
            ppe = d["ppe_status"]
            if ppe["NO-Hardhat"]:
                violations["No Hardhat"] += 1
            if ppe["NO-Mask"]:
                violations["No Mask"] += 1
            if ppe["NO-Safety Vest"]:
                violations["No Safety Vest"] += 1
        plt.figure(figsize=(6, 4))
        plt.bar(violations.keys(), violations.values(), color="red")
        plt.title("PPE Violation Types")
        plt.ylabel("Count")
        plt.xlabel("Violation Type")
        plt.savefig(f"{output_prefix}_violation_types.png", bbox_inches="tight")
        plt.close()

        # PPE availability
        ppe_counter = Counter()
        for d in data:
            if d["ppe_status"]["Hardhat"]:
                ppe_counter["Hardhat"] += 1
            if d["ppe_status"]["Mask"]:
                ppe_counter["Mask"] += 1
            if d["ppe_status"]["Safety Vest"]:
                ppe_counter["Safety Vest"] += 1
        plt.figure(figsize=(6, 4))
        plt.bar(ppe_counter.keys(), ppe_counter.values(), color="orange")
        plt.title("Detected PPE Items")
        plt.ylabel("Count")
        plt.xlabel("PPE Type")
        plt.savefig(f"{output_prefix}_items_detected.png", bbox_inches="tight")
        plt.close()

        # Detections over time
        try:
            times = [
                datetime.strptime(d["timestamp"], "%Y-%m-%d %H:%M:%S") for d in data
            ]
            times.sort()
            plt.figure(figsize=(7, 4))
            plt.plot(times, range(1, len(times) + 1), marker="o")
            plt.title("Persons Detected Over Time")
            plt.xlabel("Time")
            plt.ylabel("Cumulative Detections")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(f"{output_prefix}_detections_over_time.png", bbox_inches="tight")
            plt.close()
        except Exception as exc:  # pragma: no cover - best-effort logging
            print(f"Could not generate time plot: {exc}")

        print("Plots saved with prefix:", output_prefix)
    
    def run(self, camera_index=0):
        """
        Run the PPE detection system with camera input.
        
        Args:
            camera_index: Index of the camera (default: 0)
        """
        # Initialize camera
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_index}")
            return
        
        print("PPE Detection System Started")
        print(f"Detection interval: {self.detection_interval} seconds")
        print("Press 'q' to quit")
        print(f"Results will be saved to: {self.output_json}")
        
        # Initialize last detection time
        self.last_detection_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame from camera")
                    break
                
                # Process frame
                annotated_frame = self.process_frame(frame)
                
                # Display frame
                cv2.imshow('PPE Detection', annotated_frame)
                
                # Exit on 'q' key press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        except KeyboardInterrupt:
            print("\nStopping detection system...")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print(f"Detection complete. Results saved to {self.output_json}")
            self.generate_plots()


if __name__ == "__main__":
    # Initialize and run the detector
    detector = PPEDetector(model_path='best.pt', output_json='ppe_detections.json')
    detector.run(camera_index=0)

