import cv2
import numpy as np

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

class ObjectDetector:
    def __init__(self, model_version='yolov8n.pt'):
        if HAS_YOLO:
            self.model = YOLO(model_version)
        else:
            raise ImportError("Ultralytics YOLOv8 library not installed.")

    def detect(self, frame, depth_map):
        results_info = []
        # Inference lock
        results = self.model(frame, verbose=False)
        h_depth, w_depth = depth_map.shape
        
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf < 0.4:
                    continue
                    
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                cls_name = r.names[cls_id]
                
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                
                # Extract the full bounding box region dynamically handling margin cutoffs
                x1_c, x2_c = max(0, x1), min(w_depth, x2)
                y1_c, y2_c = max(0, y1), min(h_depth, y2)
                
                if x2_c > x1_c and y2_c > y1_c:
                    # Target the physical center 50% of the bounding box to avoid extracting background wall depths!
                    w_box = x2_c - x1_c
                    h_box = y2_c - y1_c
                    x1_inner = x1_c + int(w_box * 0.25)
                    x2_inner = x2_c - int(w_box * 0.25)
                    y1_inner = y1_c + int(h_box * 0.25)
                    y2_inner = y2_c - int(h_box * 0.25)
                    
                    depth_region = depth_map[y1_inner:y2_inner, x1_inner:x2_inner]
                    
                    # Discard zero and our 50.0m infinity cutoff strictly
                    valid_mask = (depth_region > 0.1) & (depth_region < 49.0)
                    valid_depths = depth_region[valid_mask]
                    
                    if len(valid_depths) > 0:
                        distance = float(np.median(valid_depths))
                    else:
                        distance = 50.0
                else:
                    distance = 50.0

                results_info.append({
                    'class': cls_name,
                    'bbox': (x1, y1, x2, y2),
                    'center': (cx, cy),
                    'distance': distance,
                    'conf': conf
                })
                
        return results_info
