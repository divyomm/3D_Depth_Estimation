import cv2
import numpy as np
import time
import math

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False
    print("WARNING: ultralytics (YOLOv8) is not installed.")
    print("Please install it using: pip install ultralytics")

class Stage1_FrameAcquisition:
    # Legacy manual loading (Unchanged)
    pass


class Stage2_3_DepthEstimator:
    # PROBLEM 1 REVISITED: Scaled Focal Length Match
    # If the image is resized down to 800px, the internal focal length equation MUST also instantly scale down!
    def __init__(self, baseline=0.54, original_focal_length=721, original_width=1242, target_width=800):
        self.B = baseline
        self.f = original_focal_length * (target_width / original_width)
        
        # StereoSGBM specific configuration tuned for highway data
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=128,
            blockSize=5,
            P1=8*3*5**2,
            P2=32*3*5**2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

    def compute(self, imgL, imgR):
        grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)
        
        grayL = cv2.GaussianBlur(grayL, (5, 5), 0)
        grayR = cv2.GaussianBlur(grayR, (5, 5), 0)

        disparity_raw = self.stereo.compute(grayL, grayR)
        disparity_filtered = cv2.medianBlur(disparity_raw, 5)

        valid_disp = np.maximum(disparity_filtered, 0)
        disp_vis = cv2.normalize(valid_disp, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        # Compute accurate distance in meters
        disp_actual = disparity_filtered.astype(np.float32) / 16.0
        disp_actual[disp_actual <= 0] = 0.1  # Div/0 safety
        
        depth_map = (self.f * self.B) / disp_actual
        depth_map = np.clip(depth_map, 0, 80) # Bound to KITTI range limits

        return disp_vis, depth_map


class Stage4_5_ObjectDetector:
    def __init__(self):
        if HAS_YOLO:
            self.model = YOLO('yolov8n.pt') 
        else:
            self.model = None

    def detect_and_estimate_distance(self, frame, depth_map):
        results_info = []
        if not self.model: return results_info

        results = self.model(frame, verbose=False)
        h_depth, w_depth = depth_map.shape
        
        for r in results:
            for box in r.boxes:
                # Discard low-confidence ghosts aggressively for clean presentation
                conf = float(box.conf[0])
                if conf < 0.35:
                    continue
                    
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                cls_name = r.names[cls_id]
                
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                
                # Use strict median slicing ensuring perfect scale boundary bindings
                x1_c, x2_c = max(0, x1), min(w_depth, x2)
                y1_c, y2_c = max(0, y1), min(h_depth, y2)
                
                if x2_c > x1_c and y2_c > y1_c:
                    depth_region = depth_map[y1_c:y2_c, x1_c:x2_c]
                    distance = float(np.median(depth_region))
                else:
                    distance = 80.0

                results_info.append({
                    'class': cls_name,
                    'bbox': (x1, y1, x2, y2),
                    'center': (cx, cy),
                    'distance': distance,
                    'conf': conf
                })
        return results_info


class Stage7_MotionDetector:
    def __init__(self, threshold=25, min_area=500):
        self.prev_gray = None
        self.threshold = threshold
        self.min_area = min_area

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        motion_boxes = []
        if self.prev_gray is not None:
            frame_diff = cv2.absdiff(self.prev_gray, gray)
            _, thresh = cv2.threshold(frame_diff, self.threshold, 255, cv2.THRESH_BINARY)
            thresh = cv2.dilate(thresh, None, iterations=2)
            
            contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) > self.min_area:
                    x, y, w, h = cv2.boundingRect(contour)
                    motion_boxes.append((x, y, x+w, y+h))
                    
        self.prev_gray = gray
        return motion_boxes


class Stage8_VelocityEstimator:
    def __init__(self):
        self.tracked_objects = {}  
        self.next_id = 1

    def update(self, detected_objects_info, current_time):
        updated_objects = []
        for obj in detected_objects_info:
            cx, cy = obj['center']
            cz = obj['distance']
            
            matched_id = None
            min_dist = float('inf')
            
            for obj_id, data in self.tracked_objects.items():
                px, py = data['center']
                dist_2d = math.hypot(cx - px, cy - py)
                # Link object in memory if within pixel radius and matching structure
                if dist_2d < 60 and data['class'] == obj['class']:
                    if dist_2d < min_dist:
                        min_dist = dist_2d
                        matched_id = obj_id
                        
            velocity = 0.0
            if matched_id is not None:
                prev_data = self.tracked_objects[matched_id]
                dt = current_time - prev_data['time']
                dz = cz - prev_data['distance']
                
                # Prevent erratic jumps instantly
                if dt > 0 and abs(dz) < 10: 
                    # Soft filter for tracking volatility
                    raw_vel = dz / dt
                    velocity = (prev_data.get('velocity', 0) * 0.5) + (raw_vel * 0.5)
                else:
                    velocity = prev_data.get('velocity', 0)
                    
                self.tracked_objects[matched_id] = {
                    'class': obj['class'], 'center': (cx, cy), 
                    'distance': cz, 'time': current_time, 'velocity': velocity, 'conf': obj['conf']
                }
                obj['velocity'] = velocity
            else:
                self.tracked_objects[self.next_id] = {
                    'class': obj['class'], 'center': (cx, cy), 
                    'distance': cz, 'time': current_time, 'velocity': 0.0, 'conf': obj['conf']
                }
                obj['velocity'] = 0.0
                self.next_id += 1
                
            updated_objects.append(obj)
            
        return updated_objects


class Stage6_9_UI:
    @staticmethod
    def draw_overlays(frame, objects_info, motion_boxes):
        out_frame = frame.copy()
            
        for obj in objects_info:
            x1, y1, x2, y2 = obj['bbox']
            cls = obj['class']
            conf = obj['conf']
            dist = obj['distance']
            
            if dist >= 75.0:
                dist_str = "> 75m"
            else:
                dist_str = f"{dist:.1f}m"
                
            label = f"{cls.capitalize()} {dist_str}"
            
            # Clean Bounding Box
            cv2.rectangle(out_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw strong solid-black background for readable typography against bright skies
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(out_frame, (x1, max(0, y1 - 25)), (x1 + tw + 10, y1), (0, 0, 0), -1)
            cv2.putText(out_frame, label, (x1 + 5, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Simple red tracking dot (removing redundant floating texts)
            cx, cy = obj['center']
            cv2.circle(out_frame, (cx, cy), 4, (0, 0, 255), -1)
            
        return out_frame

    @staticmethod
    def create_sidebar(objects_info, fps, frame_count):
        # Premium dark grey matrix
        sidebar = np.zeros((300, 900, 3), dtype=np.uint8)
        sidebar[:] = (25, 25, 28) 
        
        cv2.putText(sidebar, "LIVE SYSTEM METRICS", (40, 50), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)
        metrics_str = f"Frame: {frame_count}    |    FPS: {fps:.1f}    |    Active Objects: {len(objects_info)}"
        cv2.putText(sidebar, metrics_str, (40, 95), cv2.FONT_HERSHEY_DUPLEX, 0.7, (200, 200, 200), 1)
        
        # Clean typography (removed F_LOW bug)
        cv2.putText(sidebar, "TRACKING DATABASE", (40, 160), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)
        cv2.line(sidebar, (40, 180), (810, 180), (80, 80, 80), 1)
        
        y_pos = 220
        # Limit rows safely
        for i, obj in enumerate(objects_info):
            if i >= 3: 
                cv2.putText(sidebar, f"... and {len(objects_info)-3} more tracking hidden", (40, y_pos), cv2.FONT_HERSHEY_DUPLEX, 0.6, (140, 140, 140), 1)
                break 
                
            dist = obj['distance']
            if dist >= 75.0:
                dist_txt = "> 75m"
            else:
                dist_txt = f"{dist:.1f} m"
                
            vel = obj.get('velocity', 0.0)
            
            line_str = f"[*]  {obj['class'].upper():<10} Depth: {dist_txt:<8} Speed: {vel:+.1f} m/s"
            cv2.putText(sidebar, line_str, (40, y_pos), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 120), 1)
            y_pos += 35
                
        return sidebar

    @staticmethod
    def master_layout(overlay_frame, disp_vis, depth_map, sidebar):
        # Finely tune internal matrix components
        main_w, main_h = 840, 280
        
        frame_rs = cv2.resize(overlay_frame, (main_w, main_h))
        
        disp_bgr = cv2.cvtColor(disp_vis, cv2.COLOR_GRAY2BGR)
        disp_rs = cv2.resize(disp_bgr, (main_w, main_h))
        
        norm_depth = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        depth_bgr = cv2.applyColorMap(norm_depth, cv2.COLORMAP_PLASMA)
        depth_rs = cv2.resize(depth_bgr, (main_w, main_h))
        
        # Base 1920x1080 Full HD Render Canvas (Deep Charcoal)
        canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
        canvas[:] = (15, 15, 18) 
        
        cv2.putText(canvas, "INTELLIGENT STEREO VISION LAB DASHBOARD", (60, 70), cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255), 2)
        cv2.line(canvas, (60, 100), (1860, 100), (80, 80, 80), 2)
        
        # EXTRACTED CLEAN TITLES: Rendered elegantly above the panels instead of crushing into the footage
        cv2.putText(canvas, "YOLOv8 Deep Tracking View", (60, 150), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 220, 255), 1)
        cv2.putText(canvas, "Depth Tensor (Plasma)", (60 + main_w + 50, 150), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 220, 255), 1)
        cv2.putText(canvas, "Disparity Vector Field (SGBM)", (60, 150 + main_h + 80), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 220, 255), 1)
        
        # Mathematical Placement
        row1_y = 170
        row2_y = 170 + main_h + 80
        col1_x = 60
        col2_x = 60 + main_w + 50
        
        canvas[row1_y:row1_y+main_h, col1_x:col1_x+main_w] = frame_rs
        canvas[row1_y:row1_y+main_h, col2_x:col2_x+main_w] = depth_rs
        canvas[row2_y:row2_y+main_h, col1_x:col1_x+main_w] = disp_rs
        
        # Cleanly pad the Sidebar so it perfectly forms a box matching the left panels
        sidebar_frame = np.zeros((main_h, main_w, 3), dtype=np.uint8)
        sidebar_frame[:] = (25, 25, 28)
        h_s, w_s = sidebar.shape[:2]
        sidebar_frame[:min(main_h, h_s), :min(main_w, w_s)] = sidebar[:min(main_h, h_s), :min(main_w, w_s)]
        
        canvas[row2_y:row2_y+main_h, col2_x:col2_x+main_w] = sidebar_frame
        
        return canvas


def main():
    import glob
    import os
    
    print("Initiating Next-Gen presentation tracking pipelines...")
    
    detector = Stage4_5_ObjectDetector()
    depth_estimator = Stage2_3_DepthEstimator(target_width=800) # Passes down to auto-scale KITTI equations
    motion_detector = Stage7_MotionDetector()
    velocity_estimator = Stage8_VelocityEstimator()

    left_paths = sorted(glob.glob(os.path.join('testing', 'image_2', '*.png')))
    right_paths = sorted(glob.glob(os.path.join('testing', 'image_3', '*.png')))

    if not left_paths or not right_paths:
        print("CRITICAL: KITTI sequences fully absent in testing/ folder.")
        return

    print(f"Systems Online. Found {len(left_paths)} structured sequential feeds. Simulating Video Stream...")

    cv2.namedWindow("Intelligent Stereo Vision System", cv2.WINDOW_NORMAL)
    # Enable optimal window sizing hints matching presentation scaling
    cv2.resizeWindow("Intelligent Stereo Vision System", 1600, 900)

    frame_count = 0
    for left_file, right_file in zip(left_paths, right_paths):
        # Precise continuous time tracking 
        start = time.time()
        
        imgL = cv2.imread(left_file)
        imgR = cv2.imread(right_file)
        
        if imgL is None or imgR is None:
            continue
        
        target_width = 800
        h, w = imgL.shape[:2]
        tgt_h = int(target_width * (h / w))
        
        imgL = cv2.resize(imgL, (target_width, tgt_h))
        imgR = cv2.resize(imgR, (target_width, tgt_h))

        # Core logic
        disp_vis, depth_map = depth_estimator.compute(imgL, imgR)
        objects_info = detector.detect_and_estimate_distance(imgL, depth_map)
        motion_boxes = motion_detector.detect(imgL)
        tracked_objects = velocity_estimator.update(objects_info, time.time())
        frame_count += 1
        
        # Secure explicit framerate divisions locking div/0 holes
        fps = 1.0 / max((time.time() - start), 0.001)  
        
        sidebar = Stage6_9_UI.create_sidebar(tracked_objects, fps, frame_count)
        overlay_frame = Stage6_9_UI.draw_overlays(imgL, tracked_objects, motion_boxes)
        
        # Render onto HD layout frame
        final_ui = Stage6_9_UI.master_layout(overlay_frame, disp_vis, depth_map, sidebar)
        
        cv2.imshow("Intelligent Stereo Vision System", final_ui)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
