import cv2
import numpy as np

class DashboardUI:
    @staticmethod
    def draw_overlays(frame, objects_info):
        out_frame = frame.copy()
            
        for obj in objects_info:
            x1, y1, x2, y2 = obj['bbox']
            cls = obj['class']
            dist = obj['distance']
            obj_id = obj['id']
            vel = obj.get('velocity', 0.0)
            
            # Clean and compact metrics
            if dist >= 195.0:
                dist_str = "> 200m"
            else:
                dist_str = f"{dist:.1f}m"
                
            ycbcr_clean = (0, 255, 0)
            cv2.rectangle(out_frame, (x1, y1), (x2, y2), ycbcr_clean, 2)
            
            # Compress to dual-line formatting saving explicit object pixel visualization natively 
            lines = [
                f"{cls.capitalize()} #{obj_id}",
                f"{dist_str} | Vel: {vel:+.1f} m/s"
            ]
            
            box_height = len(lines) * 16 + 8
            text_y_start = max(0, y1 - box_height)
            
            # Scaled dark background
            cv2.rectangle(out_frame, (x1, text_y_start), (x1 + 145, text_y_start + box_height), (0, 0, 0), -1)
            
            for i, line in enumerate(lines):
                # Anti-aliasing drastically improves font tracing arrays preventing jagged tears
                cv2.putText(out_frame, line, (x1 + 5, text_y_start + 14 + (i * 15)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, ycbcr_clean, 1, cv2.LINE_AA)
            
            cx, cy = obj['center']
            cv2.circle(out_frame, (cx, cy), 4, (0, 0, 255), -1)
            
        return out_frame

    @staticmethod
    def create_sidebar(objects_info, fps, frame_count):
        sidebar = np.zeros((870, 620, 3), dtype=np.uint8)
        sidebar[:] = (20, 20, 24) 
        
        cv2.putText(sidebar, "LIVE SYSTEM METRICS", (40, 50), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        metrics_str = f"Frame: {frame_count}    |    FPS: {fps:.1f}"
        cv2.putText(sidebar, metrics_str, (40, 95), cv2.FONT_HERSHEY_DUPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
        
        cv2.putText(sidebar, "TRACKING DATABASE", (40, 160), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(sidebar, (40, 180), (580, 180), (80, 80, 80), 1)
        
        y_pos = 220
        for i, obj in enumerate(objects_info):
            if i >= 15: 
                cv2.putText(sidebar, f"... and {len(objects_info)-15} unseen", (40, y_pos), cv2.FONT_HERSHEY_DUPLEX, 0.6, (140, 140, 140), 1, cv2.LINE_AA)
                break 
                
            dist = obj['distance']
            dist_txt = "> 200m" if dist >= 195.0 else f"{dist:.1f} m"
            vel = obj.get('velocity', 0.0)
            
            line_str = f"[*]  {obj['class'].upper()} #{obj['id']:<4} Depth: {dist_txt:<8} Speed: {vel:+.1f} m/s"
            # Anti-aliasing cleanly draws the matrix vectors removing jagged block artifacts
            cv2.putText(sidebar, line_str, (40, y_pos), cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 255, 120), 1, cv2.LINE_AA)
            y_pos += 35
                
        return sidebar

    @staticmethod
    def master_layout(overlay_frame, imgR, disp_vis, depth_map, sidebar):
        main_w, main_h = 580, 400
        
        frame_left = cv2.resize(overlay_frame, (main_w, main_h))
        frame_right = cv2.resize(imgR, (main_w, main_h))
        
        disp_rs = cv2.resize(cv2.cvtColor(disp_vis, cv2.COLOR_GRAY2BGR), (main_w, main_h))
        
        norm_depth = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        depth_bgr = cv2.applyColorMap(norm_depth, cv2.COLORMAP_PLASMA)
        depth_rs = cv2.resize(depth_bgr, (main_w, main_h))
        
        canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
        canvas[:] = (10, 10, 14) 
        
        # High Res Main Label 
        cv2.putText(canvas, "INTELLIGENT STEREO VISION LAB DASHBOARD", (40, 70), cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, (40, 100), (1880, 100), (40, 40, 40), 2)
        
        col1_x = 40
        col2_x = 40 + main_w + 30
        col3_x = col2_x + main_w + 30
        
        row1_y = 150
        row2_y = 150 + main_h + 70
        
        cv2.putText(canvas, "LEFT CAMERA (YOLOv8 Deep Tracking)", (col1_x, row1_y - 20), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "RIGHT CAMERA (Raw Feed)", (col2_x, row1_y - 20), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0,  220, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Disparity Vector Field (SGBM Filters)", (col1_x, row2_y - 20), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Depth Tensor (Plasma)", (col2_x, row2_y - 20), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 220, 255), 1, cv2.LINE_AA)
        
        canvas[row1_y:row1_y+main_h, col1_x:col1_x+main_w] = frame_left
        canvas[row1_y:row1_y+main_h, col2_x:col2_x+main_w] = frame_right
        canvas[row2_y:row2_y+main_h, col1_x:col1_x+main_w] = disp_rs
        canvas[row2_y:row2_y+main_h, col2_x:col2_x+main_w] = depth_rs
        
        sidebar_h = main_h * 2 + 70
        sidebar_w = 1920 - col3_x - 40
        sidebar_frame = np.zeros((sidebar_h, sidebar_w, 3), dtype=np.uint8)
        sidebar_frame[:] = (20, 20, 24)
        
        h_s, w_s = sidebar.shape[:2]
        sidebar_frame[:min(sidebar_h, h_s), :min(sidebar_w, w_s)] = sidebar[:min(sidebar_h, h_s), :min(sidebar_w, w_s)]
        canvas[row1_y:row1_y+sidebar_h, col3_x:col3_x+sidebar_w] = sidebar_frame
        
        return canvas
