import cv2
import time
import numpy as np

print("Loading PyTorch & YOLOv8 Engine... (This may take 15 seconds the first time...)")

# Import modular pipeline steps
from stereo_depth import StereoDepthEstimator
from object_detector import ObjectDetector
from tracker import Tracker
from dashboard_ui import DashboardUI

def main():
    print("Initiating Next-Gen LIVE Hardware Streaming...")

    # Hardware Configuration mapping baseline to explicit 8.8cm measured values.
    depth_estimator = StereoDepthEstimator(baseline=0.088, focal_length=554)
    
    detector = ObjectDetector()
    tracker = Tracker()
    ui = DashboardUI()

    left_camera_index = 0
    right_camera_index = 1
    
    print(f"[*] Connecting USB Webcams... (L:{left_camera_index}, R:{right_camera_index})")
    
    cap_left = cv2.VideoCapture(left_camera_index, cv2.CAP_DSHOW)
    cap_right = cv2.VideoCapture(right_camera_index, cv2.CAP_DSHOW)

    if not cap_left.isOpened() or not cap_right.isOpened():
        print("CRITICAL HARDWARE FAILURE: Webcams unreadable.")
        return

    print("System Online. Streaming Native Video Sequences.")

    cv2.namedWindow("Intelligent Stereo Vision System", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Intelligent Stereo Vision System", 1600, 900)

    frame_count = 0

    while True:
        start = time.time()
        
        if not cap_left.grab() or not cap_right.grab():
            print("Hardware Stream Severed.")
            break
            
        _, imgL = cap_left.retrieve()
        _, imgR = cap_right.retrieve()
        
        imgL = cv2.resize(imgL, (640, 480))
        imgR = cv2.resize(imgR, (640, 480))

        # ---- LIVE PIPELINE EXECUTION ---- #
        disp_vis, depth_map, true_imgL, true_imgR = depth_estimator.compute(imgL, imgR)
        objects_info = detector.detect(true_imgL, depth_map)
        
        tracked_objects = tracker.update(objects_info, start)
        frame_count += 1
        
        elapsed_time = time.time() - start
        fps = 1.0 / max(elapsed_time, 0.001)  
        
        sidebar = ui.create_sidebar(tracked_objects, fps, frame_count)
        overlay_frame = ui.draw_overlays(true_imgL, tracked_objects)
        final_ui = ui.master_layout(overlay_frame, true_imgR, disp_vis, depth_map, sidebar)
        
        cv2.imshow("Intelligent Stereo Vision System", final_ui)
        
        # Interactive Pause/Quit Engine Locking
        key = cv2.waitKey(1) & 0xFF
        if key == 32 or key == ord('p'):
            print(f"[*] LIVE STREAM PAUSED at Frame {frame_count}. Press 'p' to unfreeze buffers...")
            while True:
                pause_key = cv2.waitKey(0) & 0xFF
                if pause_key in [32, ord('p'), ord('c')]:
                    print("[*] Stream Restored.")
                    break
                elif pause_key == ord('q'):
                    cap_left.release()
                    cap_right.release()
                    cv2.destroyAllWindows()
                    return
        elif key == ord('q'):
            break

    print("Safely decoupling hardware interfaces...")
    cap_left.release()
    cap_right.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
