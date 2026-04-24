import cv2
import os

def capture_calibration_images():
    output_dir = 'calibration_data'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Binding to the external physical Logitech APIs perfectly mirroring main.py
    left_camera_index = 1
    right_camera_index = 2
    
    cap_left = cv2.VideoCapture(left_camera_index, cv2.CAP_DSHOW)
    cap_right = cv2.VideoCapture(right_camera_index, cv2.CAP_DSHOW)

    if not cap_left.isOpened() or not cap_right.isOpened():
        print("CRITICAL HARDWARE FAILURE: Webcams unreadable.")
        return

    print("--- STEREO CALIBRATION CAPTURE ---")
    print("Hold a printed 9x6 OpenCV Checkerboard in front of both webcams.")
    print("Press SPACEBAR to capture stereo pairs simultaneously.")
    print("Press ESC to exit.")

    count = 1

    while True:
        if not cap_left.grab() or not cap_right.grab():
            print("Hardware Stream Severed.")
            break

        _, imgL = cap_left.retrieve()
        _, imgR = cap_right.retrieve()

        imgL = cv2.resize(imgL, (640, 480))
        imgR = cv2.resize(imgR, (640, 480))

        # Splice dual feeds visualizing alignment natively 
        dual_feed = cv2.hconcat([imgL, imgR])
        cv2.putText(dual_feed, f"Pairs Captured: {count - 1}", (30, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Stereo Calibration Engine - PRESS SPACE TO SNAP', dual_feed)

        key = cv2.waitKey(1)
        if key == 27:  # ESC Key triggers immediate termination cleanly
            break
        elif key == 32:  # SPACEBAR seamlessly drops matrices into drive
            l_path = os.path.join(output_dir, f"left_{count:02d}.png")
            r_path = os.path.join(output_dir, f"right_{count:02d}.png")
            cv2.imwrite(l_path, imgL)
            cv2.imwrite(r_path, imgR)
            print(f"[*] Snapshot #{count} explicitly saved.")
            count += 1

    cap_left.release()
    cap_right.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    capture_calibration_images()
