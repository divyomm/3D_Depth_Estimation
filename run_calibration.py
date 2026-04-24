import numpy as np
import cv2
import glob
import os

def run_calibration():
    # Standard OpenCV Assignment Dimensions: 9 inner intersections wide by 6 tall
    board_w = 9
    board_h = 6
    square_size = 0.025  # Assumes printing at approx 2.5cm per square (Meters)

    # OpenCV high-precision corner sub-pixel refinement logic
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # Real World Z=0 flat mapping
    objp = np.zeros((board_h * board_w, 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_w, 0:board_h].T.reshape(-1, 2)
    objp *= square_size

    objpoints = [] # 3D point in real world space constraints
    imgpointsL = [] # 2D pixel-plane constraints 
    imgpointsR = [] # 2D pixel-plane constraints 

    left_images = sorted(glob.glob('calibration_data/left_*.png'))
    right_images = sorted(glob.glob('calibration_data/right_*.png'))

    if not left_images or not right_images:
        print("CRITICAL STOP: No images found inside ./calibration_data/ folder!")
        return

    print(f"[*] Found {len(left_images)} stereo pairs natively.")
    print("[*] Initiating Corner Sub-pixel Extraction Algorithm...")

    image_size = None

    # Step 1: Detect corners explicitly in every single paired frame
    for left_img_path, right_img_path in zip(left_images, right_images):
        imgL = cv2.imread(left_img_path)
        imgR = cv2.imread(right_img_path)
        
        grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)
        
        if image_size is None:
            image_size = grayL.shape[::-1]

        # Scan specifically targeting the 9x6 asymmetric interior bounds
        retL, cornersL = cv2.findChessboardCorners(grayL, (board_w, board_h), None)
        retR, cornersR = cv2.findChessboardCorners(grayR, (board_w, board_h), None)

        if retL and retR:
            objpoints.append(objp)
            
            # Interpolate deep sub-pixel matrices increasing raw intrinsic accuracy
            cornersL_ref = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), criteria)
            cornersR_ref = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), criteria)
            
            imgpointsL.append(cornersL_ref)
            imgpointsR.append(cornersR_ref)
            print(f"   [+] Successfully extracted: {left_img_path}")
        else:
            print(f"   [-] Discarded Array (Corners obstructed): {left_img_path}")

    if len(objpoints) < 5:
        print("\nERROR: Too few valid pairs! Please capture at least 15 clear pairs covering all angles.")
        return

    print(f"\n[INFO] Commencing Mathematical Lens Intrinsic Mapping...")
    retL, cameraMatrixL, distL, rvecsL, tvecsL = cv2.calibrateCamera(objpoints, imgpointsL, image_size, None, None)
    retR, cameraMatrixR, distR, rvecsR, tvecsR = cv2.calibrateCamera(objpoints, imgpointsR, image_size, None, None)

    print("[INFO] Computing Stereo Alignment Extrinsic Extrapolations (StereoCalibrate)...")
    flags = cv2.CALIB_FIX_INTRINSIC
    
    # Derives Exact physical mathematical differences between the Right and Left setups
    retStereo, cameraMatrixL, distL, cameraMatrixR, distR, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpointsL, imgpointsR,
        cameraMatrixL, distL,
        cameraMatrixR, distR,
        image_size, criteria=criteria, flags=flags)

    print("[INFO] Generating Distortion-Free Recitification Epipolar Lines...")
    R1, R2, P1, P2, Q, roi_left, roi_right = cv2.stereoRectify(
        cameraMatrixL, distL,
        cameraMatrixR, distR,
        image_size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)

    # Pre-build instantaneous array transformations mapping seamlessly into `main.py`
    map1x, map1y = cv2.initUndistortRectifyMap(cameraMatrixL, distL, R1, P1, image_size, cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(cameraMatrixR, distR, R2, P2, image_size, cv2.CV_32FC1)

    print(f"\n=======================================================")
    print(f"[SUCCESS] Deep Hardware Calibration Matrix computed!")
    print(f"Calculated Baseline = {abs(T[0][0]):.5f} m")
    print(f"True Focal Length (fx) = {P1[0][0]:.2f} pixels")
    print(f"=======================================================\n")
    
    np.savez('calibration.npz', 
             cameraMatrixL=cameraMatrixL, distL=distL,
             cameraMatrixR=cameraMatrixR, distR=distR,
             R=R, T=T, E=E, F=F,
             R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
             map1x=map1x, map1y=map1y, map2x=map2x, map2y=map2y)
    
    print("Files securely exported to 'calibration.npz' in the root directory.")

if __name__ == '__main__':
    run_calibration()
