import cv2
import numpy as np
import os

class StereoDepthEstimator:
    # We now parameterize specifically for default uncalibrated physical webcams
    # Logitech C270 has approx 60 degree diagonal FOV. At 640px width, focal length is ~554px.
    # B = Baseline (Distance between camera lenses). You must physically measure this in meters!
    def __init__(self, baseline=0.10, focal_length=554, calibration_file="calibration.npz"):
        self.B = baseline
        self.f = focal_length
        self.calibration_file = calibration_file
        
        # Calibration Matrices (Placeholders)
        self.is_calibrated = False
        self.map1x, self.map1y = None, None
        self.map2x, self.map2y = None, None
        
        self._load_calibration()
        
        # Real-time Hardware stereoSGBM Production Parameters
        blockSize = 7
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=128,  
            blockSize=blockSize,
            P1=8 * 3 * blockSize**2, 
            P2=32 * 3 * blockSize**2,
            disp12MaxDiff=2, 
            uniquenessRatio=5,  
            speckleWindowSize=100, 
            speckleRange=32,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY 
        )
        
        # WLS Filter (Weighted Least Squares) for precise boundary matching
        self.wls_filter = None
        self.stereo_right = None
        try:
            self.stereo_right = cv2.ximgproc.createRightMatcher(self.stereo)
            self.wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=self.stereo)
            self.wls_filter.setLambda(8000)
            self.wls_filter.setSigmaColor(1.5)
            self.has_wls = True
        except AttributeError:
            self.has_wls = False

    def _load_calibration(self):
        """
        IMPORTANT: Stereo Rectification is critical for hardware webcams!
        If you run a chessboard calibration script later, save the maps to npz.
        This function automatically loads and applies them.
        """
        if os.path.exists(self.calibration_file):
            try:
                calib_data = np.load(self.calibration_file)
                self.map1x = calib_data['map1x']
                self.map1y = calib_data['map1y']
                self.map2x = calib_data['map2x']
                self.map2y = calib_data['map2y']
                
                # Extrapolate mathematically flawless hardware metrics natively!
                T = calib_data['T']
                P1 = calib_data['P1']
                
                self.B = abs(T[0][0])
                self.f = P1[0][0]
                
                print(f"[*] Calibration profile '{self.calibration_file}' found! System is physically rectified.")
                print(f"    -> Using Hardware Baseline: {self.B:.5f} m")
                print(f"    -> Using True Focal Length: {self.f:.2f} px")
                
                self.is_calibrated = True
            except Exception as e:
                print(f"[*] Error loading calibration matrices: {e}")
                self.is_calibrated = False
        else:
            print("[WARNING] No calibration file found. Running in uncalibrated mode.")
            print("          Depth mapping will be highly distorted at the periphery without rectification.")
            self.is_calibrated = False

    def compute(self, img1, img2):
        # 1. Hardware Rectification Pipeline
        if self.is_calibrated:
            img1 = cv2.remap(img1, self.map1x, self.map1y, cv2.INTER_LINEAR)
            img2 = cv2.remap(img2, self.map2x, self.map2y, cv2.INTER_LINEAR)
            
        # Standard Matrix Ordering (Hardware bindings are flawless)
        imgL = img1
        imgR = img2
            
        # 2. Preprocessing
        grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)
        
        # Hardware Contrast Mapping - CLAHE directly overrides massive physical exposure variation between mismatched lenses! 
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        grayL = clahe.apply(grayL)
        grayR = clahe.apply(grayR)
        
        # Gaussian smoothing aggressively combats cheap webcam CMOS sensor grain dynamically requested
        grayL = cv2.GaussianBlur(grayL, (5, 5), 0)
        grayR = cv2.GaussianBlur(grayR, (5, 5), 0)

        # 3. Disparity Generation
        if self.has_wls and self.wls_filter:
            dispL = self.stereo.compute(grayL, grayR)
            dispR = self.stereo_right.compute(grayR, grayL)
            
            # WLS Filtering mathematically pushes boundaries flawlessly against noisy textures
            disp_filtered = self.wls_filter.filter(dispL, imgL, None, dispR)
            disp_clean = np.maximum(disp_filtered, 0)
        else:
            dispL = self.stereo.compute(grayL, grayR)
            # Remove negative error codes cleanly before median blurring 
            dispL[dispL < 0] = 0
            disp_median = cv2.medianBlur(dispL, 5)
            # Hardware fallback
            disp_clean = cv2.bilateralFilter(disp_median.astype(np.float32), 9, 75, 75)
            disp_clean = np.maximum(disp_clean, 0)

        # 4. Depth Mathematics (Z = f*B/d)
        disp_actual = disp_clean.astype(np.float32) / 16.0
        disp_actual[disp_actual <= 0] = 0.1  # Hardware zero-division protection
        
        depth_map = (self.f * self.B) / disp_actual
        # Environment cutoff (webcams degrade sharply past 50m relative to physical dimensions)
        depth_map = np.clip(depth_map, 0, 50)

        disp_vis = cv2.normalize(disp_clean, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        return disp_vis, depth_map, imgL, imgR
