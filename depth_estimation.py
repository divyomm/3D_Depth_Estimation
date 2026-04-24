import cv2
import numpy as np
import matplotlib.pyplot as plt

def main():
    print("Starting Stereo Depth Estimation...")

    # Step 1: Read the two images we captured
    imgL = cv2.imread('left.png')
    imgR = cv2.imread('right.png')

    if imgL is None or imgR is None:
        print("Error: Could not find left.png or right.png in the folder.")
        return

    # Step 2: Resize the images
    # Our phone camera images are too big, so processing them is very slow. 
    # We are shrinking them down to 800px width so the code runs faster without lagging.
    target_width = 800
    h, w = imgL.shape[:2]
    aspect_ratio = h / w
    target_height = int(target_width * aspect_ratio)

    imgL = cv2.resize(imgL, (target_width, target_height))
    imgR = cv2.resize(imgR, (target_width, target_height))

    # Convert to grayscale because the disparity algorithm only needs black and white
    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    # Apply some blur to remove grain and noise from our phone camera
    grayL = cv2.GaussianBlur(grayL, (5, 5), 0)
    grayR = cv2.GaussianBlur(grayR, (5, 5), 0)

    # Step 3: Compute Disparity Map
    # Disparity map shows how much pixels shifted between the left and right image.
    # We are using OpenCV's StereoBM (Block Matching) algorithm for this.
    stereo = cv2.StereoBM_create(numDisparities=16*6, blockSize=15)
    
    # We tweaked these values to remove noise from background walls
    stereo.setTextureThreshold(10)
    stereo.setUniquenessRatio(15)
    stereo.setSpeckleWindowSize(100)
    stereo.setSpeckleRange(32)

    # Get the raw disparity values
    disparity_raw = stereo.compute(grayL, grayR)

    # Use median blur to clean up the random noise in the disparity map
    disparity_filtered = cv2.medianBlur(disparity_raw, 5)

    # Convert the disparity map to 0-255 format so we can display it nicely on screen
    disparity_visual = cv2.normalize(disparity_filtered, None, alpha=0, beta=255, 
                                     norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # Step 4: Calculate Depth using the formula Z = (f * B) / d
    B = 0.10  # Baseline
    f = 700   # Focal length: Approximate value for our resized phone camera images

    # OpenCV multiplies disparity by 16 internally, so we divide by 16.0 to get actual pixels
    disparity_actual = disparity_filtered.astype(np.float32) / 16.0
    
    # If disparity is 0 or negative, it means no match was found (like plain walls or shadows).
    # We set these to a tiny number so we don't get a "divide by zero" error in our formula.
    disparity_actual[disparity_actual <= 0.0] = 0.01

    # Main formula of our project
    depth_map = (f * B) / disparity_actual

    # Step 5: Show the results using Matplotlib
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    
    axs[0].imshow(cv2.cvtColor(imgL, cv2.COLOR_BGR2RGB))
    axs[0].set_title('Left Image')
    axs[0].axis('off')

    axs[1].imshow(disparity_visual, cmap='gray')
    axs[1].set_title('Disparity Map\n(White = Close to camera)')
    axs[1].axis('off')

    # We cap the depth at 10 meters so the colors show up better
    visual_depth = np.clip(depth_map, 0, 10)
    im_depth = axs[2].imshow(visual_depth, cmap='jet')
    axs[2].set_title('Depth Map (Meters)')
    axs[2].axis('off')
    
    fig.colorbar(im_depth, ax=axs[2], fraction=0.046, pad=0.04, label="Distance in Meters")

    # Code to print the depth when we click on the image
    print("\nProject Demo Started")
    print("Click anywhere on the Disparity or Depth map to check the distance!")
    print("Close the window when done.\n")
    
    def onclick(event):
        if event.inaxes in [axs[1], axs[2]]:
            x, y = int(event.xdata), int(event.ydata)
            d = disparity_actual[y, x]
            z = depth_map[y, x]
            
            # Check if it's our fake "0.01" value that means invalid
            if d <= 0.01:
                print(f"Clicked Pixel ({x}, {y}): Invalid area (no texture)")
            else:
                print(f"Clicked Pixel ({x}, {y}): Disparity={d:.2f} pixels, Depth={z:.2f} meters")

    cid = fig.canvas.mpl_connect('button_press_event', onclick)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
