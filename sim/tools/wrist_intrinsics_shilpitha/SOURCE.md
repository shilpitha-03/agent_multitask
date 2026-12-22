Wrist-camera intrinsics from https://github.com/shilpitha-03/so101_handeye_additions
(commit 7e2b0ad, camera-calibration/so101_handeye_scripts/{camera_matrix,dist_coeffs}.npy; ChArUco, 640x480 landscape,
OpenCV model k1 k2 p1 p2 k3). Only these two files in that repo are Shilpitha's own; calibration_files/ are the upstream
fireloop examples (a different camera). No hand-eye result (T_gripper_camera.npy) is committed there.
Dataset frames are this sensor image rotated 90 deg counter-clockwise (portrait 480x640): landscape (x, y) = (639 - v, u).
Check: the wall/mat line in survey frames bows 18.9 px raw, -0.7 px after undistorting with these values (7 frames).
