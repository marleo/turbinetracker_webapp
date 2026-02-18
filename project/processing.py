import math
import numpy as np
import cv2
import itertools
import time

# Import from our new, organized modules
from config import (
    N_BLADES, IMG_SIZE, CONF_THRES, IOU_THRES, TRACKER_CFG, HUB_SMOOTHING_ALPHA,
    HUB_CX, HUB_CY, BLADE_COLORS, FONT, FONT_SCALE, THICKNESS
)
from .models import active_model, active_model_name, active_model_lock

# -------------------- Math Helpers --------------------
def ang_diff(a, b):
    """
    Calculates the smallest difference between two angles (a - b)
    handling the wrapping at pi/-pi.
    Result is in range [-pi, pi].
    """
    d = (a - b + math.pi) % (2 * math.pi) - math.pi
    return d

def mask_centroid(mask_poly_xy):
    if mask_poly_xy is None or len(mask_poly_xy) == 0:
        return None
    x = mask_poly_xy[:, 0]
    y = mask_poly_xy[:, 1]
    a = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    if abs(a) < 1e-6:
        return float(np.mean(x)), float(np.mean(y))
    cx = np.sum((x + np.roll(x, -1)) * (x * np.roll(y, -1) - y * np.roll(x, -1))) / (3 * a)
    cy = np.sum((y + np.roll(y, -1)) * (x * np.roll(y, -1) - y * np.roll(x, -1))) / (3 * a)
    return float(cx), float(cy)

def fit_line_to_mask(mask_poly_xy):
    if mask_poly_xy is None or len(mask_poly_xy) < 2:
        return None
    points = mask_poly_xy.astype(np.float32)
    [vx, vy, x0, y0] = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)
    return np.array([vx[0], vy[0]]), np.array([x0[0], y0[0]])

def compute_intersection(line1_dir, line1_pt, line2_dir, line2_pt):
    A = np.array([line1_dir, -line2_dir]).T
    b = line2_pt - line1_pt
    try:
        ts = np.linalg.solve(A, b)
        return line1_pt + ts[0] * line1_dir
    except:
        return None

# -------------------- Kalman Filter Implementation --------------------
class KalmanAngleFilter:
    def __init__(self, initial_angle, dt=1/30.0, process_noise_std=0.1, measurement_noise_std=0.1):
        self.dt = dt
        
        # State vector x = [theta, omega] (angle, angular velocity)
        self.x = np.array([initial_angle, 0.0])
        
        # State Covariance Matrix P
        # We are sure about position (low var), unsure about velocity (high var)
        self.P = np.array([[0.1, 0.0],
                           [0.0, 10.0]])
        
        # State Transition Matrix F
        # theta_new = theta + omega * dt
        # omega_new = omega
        self.F = np.array([[1.0, self.dt],
                           [0.0, 1.0]])
        
        # Measurement Matrix H (we only measure theta)
        self.H = np.array([[1.0, 0.0]])
        
        # Measurement Noise Covariance R
        self.R = np.array([[measurement_noise_std**2]])
        
        # Process Noise Covariance Q (allows velocity to change slightly over time)
        # Using a Piecewise White Noise model approximation
        q_var = process_noise_std**2
        self.Q = np.array([[0.25 * self.dt**4, 0.5 * self.dt**3],
                           [0.5 * self.dt**3,  self.dt**2]]) * q_var

    def predict(self):
        # x = F * x
        self.x = self.F @ self.x
        
        # Wrap angle to [-pi, pi]
        self.x[0] = (self.x[0] + math.pi) % (2 * math.pi) - math.pi
        
        # P = F * P * F.T + Q
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        return self.x[0]

    def update(self, measured_angle):
        # Calculate residual (innovation) y = z - Hx
        # Crucial: Use ang_diff to handle the wrap-around!
        z = measured_angle
        y = ang_diff(z, self.x[0])
        
        # System uncertainty S = H * P * H.T + R
        S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman Gain K = P * H.T * inv(S)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # Update State x = x + K * y
        self.x = self.x + K.flatten() * y
        
        # Wrap angle again after update
        self.x[0] = (self.x[0] + math.pi) % (2 * math.pi) - math.pi
        
        # Update Covariance P = (I - K * H) * P
        I = np.eye(self.F.shape[0])
        self.P = (I - K @ self.H) @ self.P

# -------------------- Angle-Stable ID Logic --------------------
class AngleIDStabilizer:
    def __init__(self, n_blades=N_BLADES, max_missing=60): # Increased to 60 frames (~2s)
        self.n_blades = n_blades
        self.filters = {}         # Map: stable_id -> KalmanAngleFilter
        self.radii = {}           # Map: stable_id -> last_known_radius (pixels)
        self.missing_frames = {}  # Map: stable_id -> int
        self.max_missing = max_missing
        self.stable_id_counter = 1
        
        # Store last known valid dt to handle variable FPS if necessary
        self.last_dt = 0.04 

    def get_stable_ids(self, detections_with_ids, hub_cx, hub_cy, fps=None):
        """
        Returns a dictionary: {tracker_id: stable_id}
        """
        # 1. Update Time Step (dt)
        if fps and fps > 0:
            dt = 1.0 / fps
            self.last_dt = dt
        else:
            dt = self.last_dt

        # Update dt for all existing filters
        for fid in self.filters:
            self.filters[fid].dt = dt
            self.filters[fid].F[0, 1] = dt # Update transition matrix F
            # Re-calculate Q based on new dt
            q_var = 0.1**2 
            self.filters[fid].Q = np.array([[0.25*dt**4, 0.5*dt**3], [0.5*dt**3, dt**2]]) * q_var

        # 2. Extract current raw angles from detections
        current_tracker_ids = []
        current_angles = {}
        current_radii = {} # Store radius to visualize ghosts later
        
        for d in detections_with_ids:
            tracker_id = d['id']
            det_cx, det_cy = d['centroid']
            current_tracker_ids.append(tracker_id)
            # Raw angle calculation
            dx = det_cx - hub_cx
            dy = det_cy - hub_cy
            raw_angle = math.atan2(dy, dx)
            current_angles[tracker_id] = raw_angle
            current_radii[tracker_id] = math.sqrt(dx**2 + dy**2)

        # 3. Predict Step: Advance all Kalman Filters
        predicted_angles = {}
        for stable_id, kf in self.filters.items():
            # Check if this ID is still valid (not missing too long)
            if self.missing_frames.get(stable_id, 0) < self.max_missing:
                pred_angle = kf.predict() # This advances the state!
                predicted_angles[stable_id] = pred_angle
                self.missing_frames[stable_id] += 1 # Assume missing until matched
            # (If > max_missing, we effectively ignore it in matching, allowing it to expire)

        # 4. Matching Step (Greedy Association)
        unassigned_tracker_ids = list(current_tracker_ids)
        assigned_stable_ids = set()
        new_assignments = {} # {tracker_id: stable_id}

        # Match existing stable IDs to current detections
        # We loop until we can't find good matches
        while unassigned_tracker_ids and len(assigned_stable_ids) < len(predicted_angles):
            best_match = None
            min_diff = float('inf')

            for stable_id, pred_angle in predicted_angles.items():
                if stable_id in assigned_stable_ids:
                    continue
                
                for tracker_id in unassigned_tracker_ids:
                    curr_angle = current_angles[tracker_id]
                    diff = abs(ang_diff(curr_angle, pred_angle))
                    
                    # Threshold: if diff > 60 degrees, likely not a match (optional safety)
                    if diff < min_diff and diff < math.radians(60): 
                        min_diff = diff
                        best_match = (tracker_id, stable_id)

            if best_match:
                tracker_id, stable_id = best_match
                
                # Assign
                new_assignments[tracker_id] = stable_id
                
                # Correct Step: Update Kalman Filter with measurement
                self.filters[stable_id].update(current_angles[tracker_id])
                
                # Update Radius for visualization
                self.radii[stable_id] = current_radii[tracker_id]
                
                # Reset missing counter
                self.missing_frames[stable_id] = 0
                
                unassigned_tracker_ids.remove(tracker_id)
                assigned_stable_ids.add(stable_id)
            else:
                break # No more valid matches found

        # 5. Handle New Blades (Unassigned Detections)
        for tracker_id in unassigned_tracker_ids:
            # Only create new ID if we haven't exceeded N_BLADES
            # Check if we have "dead" filters we can replace or if we need new ID
            # For simplicity, we just add if under count
            active_filters = sum(1 for k, v in self.missing_frames.items() if v < self.max_missing)
            
            if active_filters < self.n_blades:
                # Find a new ID slot (either recycle or new)
                # Simple approach: increment counter
                new_id = self.stable_id_counter
                self.stable_id_counter += 1
                
                # Initialize new Filter
                self.filters[new_id] = KalmanAngleFilter(current_angles[tracker_id], dt=dt)
                self.radii[new_id] = current_radii[tracker_id]
                self.missing_frames[new_id] = 0
                new_assignments[tracker_id] = new_id
            else:
                # Ghost detection or noise? Mark as -1 (ignore)
                new_assignments[tracker_id] = -1

        return new_assignments

# -------------------- Visualization Helper --------------------
def draw_digital_twin(frame_shape, hub_pos, stabilizer, matched_ids):
    """
    Creates a black background simulation ('Digital Twin') of the turbine state.
    """
    H, W = frame_shape[:2]
    sim_img = np.zeros((H, W, 3), dtype=np.uint8)
    
    hub_cx, hub_cy = hub_pos
    
    # Draw Hub
    cv2.circle(sim_img, (int(hub_cx), int(hub_cy)), 10, (255, 255, 255), -1)
    cv2.putText(sim_img, "Digital Twin State", (20, 40), FONT, 0.8, (255, 255, 255), 1, cv2.LINE_AA)

    # Draw All Filters (State) - Lines
    for stable_id, kf in stabilizer.filters.items():
        # Skip if missing for too long
        if stabilizer.missing_frames.get(stable_id, 999) >= stabilizer.max_missing:
            continue
            
        angle = kf.x[0]
        radius = stabilizer.radii.get(stable_id, 150) # Default length if unknown
        # omega = kf.x[1] # unused here, displayed in text list below
        
        # End point of the blade
        end_x = hub_cx + radius * math.cos(angle)
        end_y = hub_cy + radius * math.sin(angle)
        
        # Determine Color: Solid (if matched) vs Cyan (if predicted)
        if stable_id in matched_ids:
            color = BLADE_COLORS[(stable_id - 1) % len(BLADE_COLORS)]
            thickness = 4
            status = ""
        else:
            color = (255, 255, 0) # Cyan for Predicted
            thickness = 2
            status = "(Pred)"
        
        # Draw Line
        cv2.line(sim_img, (int(hub_cx), int(hub_cy)), (int(end_x), int(end_y)), color, thickness, cv2.LINE_AA)
        
        # Draw Label on Blade
        label = f"ID:{stable_id} {status}"
        cv2.putText(sim_img, label, (int(end_x)+10, int(end_y)), FONT, 0.6, color, 1, cv2.LINE_AA)
        
    # Draw Statistics List (Bottom Left)
    # Lists current Theta (degrees) and Omega (rad/s)
    y_base = H - 20
    line_height = 25
    
    # Sort IDs to keep list order stable
    sorted_ids = sorted([sid for sid in stabilizer.filters.keys() 
                         if stabilizer.missing_frames.get(sid, 999) < stabilizer.max_missing])

    for i, stable_id in enumerate(sorted_ids):
        kf = stabilizer.filters[stable_id]
        
        # Convert to degrees [0, 360]
        theta_deg = math.degrees(kf.x[0]) % 360
        omega = kf.x[1]
        
        # Use blade color for the text
        color = BLADE_COLORS[(stable_id - 1) % len(BLADE_COLORS)]
        
        stats = f"ID {stable_id}: {theta_deg:05.1f} deg | {omega:.2f} rad/s"
        cv2.putText(sim_img, stats, (10, y_base - (i * line_height)), FONT, 0.6, color, 1, cv2.LINE_AA)

    return sim_img

# -------------------- Video Processing --------------------
def process_video(in_path, out_path, model=None, model_name=None):
    global active_model, active_model_name
    print(f"\n[INFO] Starting video processing for '{in_path}'...")
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {in_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Initialize hub at image center, with smoothing
    smoothed_hub_pos = np.array([W/2, H/2])

    # --- Side-by-Side Output Setup ---
    # Output width is 2 * Input Width
    out_W = W * 2
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    out = cv2.VideoWriter(out_path, fourcc, fps, (out_W, H))
    
    # Initialize Stabilizer
    stabilizer = AngleIDStabilizer(n_blades=N_BLADES)
    
    start_time = time.time()

    if model is not None:
        active_model = model
    if model_name is not None:  
        active_model_name = model_name
    
    print(f" [INFO] Using {active_model_name} model for processing.")

    for frame_count in range(1, total_frames + 1):
        ret, frame = cap.read()
        if not ret: break
        
        with active_model_lock:
            results = active_model.track(
                frame,
                imgsz=IMG_SIZE,
                conf=CONF_THRES,
                iou=IOU_THRES,
                tracker=TRACKER_CFG,
                persist=True,
                verbose=False
            )

        detections_with_ids = []
        r0 = results[0]
        if r0.boxes and r0.boxes.id is not None:
            track_ids = r0.boxes.id.int().cpu().tolist()
            # Handle masks if available, else boxes
            if r0.masks:
                for i, poly in enumerate(r0.masks.xy):
                    c = mask_centroid(np.array(poly, dtype=np.float32))
                    if c:
                        detections_with_ids.append({
                            'id': track_ids[i],
                            'centroid': c,
                            'poly': np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
                        })
            else:
                for i, (x1, y1, x2, y2) in enumerate(r0.boxes.xyxy.cpu().numpy()):
                    detections_with_ids.append({
                        'id': track_ids[i],
                        'centroid': ((x1+x2)/2, (y1+y2)/2),
                        'poly': None
                    })

        # --- Hub Estimation ---
        mask_lines = []
        for d in detections_with_ids:
            if d['poly'] is not None:
                poly = d['poly'].reshape(-1, 2).astype(np.float32)
                line_dir, line_pt = fit_line_to_mask(poly)
                if line_dir is not None:
                    mask_lines.append((line_dir, line_pt))

        if len(mask_lines) >= 2:
            intersections = []
            for i, j in itertools.combinations(range(len(mask_lines)), 2):
                l1d, l1p = mask_lines[i]
                l2d, l2p = mask_lines[j]
                inter = compute_intersection(l1d, l1p, l2d, l2p)
                if inter is not None and 0 <= inter[0] < W and 0 <= inter[1] < H:
                    intersections.append(inter)
            if intersections:
                new_hub = np.mean(intersections, axis=0)
                smoothed_hub_pos = (HUB_SMOOTHING_ALPHA * new_hub + 
                                  (1 - HUB_SMOOTHING_ALPHA) * smoothed_hub_pos)

        hub_cx, hub_cy = smoothed_hub_pos

        # --- Stable ID Assignment ---
        stable_id_map = stabilizer.get_stable_ids(detections_with_ids, hub_cx, hub_cy, fps=fps)
        matched_stable_ids = set(stable_id_map.values())

        # --- Draw Left Side (Augmented Reality) ---
        annotated = frame.copy()
        
        # 1. Draw Matched Blades
        for d in detections_with_ids:
            stable_id = stable_id_map.get(d['id'])
            if stable_id and stable_id > 0:
                px, py = d['centroid']
                color = BLADE_COLORS[(stable_id - 1) % len(BLADE_COLORS)]
                
                if d['poly'] is not None:
                    overlay = annotated.copy()
                    cv2.fillPoly(overlay, [d['poly']], color)
                    cv2.addWeighted(overlay, 0.4, annotated, 0.6, 0, annotated)
                
                label_id = f"ID:{stable_id}"
                cv2.putText(annotated, label_id, (int(px)+6,int(py)-6),
                            FONT, FONT_SCALE, color, THICKNESS, cv2.LINE_AA)
                cv2.circle(annotated, (int(px), int(py)), 4, color, -1)

        # 2. Hub
        cv2.circle(annotated, (int(hub_cx), int(hub_cy)), 5, (255,255,255), -1)
        cv2.circle(annotated, (int(hub_cx), int(hub_cy)), 9, (0,0,0), 2)
        cv2.putText(annotated, "Camera View (Seg + Kalman)", (20, 40), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # --- Draw Right Side (Digital Twin Simulation) ---
        simulation_frame = draw_digital_twin(frame.shape, (hub_cx, hub_cy), stabilizer, matched_stable_ids)

        # --- Combine ---
        final_output = np.hstack((annotated, simulation_frame))

        out.write(final_output)
        print(f"\r[INFO] Processing frame {frame_count}/{total_frames}", end="", flush=True)

    cap.release()
    out.release()
    print(f"\n[INFO] Video processing completed in {time.time() - start_time:.2f}s.")

# -------------------- Webcam Streaming --------------------
def gen_webcam_frames():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    stabilizer = AngleIDStabilizer(n_blades=N_BLADES)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    smoothed_hub_pos = np.array([W/2, H/2])
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1: fps = 30.0

    while True:
        success, frame = cap.read()
        if not success: break
        
        with active_model_lock:
            results = active_model.track(
                frame, 
                imgsz=IMG_SIZE, 
                conf=CONF_THRES, 
                iou=IOU_THRES, 
                tracker=TRACKER_CFG, 
                persist=True, 
                verbose=False
            )

        detections_with_ids = []
        r0 = results[0]
        if r0.boxes and r0.boxes.id is not None:
            track_ids = r0.boxes.id.int().cpu().tolist()
            if r0.masks:
                for i, poly in enumerate(r0.masks.xy):
                    c = mask_centroid(np.array(poly, dtype=np.float32))
                    if c: 
                        detections_with_ids.append({
                            'id': track_ids[i], 
                            'centroid': c, 
                            'poly': np.array(poly, dtype=np.int32).reshape((-1,1,2))
                        })
            else:
                for i, (x1, y1, x2, y2) in enumerate(r0.boxes.xyxy.cpu().numpy()):
                    detections_with_ids.append({
                        'id': track_ids[i], 
                        'centroid': ((x1+x2)/2, (y1+y2)/2), 
                        'poly': None
                    })

        # --- Hub Estimation ---
        mask_lines = []
        for d in detections_with_ids:
            if d['poly'] is not None:
                poly = d['poly'].reshape(-1, 2).astype(np.float32)
                line_dir, line_pt = fit_line_to_mask(poly)
                if line_dir is not None:
                    mask_lines.append((line_dir, line_pt))

        if len(mask_lines) >= 2:
            intersections = []
            for i, j in itertools.combinations(range(len(mask_lines)), 2):
                l1d, l1p = mask_lines[i]
                l2d, l2p = mask_lines[j]
                inter = compute_intersection(l1d, l1p, l2d, l2p)
                if inter is not None and 0 <= inter[0] < W and 0 <= inter[1] < H:
                    intersections.append(inter)
            if intersections:
                new_hub = np.mean(intersections, axis=0)
                smoothed_hub_pos = (HUB_SMOOTHING_ALPHA * new_hub + 
                                  (1 - HUB_SMOOTHING_ALPHA) * smoothed_hub_pos)

        hub_cx, hub_cy = smoothed_hub_pos

        # --- Stable ID & Kalman Update ---
        stable_id_map = stabilizer.get_stable_ids(detections_with_ids, hub_cx, hub_cy, fps=fps)
        matched_stable_ids = set(stable_id_map.values())
        
        # --- Draw Left Side ---
        annotated = frame.copy()
        for d in detections_with_ids:
            stable_id = stable_id_map.get(d['id'])
            if stable_id and stable_id > 0:
                px, py = d['centroid']
                color = BLADE_COLORS[(stable_id-1) % len(BLADE_COLORS)]
                
                if d['poly'] is not None:
                    overlay = annotated.copy()
                    cv2.fillPoly(overlay, [d['poly']], color)
                    cv2.addWeighted(overlay, 0.4, annotated, 0.6, 0, annotated)
                
                cv2.circle(annotated, (int(px),int(py)), 4, color, -1)
        
        cv2.circle(annotated, (int(hub_cx), int(hub_cy)), 5, (255,255,255), -1)
        cv2.putText(annotated, "Live View", (20, 40), FONT, 0.8, (255, 255, 255), 2)

        # --- Draw Right Side ---
        simulation_frame = draw_digital_twin(frame.shape, (hub_cx, hub_cy), stabilizer, matched_stable_ids)

        # --- Combine ---
        final_output = np.hstack((annotated, simulation_frame))

        ret, buffer = cv2.imencode('.jpg', final_output)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')