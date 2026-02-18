import math
import numpy as np
import cv2
import itertools
import time
import csv
import os
import argparse
from ultralytics import YOLO
from contextlib import nullcontext

# -------------------- Configuration --------------------
N_BLADES = 3
IMG_SIZE = 640
CONF_THRES = 0.5
IOU_THRES = 0.5
TRACKER_CFG = "bytetrack.yaml"
HUB_SMOOTHING = 0.1  
MAX_MISSING_FRAMES = 60

BLADE_COLORS = [
    (0, 0, 255), # Red
    (0, 255, 0), # Green
    (255, 0, 0)  # Blue
]
FONT = cv2.FONT_HERSHEY_SIMPLEX

# -------------------- Math & Geometry Helpers --------------------

def calculate_angular_difference(angle_a, angle_b):
    """Calculates the shortest distance between two angles on a circle."""
    difference = angle_a - angle_b
    return (difference + math.pi) % (2 * math.pi) - math.pi

def calculate_mask_centroid(polygon_points):
    """Calculates the geometric center of a polygon mask."""
    if polygon_points is None or len(polygon_points) == 0:
        return None
        
    x_coords = polygon_points[:, 0]
    y_coords = polygon_points[:, 1]
    
    # Using Shoelace formula components for centroid
    area_sum = np.dot(x_coords, np.roll(y_coords, -1)) - np.dot(y_coords, np.roll(x_coords, -1))
    
    if abs(area_sum) < 1e-6:
        # Fallback to simple mean if area is near zero
        return float(np.mean(x_coords)), float(np.mean(y_coords))
    
    common_factor = (x_coords * np.roll(y_coords, -1) - y_coords * np.roll(x_coords, -1))
    cx = np.sum((x_coords + np.roll(x_coords, -1)) * common_factor) / (3 * area_sum)
    cy = np.sum((y_coords + np.roll(y_coords, -1)) * common_factor) / (3 * area_sum)
    
    return float(cx), float(cy)

def find_blade_axis(polygon_points):
    """Fits a line to the blade mask to find its orientation axis."""
    if polygon_points is None or len(polygon_points) < 2:
        return None
    
    points_32 = polygon_points.astype(np.float32)
    # fitLine returns [vx, vy, x0, y0] where (vx, vy) is normalized direction
    line_params = cv2.fitLine(points_32, cv2.DIST_L2, 0, 0.01, 0.01)
    
    direction = np.array([line_params[0][0], line_params[1][0]])
    point_on_line = np.array([line_params[2][0], line_params[3][0]])
    
    return direction, point_on_line

def find_intersection(dir1, pt1, dir2, pt2):
    """Finds the intersection point of two 2D lines."""
    # Solving the system: pt1 + t*dir1 = pt2 + s*dir2
    # Equivalent to: [dir1, -dir2] * [t, s]^T = pt2 - pt1
    matrix_a = np.array([dir1, -dir2]).T
    vector_b = pt2 - pt1
    
    try:
        solutions = np.linalg.solve(matrix_a, vector_b)
        t_parameter = solutions[0]
        return pt1 + t_parameter * dir1
    except np.linalg.LinAlgError:
        # Lines are parallel
        return None

# -------------------- State Estimation (Kalman) --------------------

class BladeStateFilter:
    def __init__(self, initial_angle, dt):
        self.dt = dt
        # State: [angle, angular_velocity]
        self.state = np.array([initial_angle, 0.0])
        
        # Uncertainty covariance
        self.P = np.diag([0.1, 10.0])
        
        # Observation noise (trust in YOLO detection)
        self.R = np.array([[0.01]]) 
        
        # Process noise (likelihood of sudden velocity changes)
        q_magnitude = 0.01
        self.Q = np.array([
            [0.25 * (dt**4), 0.5 * (dt**3)],
            [0.5 * (dt**3), dt**2]
        ]) * q_magnitude

    def predict(self):
        angle, velocity = self.state
        
        # Transition: New Angle = Old Angle + (Velocity * Time)
        new_angle = angle + (velocity * self.dt)
        new_angle = (new_angle + math.pi) % (2 * math.pi) - math.pi
        
        self.state = np.array([new_angle, velocity])
        
        # Update uncertainty
        F = np.array([[1.0, self.dt], [0.0, 1.0]])
        self.P = F @ self.P @ F.T + self.Q
        
        return self.state[0]

    def update(self, measured_angle):
        # Calculate residual using circular math
        innovation = calculate_angular_difference(measured_angle, self.state[0])
        
        # Kalman Gain calculation
        H = np.array([[1.0, 0.0]]) # We only observe angle
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # Correct state
        self.state = self.state + K.flatten() * innovation
        self.state[0] = (self.state[0] + math.pi) % (2 * math.pi) - math.pi
        
        # Correct uncertainty
        identity = np.eye(2)
        self.P = (identity - K @ H) @ self.P

# -------------------- Blade Tracking Logic --------------------

class BladeTracker:
    def __init__(self, target_count):
        self.target_count = target_count
        self.blades = {}      # {stable_id: BladeStateFilter}
        self.radii = {}       # {stable_id: distance_from_hub}
        self.missing_count = {} # {stable_id: frames_since_seen}
        self.next_id = 1

    def process_detections(self, detections, hub_center, fps):
        dt = 1.0 / fps
        hx, hy = hub_center
        
        # 1. Prepare current detection data
        current_data = []
        for det in detections:
            cx, cy = det['centroid']
            dx, dy = cx - hx, cy - hy
            
            angle = math.atan2(dy, dx)
            radius = math.sqrt(dx**2 + dy**2)
            current_data.append({
                'tracker_id': det['id'],
                'angle': angle,
                'radius': radius
            })

        # 2. Prediction Step
        predictions = {}
        for bid, filter_obj in self.blades.items():
            if self.missing_count[bid] < MAX_MISSING_FRAMES:
                filter_obj.dt = dt
                predictions[bid] = filter_obj.predict()
                self.missing_count[bid] += 1 # Assume missing until matched

        # 3. Greedy Matching (Association)
        mapping = {}
        matched_bids = set()
        remaining_dets = list(current_data)

        # Sort by distance in angle space to match best pairs first
        while remaining_dets:
            best_pair = None
            min_dist = float('inf')
            
            for bid, pred_angle in predictions.items():
                if bid in matched_bids: continue
                
                for i, det in enumerate(remaining_dets):
                    dist = abs(calculate_angular_difference(det['angle'], pred_angle))
                    if dist < min_dist and dist < 0.8: # Tolerance ~45 deg
                        min_dist = dist
                        best_pair = (bid, i)
            
            if best_pair:
                bid, det_idx = best_pair
                det = remaining_dets.pop(det_idx)
                
                # Update Filter
                self.blades[bid].update(det['angle'])
                self.radii[bid] = det['radius']
                self.missing_count[bid] = 0
                
                mapping[det['tracker_id']] = bid
                matched_bids.add(bid)
            else:
                break

        # 4. Handle New Blades
        active_blades = [b for b in self.missing_count if self.missing_count[b] < MAX_MISSING_FRAMES]
        for det in remaining_dets:
            if len(active_blades) < self.target_count:
                new_id = self.next_id
                self.next_id += 1
                
                self.blades[new_id] = BladeStateFilter(det['angle'], dt)
                self.radii[new_id] = det['radius']
                self.missing_count[new_id] = 0
                mapping[det['tracker_id']] = new_id
                active_blades.append(new_id)

        return mapping

# -------------------- Main Processing Loop --------------------

def run_analysis(input_path, output_path, model, show_seg=True, show_twin=True):
    # --- Auto-fix Output Path (Directory vs File) ---
    if os.path.isdir(output_path) or output_path.endswith(os.sep):
        base_name = os.path.basename(input_path)
        name, _ = os.path.splitext(base_name)
        output_path = os.path.join(output_path, f"{name}_analyzed.mp4")

    # 1. IO Setup
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"[Error] Could not open {input_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Configure output layout
    layout_width = (width if show_seg else 0) + (width if show_twin else 0)
    if layout_width == 0:
        print("[Error] No viewports enabled (show_seg and show_twin are both False).")
        return

    # Video Writer with Codec Fallback
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (layout_width, height))
    
    if not video_writer.isOpened():
        print("[Warning] 'avc1' codec failed. Trying 'mp4v'...")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (layout_width, height))
        
    if not video_writer.isOpened():
        print(f"[Error] Could not open VideoWriter at {output_path}")
        return
    
    # CSV Data Logging
    csv_path = os.path.splitext(output_path)[0] + "_data.csv"
    csv_handle = open(csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_handle)
    
    csv_header = ["Frame", "Time"]
    for i in range(1, N_BLADES + 1):
        csv_header.extend([f"Blade{i}_Angle_Rad", f"Blade{i}_Velocity_RadS"])
    csv_writer.writerow(csv_header)

    # 2. Tracker & State Initialization
    tracker = BladeTracker(target_count=N_BLADES)
    hub_pos = np.array([width / 2.0, height / 2.0])
    
    frame_count = 0
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame_count += 1
        
        # --- Perception Phase ---
        results = model.track(frame, imgsz=IMG_SIZE, conf=CONF_THRES, iou=IOU_THRES, 
                             tracker=TRACKER_CFG, persist=True, verbose=False)[0]
        
        detections = []
        if results.boxes.id is not None:
            track_ids = results.boxes.id.int().cpu().tolist()
            # We prefer masks for centroid calculation
            if results.masks:
                for i, poly in enumerate(results.masks.xy):
                    center = calculate_mask_centroid(poly)
                    if center:
                        detections.append({
                            'id': track_ids[i], 
                            'centroid': center, 
                            'poly': poly.astype(np.int32).reshape((-1, 1, 2))
                        })
            else:
                # Fallback to box centers if masks are missing
                for i, box in enumerate(results.boxes.xyxy.cpu().numpy()):
                    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                    detections.append({'id': track_ids[i], 'centroid': center, 'poly': None})

        # --- Geometric Hub Update ---
        blade_axes = []
        for det in detections:
            if det['poly'] is not None:
                axis = find_blade_axis(det['poly'].reshape(-1, 2))
                if axis: blade_axes.append(axis)
        
        if len(blade_axes) >= 2:
            intersections = []
            for (d1, p1), (d2, p2) in itertools.combinations(blade_axes, 2):
                intersect = find_intersection(d1, p1, d2, p2)
                if intersect is not None and 0 <= intersect[0] < width and 0 <= intersect[1] < height:
                    intersections.append(intersect)
            
            if intersections:
                current_hub = np.mean(intersections, axis=0)
                hub_pos = (HUB_SMOOTHING * current_hub) + ((1.0 - HUB_SMOOTHING) * hub_pos)

        # --- Tracking Phase ---
        id_map = tracker.process_detections(detections, hub_pos, fps)
        matched_stable_ids = set(id_map.values())

        # --- Recording Phase ---
        log_row = [frame_count, frame_count / fps]
        for i in range(1, N_BLADES + 1):
            if i in tracker.blades and tracker.missing_count[i] < MAX_MISSING_FRAMES:
                f = tracker.blades[i]
                log_row.extend([round(f.state[0], 4), round(f.state[1], 4)])
            else:
                log_row.extend(["NaN", "NaN"])
        csv_writer.writerow(log_row)

        # --- Visualization Phase ---
        viewports = []
        
        # AR Overlay
        if show_seg:
            ar_view = frame.copy()
            cv2.circle(ar_view, (int(hub_pos[0]), int(hub_pos[1])), 6, (255, 255, 255), -1)
            for det in detections:
                sid = id_map.get(det['id'])
                if sid:
                    color = BLADE_COLORS[(sid - 1) % 3]
                    if det['poly'] is not None:
                        overlay = ar_view.copy()
                        cv2.fillPoly(overlay, [det['poly']], color)
                        cv2.addWeighted(overlay, 0.4, ar_view, 0.6, 0, ar_view)
                    cv2.putText(ar_view, f"B{sid}", (int(det['centroid'][0]), int(det['centroid'][1])), 
                               FONT, 0.6, color, 2)
            cv2.putText(ar_view, "Camera View", (10, 30), FONT, 0.8, (255, 255, 255), 2)
            viewports.append(ar_view)

        # Mathematical Digital Twin
        if show_twin:
            twin_view = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.circle(twin_view, (int(hub_pos[0]), int(hub_pos[1])), 8, (255, 255, 255), -1)
            
            for sid, filter_obj in tracker.blades.items():
                if tracker.missing_count[sid] >= MAX_MISSING_FRAMES: continue
                
                angle = filter_obj.state[0]
                velocity = filter_obj.state[1]
                radius = tracker.radii.get(sid, 150)
                
                # Tip coordinates
                tip_x = int(hub_pos[0] + radius * math.cos(angle))
                tip_y = int(hub_pos[1] + radius * math.sin(angle))
                
                color = BLADE_COLORS[(sid - 1) % 3]
                is_predicted = sid not in matched_stable_ids
                
                if not is_predicted:
                    cv2.line(twin_view, (int(hub_pos[0]), int(hub_pos[1])), (tip_x, tip_y), color, 4)
                else:
                    cv2.line(twin_view, (int(hub_pos[0]), int(hub_pos[1])), (tip_x, tip_y), (255, 255, 0), 2)
                    cv2.putText(twin_view, "lost", (tip_x + 5, tip_y), FONT, 0.5, (255, 255, 0), 1)
                
                # Dashboard text
                deg = math.degrees(angle) % 360
                info = f"B{sid}: {deg:.1f} deg | {velocity:.2f} rad/s"
                cv2.putText(twin_view, info, (10, height - 20 - (sid * 25)), FONT, 0.6, color, 1)
            
            cv2.putText(twin_view, "Digital Twin", (10, 30), FONT, 0.8, (255, 255, 255), 2)
            viewports.append(twin_view)

        video_writer.write(np.hstack(viewports))
        
        # Display Progress
        progress_total = total_frames if total_frames > 0 else "?"
        print(f"\r[Progress] Frame {frame_count}/{progress_total}", end="")

    cap.release()
    video_writer.release()
    csv_handle.close()
    print(f"\n[Done] Outputs saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean Wind Turbine Analysis App")
    parser.add_argument("--input", type=str, required=True, help="Path to input video")
    parser.add_argument("--output", type=str, default="analysis_output.mp4", help="Path to output video")
    parser.add_argument("--model", type=str, default="yolo11n-seg.pt", help="YOLO model path")
    parser.add_argument("--no-seg", action="store_true", help="Hide camera view")
    parser.add_argument("--no-twin", action="store_true", help="Hide digital twin")

    args = parser.parse_args()
    
    print(f"[Init] Loading YOLO model: {args.model}")
    yolo_model = YOLO(args.model)
    
    run_analysis(
        input_path=args.input, 
        output_path=args.output, 
        model=yolo_model, 
        show_seg=not args.no_seg, 
        show_twin=not args.no_twin
    )