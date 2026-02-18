import pandas as pd
import numpy as np
import cv2
import math
import argparse
import os

def run_simulation(csv_path, output_path=None, fps=30):
    """
    Reads a turbine analysis CSV and renders a playback video of the blade states.
    """
    # 1. Load Data
    print(f"[SIM] Loading logs from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Identify blade columns dynamically
    # B1_Theta_Rad, B1_Omega_RadS, B2...
    blade_cols = [c for c in df.columns if "_Angle_Rad" in c]
    n_blades = len(blade_cols)
    print(f"[SIM] Detected {n_blades} blades based on CSV columns.")

    # 2. Setup Visualization
    W, H = 640, 640
    hub_pos = (W // 2, H // 2)
    blade_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)] # R, G, B
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # 3. Handle Output Path
    if output_path is None:
        output_path = csv_path.replace("_data.csv", "_simulation.mp4")
    elif os.path.isdir(output_path) or output_path.endswith(os.sep):
        # If a directory is provided, create a filename based on the CSV name
        base_name = os.path.basename(csv_path)
        name = base_name.replace("_data.csv", "")
        output_path = os.path.join(output_path, f"{name}_simulation.mp4")
    
    # Video Writer setup
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
    if not out.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    if not out.isOpened():
        print(f"[ERROR] Could not open VideoWriter at: {output_path}")
        return

    print(f"[SIM] Rendering simulation to: {output_path}")

    # 4. Process Frames
    for idx, row in df.iterrows():
        # Create black canvas
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        
        # Draw Header info
        time_val = row['Time']
        cv2.putText(frame, f"Playback Time: {time_val:.2f}s", (20, 40), font, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Draw Hub
        cv2.circle(frame, hub_pos, 10, (255, 255, 255), -1)
        
        # Draw Blades
        for i in range(1, n_blades + 1):
            theta_col = f"Blade{i}_Angle_Rad"
            omega_col = f"Blade{i}_Velocity_RadS"
            
            # Ensure columns exist in the CSV before accessing
            if theta_col not in row or omega_col not in row:
                continue

            theta = row[theta_col]
            omega = row[omega_col]
            
            # Skip if NaN (blade not tracked/active)
            if pd.isna(theta):
                continue
                
            color = blade_colors[(i-1) % len(blade_colors)]
            radius = 200
            
            # Calculate coordinates
            end_x = int(hub_pos[0] + radius * math.cos(theta))
            end_y = int(hub_pos[1] + radius * math.sin(theta))
            
            
            # Draw Blade line
            cv2.line(frame, hub_pos, (end_x, end_y), color, 4, cv2.LINE_AA)
            
            # Draw Labels
            deg = math.degrees(theta) % 360
            label = f"Blade{i}: {deg:.1f}deg | {omega:.2f} rad/s"
            
            # Label at end of blade
            cv2.putText(frame, f"Blade{i}", (end_x + 5, end_y), font, 0.6, color, 2)
            
            # Label in stats list (Bottom Left)
            y_offset = H - 20 - (i * 25)
            cv2.putText(frame, label, (20, y_offset), font, 0.6, color, 1, cv2.LINE_AA)
            
        out.write(frame)
        
        if idx % 100 == 0:
            print(f"\r[SIM] Progress: {idx}/{len(df)} frames", end="")

    out.release()
    print(f"\n[SIM] Done. Video saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay Wind Turbine state from CSV logs")
    parser.add_argument("--csv", type=str, required=True, help="Path to the _data.csv file")
    parser.add_argument("--output", type=str, help="Optional output mp4 path")
    parser.add_argument("--fps", type=float, default=30.0, help="Output video FPS")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.csv):
        print(f"[ERROR] CSV file not found: {args.csv}")
    else:
        run_simulation(args.csv, args.output, args.fps)