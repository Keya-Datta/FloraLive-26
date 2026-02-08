"""
FloraLive Streamlit Application
================================
Interactive installation for generating personalised flowers from body measurements.
Author: Keya Datta
Date: 05/02/2026
"""
import streamlit as st
from PIL import Image
from pathlib import Path
import random
import sys

# Add parent directory to path to import pipeline
sys.path.append(str(Path(__file__).parent.parent.parent))

# Page config
st.set_page_config(
    page_title="FloraLive",
    page_icon="🌸",
    layout="wide"
)

# Load models (do this ONCE at startup)
@st.cache_resource
def load_models():
    """Load YOLO and SD models once."""
    from pipeline import YOLO_MODEL_PATH, SD_DATA_PATH
    from ultralytics import YOLO
    from stable_diffusion_pytorch import model_loader
    
    # Load YOLO
    yolo_model = YOLO(str(YOLO_MODEL_PATH))
    
    # Load SD models
    sd_models = model_loader.preload_models('cpu', model_path=SD_DATA_PATH)
    
    return yolo_model, sd_models

# Load at startup
try:
    yolo_model, sd_models = load_models()
    st.success("Models loaded")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    yolo_model, sd_models = None, None

# Title banner
banner_path = Path("static/FloraTitle3.png")
if banner_path.exists():
    banner = Image.open(banner_path)
    st.image(banner, use_container_width=True)
else:
    st.markdown("# FloraLive")

# Two columns: main canvas (900px) and sidebar (375px)
col_main, col_side = st.columns([2.4, 1], gap="large")

with col_main:
    # Load grass canvas
    grass_path = Path("static/grassy2.png")
    
    if grass_path.exists():
        grass = Image.open(grass_path).convert("RGBA")
        canvas = Image.new("RGB", (900, 550), color=(135, 206, 235))
        canvas.paste(grass, (0, 0), mask=grass)
        
        # Display existing flowers 
        from pipeline import find_flowers, DATA_ROOT
        import numpy as np
        
        flowers = find_flowers()
        
        if flowers:
            # Get grass alpha mask to check valid placement zones
            grass_alpha = np.array(grass.split()[-1])
            
            # Calculate positions (avoiding overlaps)
            placed_positions = []
            
            for flower_info in flowers:
                attempts = 0
                while attempts < 50:  # Try to find valid position
                    # Random position - focus on the visible grass area
                    x = random.randint(100, 800)
                    y = random.randint(150, 500)
                    
                    # Check if on grass (alpha > 128 means it's grass, not sky)
                    if y < grass_alpha.shape[0] and x < grass_alpha.shape[1]:
                        if grass_alpha[y, x] > 128:
                            # Check distance from other flowers (80px minimum)
                            too_close = False
                            for px, py in placed_positions:
                                dist = ((x - px)**2 + (y - py)**2)**0.5
                                if dist < 80:
                                    too_close = True
                                    break
                            
                            if not too_close:
                                # Valid position found!
                                placed_positions.append((x, y))
                                
                                # Load and paste flower
                                flower_img = Image.open(flower_info["flower_path"]).convert("RGB")
                                
                                # Scale based on depth (y position)
                                # Flowers further back (lower y) appear smaller
                                depth = (y - 150) / 350
                                scale = 0.12 + (depth * 0.08)  # 60-100px height range
                                w, h = flower_img.size
                                new_w = int(w * scale)
                                new_h = int(h * scale)
                                flower_img = flower_img.resize((new_w, new_h), Image.LANCZOS)
                                
                                # Paste flower (centred at x, bottom at y)
                                paste_x = x - new_w // 2
                                paste_y = y - new_h
                                canvas.paste(flower_img, (paste_x, paste_y))
                                break
                    
                    attempts += 1
        
        # Display final canvas
        st.image(canvas, use_container_width=True)
        
        # Show flower count
        if flowers:
            st.caption(f"🌸 {len(flowers)} flower{'s' if len(flowers) != 1 else ''} blooming in your garden")
    else:
        st.error("Grass texture not found!")

with col_side:
    # Camera feed
    camera_image = st.camera_input("Strike a pose!", label_visibility="collapsed")
    
    # === Control buttons ===
    st.divider()
    
    col_dl, col_clear = st.columns(2)
    
    with col_dl:
        # Download canvas button
        if st.button("💾", use_container_width=True):
            grass_path = Path("static/grassy2.png")
            if grass_path.exists():
                from pipeline import find_flowers
                import io
                import numpy as np
                
                # Recreate the canvas
                grass = Image.open(grass_path).convert("RGBA")
                download_canvas = Image.new("RGB", (900, 550), color=(135, 206, 235))
                download_canvas.paste(grass, (0, 0), mask=grass)
                
                flowers = find_flowers()
                if flowers:
                    grass_alpha = np.array(grass.split()[-1])
                    placed_positions = []
                    
                    for flower_info in flowers:
                        attempts = 0
                        while attempts < 50:
                            x = random.randint(100, 800)
                            y = random.randint(150, 500)
                            
                            if y < grass_alpha.shape[0] and x < grass_alpha.shape[1]:
                                if grass_alpha[y, x] > 128:
                                    too_close = False
                                    for px, py in placed_positions:
                                        dist = ((x - px)**2 + (y - py)**2)**0.5
                                        if dist < 80:
                                            too_close = True
                                            break
                                    
                                    if not too_close:
                                        placed_positions.append((x, y))
                                        flower_img = Image.open(flower_info["flower_path"]).convert("RGB")
                                        depth = (y - 150) / 350
                                        scale = 0.12 + (depth * 0.08)
                                        w, h = flower_img.size
                                        new_w, new_h = int(w * scale), int(h * scale)
                                        flower_img = flower_img.resize((new_w, new_h), Image.LANCZOS)
                                        paste_x, paste_y = x - new_w // 2, y - new_h
                                        download_canvas.paste(flower_img, (paste_x, paste_y))
                                        break
                            attempts += 1
                
                # Save to downloads folder
                output_path = Path("outputs") / "my_flora_garden.png"
                output_path.parent.mkdir(exist_ok=True)
                download_canvas.save(output_path)
                st.success(f"Saved to {output_path}!")
    
    with col_clear:
        # Clear garden button
        if st.button("🗑️", use_container_width=True):
            from pipeline import DATA_ROOT
            import shutil
            
            if DATA_ROOT.exists():
                # Delete all session folders
                for session_dir in DATA_ROOT.glob("session_*"):
                    shutil.rmtree(session_dir)
                st.success("Garden cleared!")
                st.rerun()
    
    st.divider()
    
    # === Camera processing ===
    if camera_image and yolo_model:
        import io
        import cv2
        import numpy as np
        from pipeline import (
            extract_kps_from_frame, compute_measures, compute_warmth_score,
            phenotype_from_measures, generate_flower, save_session, 
            KP_ORDER, make_session_dir, SD_DATA_PATH
        )
        
        # Prevents re-processing the same image multiple times
        if 'last_processed_image' not in st.session_state:
            st.session_state.last_processed_image = None
        
        # Create a unique hash of the current camera image
        current_hash = hash(camera_image.getvalue())
        
        # Only process if this is a new image
        if st.session_state.last_processed_image != current_hash:
            st.session_state.last_processed_image = current_hash
            
            # Convert Streamlit's camera image bytes to OpenCV BGR format
            bytes_data = camera_image.getvalue()
            nparr = np.frombuffer(bytes_data, np.uint8)
            frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            # Run YOLO pose detection on the frame
            points_xy_norm, points_conf, annotated, results = extract_kps_from_frame(
                frame_bgr, yolo_model, KP_ORDER
            )
            
            if points_xy_norm is not None:
                # Calculate body measurements from keypoints
                measures = compute_measures(points_xy_norm, points_conf, KP_ORDER)
                
                if measures:
                    # Calculate colour warmth from RGB balance
                    warmth = compute_warmth_score(frame_bgr)
                    
                    # Map measurements to flower phenotype traits
                    phenotype = phenotype_from_measures(measures, warmth)
                    
                    # Generate flower using Stable Diffusion
                    flower_img, gen_time = generate_flower(phenotype, sd_models, SD_DATA_PATH)
                    
                    # Create session directory ONCE
                    session_dir = make_session_dir()
                    
                    # Save flower image to the session directory
                    flower_path = session_dir / "flower.png"
                    flower_img.save(flower_path)
                    
                    # Save metadata to SAME session directory
                    h, w = frame_bgr.shape[:2]
                    _, npz_path, json_path = save_session(
                        (h, w), points_xy_norm, points_conf, 
                        measures, phenotype, KP_ORDER,
                        session_dir=session_dir
                    )
                    
                    st.success(f"✨ Flower bloomed in {gen_time:.1f}s! Refresh to see it.")
                    st.session_state.last_processed_image = None
                    
                else:
                    st.error("Could not detect pose. Try again!")
            else:
                st.error("No person detected. Try again!")