"""
FloraLive Pipeline
==================
Core functions for capture, phenotype extraction, and flower generation.
Extracted from notebooks 01, 03, 06.

Author: Keya Datta
Date: 05/02/2026
"""

import time
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel
from ultralytics import YOLO
from stable_diffusion_pytorch import pipeline as sd_pipeline, model_loader


# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "sessions"
SD_DATA_PATH = PROJECT_ROOT / "data"

# YOLO model path
YOLO_MODEL_PATH = PROJECT_ROOT / "models" / "yolov8n-pose.pt"

# Garden settings
GARDEN_WIDTH = 1200
GARDEN_HEIGHT = 800
GRASS_TOP = 250

# Phenotype normalisation ranges
DEFAULT_RANGES = {
    "torso_height": (0.10, 0.45),
    "shoulder_width": (0.15, 0.60),
}


# ============================================================================
# KEYPOINT SCHEMA
# ============================================================================

class GetKeypoint(BaseModel):
    NOSE: int = 0
    LEFT_EYE: int = 1
    RIGHT_EYE: int = 2
    LEFT_EAR: int = 3
    RIGHT_EAR: int = 4
    LEFT_SHOULDER: int = 5
    RIGHT_SHOULDER: int = 6
    LEFT_ELBOW: int = 7
    RIGHT_ELBOW: int = 8
    LEFT_WRIST: int = 9
    RIGHT_WRIST: int = 10
    LEFT_HIP: int = 11
    RIGHT_HIP: int = 12

kp = GetKeypoint()
KP_ORDER = [
    ("NOSE", kp.NOSE), ("LEFT_EYE", kp.LEFT_EYE), ("RIGHT_EYE", kp.RIGHT_EYE),
    ("LEFT_EAR", kp.LEFT_EAR), ("RIGHT_EAR", kp.RIGHT_EAR),
    ("LEFT_SHOULDER", kp.LEFT_SHOULDER), ("RIGHT_SHOULDER", kp.RIGHT_SHOULDER),
    ("LEFT_ELBOW", kp.LEFT_ELBOW), ("RIGHT_ELBOW", kp.RIGHT_ELBOW),
    ("LEFT_WRIST", kp.LEFT_WRIST), ("RIGHT_WRIST", kp.RIGHT_WRIST),
    ("LEFT_HIP", kp.LEFT_HIP), ("RIGHT_HIP", kp.RIGHT_HIP),
]


# ============================================================================
# PHENOTYPE MAPPINGS
# ============================================================================

SPECIES_MAP = {0: "tulip", 1: "iris", 2: "daffodil", 3: "lily"}

COLOUR_MAP = {
    "warm": "warm amber, deep red, and golden tones",
    "neutral": "soft pink, cream, and pale yellow tones",
    "cool": "cool lavender, deep violet, and blue tones"
}

STEM_MAP = {
    "tall": "tall elegant stem with deep emerald green colour",
    "medium": "medium graceful stem with rich green colour",
    "short": "short delicate stem with dark green colour"
}


# ============================================================================
# POSE DETECTION
# ============================================================================

def extract_kps_from_frame(frame_bgr, model, kp_order):
    """
    Run YOLO pose detection on frame.
    Returns: (points_xy_norm, points_conf, annotated_frame, results)
    """
    r = model.predict(frame_bgr, verbose=False)[0]
    
    if r.keypoints is None or len(r.keypoints) == 0:
        return None, None, None, r
    
    # Extract normalised coordinates and confidence scores
    xyn = r.keypoints.xyn.cpu().numpy()
    conf = r.keypoints.conf.cpu().numpy()
    
    # Select person with highest average confidence
    pi = conf.mean(axis=1).argmax()
    
    # Extract keypoints in specified order
    idxs = [idx for (_, idx) in kp_order]
    points_xy_norm = xyn[pi][idxs]
    points_conf = conf[pi][idxs]
    annotated = r.plot()
    
    return points_xy_norm, points_conf, annotated, r


# ============================================================================
# PHENOTYPE EXTRACTION
# ============================================================================

def mid(a, b):
    """Calculate midpoint between two points."""
    return (a + b) / 2.0

def compute_measures(points_xy_norm, points_conf, kp_order, conf_thr=0.3):
    """Calculate body measurements from keypoints."""
    name_to_i = {name: i for i, (name, _) in enumerate(kp_order)}
    
    def ok(name):
        return points_conf[name_to_i[name]] > conf_thr
    
    def pt(name):
        return points_xy_norm[name_to_i[name]]
    
    # Require both shoulders for measurement
    if not (ok("LEFT_SHOULDER") and ok("RIGHT_SHOULDER")):
        return None
    
    ls, rs = pt("LEFT_SHOULDER"), pt("RIGHT_SHOULDER")
    shoulders_mid = mid(ls, rs)
    shoulder_width = float(np.linalg.norm(ls - rs))
    
    # Primary mode: shoulders to hips
    if ok("LEFT_HIP") and ok("RIGHT_HIP"):
        hips_mid = mid(pt("LEFT_HIP"), pt("RIGHT_HIP"))
        torso_height = float(np.linalg.norm(shoulders_mid - hips_mid))
        torso_mode = "shoulders_to_hips"
    # Fallback mode: nose to shoulders
    elif ok("NOSE"):
        torso_height = float(np.linalg.norm(pt("NOSE") - shoulders_mid))
        torso_mode = "nose_to_shoulders_mid"
    else:
        return None
    
    return {
        "shoulder_width_norm": shoulder_width,
        "torso_height_norm": torso_height,
        "torso_mode": torso_mode,
        "conf_thr": conf_thr,
    }

def compute_warmth_score(frame_bgr):
    """Calculate colour warmth from RGB balance."""
    rgb = frame_bgr[..., ::-1].astype(np.float32) / 255.0
    r = float(rgb[..., 0].mean())
    b = float(rgb[..., 2].mean())
    return float(np.tanh(2.5 * (r - b)))

def clamp01(x):
    """Clamp value to [0, 1] range."""
    return float(max(0.0, min(1.0, x)))

def normalise(x, lo, hi):
    """Normalise value from [lo, hi] to [0, 1]."""
    if x is None:
        return None
    return clamp01((x - lo) / max(1e-6, (hi - lo)))

def phenotype_from_measures(measures, warmth, ranges=DEFAULT_RANGES, petal_bins=4):
    """Map measurements to phenotype traits."""
    torso_n = normalise(measures["torso_height_norm"], *ranges["torso_height"])
    shoulder_n = normalise(measures["shoulder_width_norm"], *ranges["shoulder_width"])
    
    # Continuous traits
    stem_length = torso_n if torso_n is not None else 0.5
    leaf_quantity = stem_length
    
    # Discrete species binning
    if shoulder_n is None:
        petal_family = 0
    else:
        petal_family = int(min(petal_bins - 1, max(0, np.floor(shoulder_n * petal_bins))))
    
    return {
        "stem_length": float(stem_length),
        "leaf_quantity": float(leaf_quantity),
        "petal_family": int(petal_family),
        "warmth": float(warmth),
        "petal_bins": int(petal_bins),
    }


# ============================================================================
# PROMPT CONSTRUCTION
# ============================================================================

def build_prompt(phenotype):
    """Construct Stable Diffusion prompt from phenotype."""
    species = SPECIES_MAP[phenotype["petal_family"]]
    
    # Map warmth to colour palette
    if phenotype["warmth"] > 0.3:
        colour = COLOUR_MAP["warm"]
    elif phenotype["warmth"] < -0.3:
        colour = COLOUR_MAP["cool"]
    else:
        colour = COLOUR_MAP["neutral"]
    
    # Map stem length to description
    if phenotype["stem_length"] > 0.7:
        stem = STEM_MAP["tall"]
    elif phenotype["stem_length"] < 0.4:
        stem = STEM_MAP["short"]
    else:
        stem = STEM_MAP["medium"]
    
    prompt = (
        f"single {species} flower with full stem and leaves, oil painting style, "
        f"{stem}, leaves, {colour} petals, "
        f"complete composition showing entire plant from stem base to flower top, "
        f"one flower only, centred with space around edges, "
        f"botanical still life, solid green background, full view"
    )
    
    return prompt


# ============================================================================
# FLOWER GENERATION
# ============================================================================

def generate_flower(phenotype, sd_models, data_path, device='mps'):
    """
    Generate flower from phenotype using Stable Diffusion.
    Returns: (PIL.Image, generation_time_seconds)
    """
    prompt = build_prompt(phenotype)
    
    uncond_prompt = (
        "multiple flowers, bouquet, arrangement, bunch of flowers, "
        "scene, gradient background, textured background, dark background, "
        "cropped, cut off, out of frame, zoomed in, close up, partial flower, "
        "person, face, human, body, hands, skin, "
        "text, watermark, low quality, blurry, deformed, "
        "plant pots, vase"
    )
    
    start_time = time.time()
    stable_diffusion = sd_pipeline.Pipeline()
    image = stable_diffusion.generate(
        prompts=[prompt],
        uncond_prompts=[uncond_prompt],
        do_cfg=True,
        cfg_scale=7.5,
        height=512, width=512,
        sampler="k_lms",
        n_inference_steps=20,
        models=sd_models,
        device=device,
        idle_device='cpu',
        model_path=data_path
    )[0]
    elapsed = time.time() - start_time
    
    return image, elapsed


# ============================================================================
# SESSION MANAGEMENT
# ============================================================================

def make_session_dir():
    """Create new session directory with auto-incrementing ID."""
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    existing = sorted(DATA_ROOT.glob("session_*"))
    
    if not existing:
        next_id = 1
    else:
        last_id = int(existing[-1].name.split("_")[1])
        next_id = last_id + 1
    
    session_dir = DATA_ROOT / f"session_{next_id:04d}"
    session_dir.mkdir(parents=True, exist_ok=False)
    return session_dir

def save_session(frame_shape_hw, points_xy_norm, points_conf, measures, phenotype, kp_order, session_dir=None):
    """
    Save session data (keypoints + metadata).
    If session_dir is provided, saves to that directory.
    If session_dir is None, creates a new session directory.
    """
    if session_dir is None:
        session_dir = make_session_dir()
    
    npz_path = session_dir / "capture_keypoints.npz"
    json_path = session_dir / "capture_meta.json"
    
    # Save keypoints as compressed numpy array
    np.savez_compressed(
        npz_path,
        frame_shape_hw=np.array(frame_shape_hw, dtype=np.int32),
        points_xy_norm=np.array(points_xy_norm, dtype=np.float32),
        points_conf=np.array(points_conf, dtype=np.float32),
        kp_names=np.array([name for name, _ in kp_order]),
    )
    
    # Save phenotype and measurements as JSON
    meta = {
        "ts": time.time(),
        "frame_shape_hw": list(frame_shape_hw),
        "measures": measures,
        "phenotype": phenotype,
    }
    json_path.write_text(json.dumps(meta, indent=2))
    return session_dir, npz_path, json_path


# ============================================================================
# GARDEN COMPOSITION
# ============================================================================

def create_background(grass_texture_path=None):
    """
    Create garden with organic grass shape or fallback to procedural generation.
    """
    if grass_texture_path and Path(grass_texture_path).exists():
        # Load organic grass PNG
        grass = Image.open(grass_texture_path).convert("RGBA")
        
        # Create canvas with sky
        canvas = Image.new("RGB", (GARDEN_WIDTH, GARDEN_HEIGHT), color=(135, 206, 235))
        
        # Paste grass with transparency
        canvas.paste(grass, (0, 0), mask=grass)
        
        return canvas
    else:
        # Fallback: procedural grass generation
        canvas = Image.new("RGB", (GARDEN_WIDTH, GARDEN_HEIGHT))
        draw = ImageDraw.Draw(canvas)
        
        # Sky gradient
        for y in range(GRASS_TOP):
            t = y / GRASS_TOP
            r = int(70 + t * 60)
            g = int(130 + t * 70)
            b = int(180 + t * 55)
            draw.line([(0, y), (GARDEN_WIDTH, y)], fill=(r, g, b))
        
        # Grass area
        for y in range(GRASS_TOP, GARDEN_HEIGHT):
            t = (y - GRASS_TOP) / (GARDEN_HEIGHT - GRASS_TOP)
            r = int(60 - t * 10)
            g = int(120 - t * 15)
            b = int(50 - t * 10)
            draw.line([(0, y), (GARDEN_WIDTH, y)], fill=(r, g, b))
        
        return canvas

def calculate_positions(num_flowers, seed=42):
    """Calculate positions on organic grass terrain."""
    import random
    random.seed(seed)
    positions = []
    
    for i in range(num_flowers):
        # Place only on grass area
        x = random.randint(150, GARDEN_WIDTH - 150)
        y = random.randint(GARDEN_HEIGHT // 3, GARDEN_HEIGHT - 100)
        
        # Natural depth scaling
        depth = (y - GARDEN_HEIGHT // 3) / (GARDEN_HEIGHT * 2 / 3)
        scale = 0.25 + (depth * 0.6)
        
        positions.append({"x": x, "y": y, "scale": scale, "depth": y})
    
    # Sort by depth for proper layering
    positions.sort(key=lambda p: p['depth'])
    return positions

def compose_garden_with_shadows(flower_list, positions, grass_texture_path=None):
    """Composite all flowers onto garden background."""
    garden = create_background(grass_texture_path)
    
    for flower_info, pos in zip(flower_list, positions):
        flower_img = Image.open(flower_info["flower_path"]).convert("RGB")
        w, h = flower_img.size
        new_w, new_h = int(w * pos["scale"]), int(h * pos["scale"])
        flower_img = flower_img.resize((new_w, new_h), Image.LANCZOS)
        paste_x, paste_y = pos["x"] - new_w // 2, pos["y"] - new_h
        
        # Add shadow
        shadow = Image.new("RGBA", (new_w, 20), (0, 0, 0, 80))
        garden.paste(shadow, (paste_x, pos["y"] + 5), mask=shadow)
        
        # Paste flower
        garden.paste(flower_img, (paste_x, paste_y))
    
    return garden

def find_flowers():
    """Find all sessions with generated flowers."""
    if not DATA_ROOT.exists():
        return []
    
    flowers = []
    for s in sorted(DATA_ROOT.glob("session_*")):
        flower_path = s / "flower.png"
        meta_path = s / "capture_meta.json"
        
        if flower_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            flowers.append({
                "session_id": s.name,
                "flower_path": flower_path,
                "phenotype": meta["phenotype"],
                "timestamp": meta.get("ts", 0)
            })
    
    return flowers