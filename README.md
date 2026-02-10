# FloraLive

Interactive generative art installation that transforms human body measurements into unique botanical artwork.

## Overview

FloraLive uses computer vision and generative AI to create personalised flowers. Stand in front of the camera, strike a pose, and watch as your body measurements are translated into a unique flower that blooms in a shared digital garden.

**Pipeline:**
1. **Pose Detection** - YOLOv8 extracts body keypoints
2. **Phenotype Extraction** - Measurements mapped to flower traits
3. **Flower Generation** - Stable Diffusion creates unique botanical art
4. **Garden Composition** - Flowers placed in shared garden space

## Setup

### Requirements
- Python 3.10+
- 8GB RAM (16GB recommended)
- ~5GB disk space for models
- Apple Silicon (MPS), CUDA GPU, or CPU

### Installation

1. Clone repository:
```bash
git clone https://github.com/[your-username]/flora
cd flora
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download models:
   - **YOLOv8-Pose**: Download `yolov8n-pose.pt` from [Ultralytics](https://github.com/ultralytics/ultralytics)
   - Place in `models/yolov8n-pose.pt`
   
   - **Stable Diffusion v1.4**: Download weights from [Hugging Face](https://huggingface.co/CompVis/stable-diffusion-v1-4)
   - Place checkpoint files in `data/ckpt/`

4. Run application:
```bash
streamlit run src/streamlit_app/app.py
```

## Project Structure
```
flora/
├── data/
│   ├── sessions/          # Generated sessions (gitignored)
│   ├── ckpt/             # SD weights (gitignored)
│   ├── vocab.json        # CLIP tokenizer
│   └── merges.txt        # CLIP tokenizer
├── models/
│   └── yolov8n-pose.pt   # YOLO weights (gitignored)
├── src/
│   ├── notebooks/        # Development notebooks
│   └── streamlit_app/
│       ├── app.py        # Main application
│       ├── pipeline.py   # Core pipeline
│       └── static/       # UI assets
├── requirements.txt
└── README.md
```

## Usage

1. Launch the application
2. Position yourself in front of the camera
3. Strike a pose and capture
4. Wait 60-90 seconds for your flower to generate
5. Refresh page to see your flower in the garden

**Controls:**
- 💾 Save Garden - Download current garden as PNG
- 🗑️ Clear Garden - Remove all flowers and start fresh

## Author

Keya Datta  
Computer Science BSc - AI + Intelligent Systems  
February 2026