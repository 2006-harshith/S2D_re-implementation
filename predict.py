#!/usr/bin/env python3
"""
================================================================================
                    S2D / S2D-MAMBA EMOTION PREDICTION INFERENCE
================================================================================
Predicts facial expressions from:
  1. A DFEW clip ID (e.g. 00001 or 02522)
  2. A directory of image frames (e.g., data/DFEW/video_clips/00001/)
  3. A video file (.mp4, .avi, .mov, .mkv)
  4. A single face image (.jpg, .png)

Outputs:
  - Winning predicted emotion with confidence %
  - Full breakdown of scores (logits & probabilities) across all 7 emotions
  - Formatted terminal confidence bar chart
================================================================================
"""

import os
import sys
import glob
import argparse
import json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

# ==============================================================================
# ✏️ CONFIGURATION: EDIT THESE LINES TO SPECIFY DEFAULT INPUT & MODEL
# ==============================================================================
# Line 32: Default input path (Change this to any video file, folder, or image!)
DEFAULT_INPUT = "data/DFEW/video_clips/00001"

# Line 35: Default model architecture ("s2d_mamba_base_patch16_224" or "s2d_base_patch16_224")
DEFAULT_MODEL = "s2d_mamba_base_patch16_224"

# Line 38: Checkpoint path (Leave empty "" to automatically find the best checkpoint)
DEFAULT_CHECKPOINT = ""
# ==============================================================================

# DFEW 7 Emotion Classes
EMOTIONS = [
    'Happy',     # 0
    'Sad',       # 1
    'Neutral',   # 2
    'Angry',     # 3
    'Surprise',  # 4
    'Disgust',   # 5
    'Fear'       # 6
]

EMOJI_MAP = {
    'Happy': '😄 Happy',
    'Sad': '😢 Sad',
    'Neutral': '😐 Neutral',
    'Angry': '😠 Angry',
    'Surprise': '😲 Surprise',
    'Disgust': '🤢 Disgust',
    'Fear': '😨 Fear'
}

# ImageNet normalization used during S2D pretraining & finetuning
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


def find_best_checkpoint(model_name="s2d_mamba_base_patch16_224"):
    """Auto-detect the best available checkpoint in saved/ directories."""
    candidates = []
    
    if "mamba" in model_name.lower():
        candidates.extend([
            "saved/model/finetuning/dfew/affectnet7_mamba/ckpts/Pretrain-AffectNet-7.pth/split01_*/checkpoint-best.pth",
            "saved/model/finetuning/dfew/affectnet7_mamba/ckpts/Pretrain-AffectNet-7.pth/split01_*/checkpoint.pth",
            "saved/model/finetuning/dfew/affectnet7_mamba/**/checkpoint-best.pth",
            "saved/model/finetuning/dfew/affectnet7_mamba/**/checkpoint.pth"
        ])
    else:
        candidates.extend([
            "saved/model/finetuning/dfew/affectnet7/ckpts/Pretrain-AffectNet-7.pth/split01_*/checkpoint-best.pth",
            "saved/model/finetuning/dfew/affectnet7/ckpts/Pretrain-AffectNet-7.pth/split01_*/checkpoint.pth",
            "saved/model/finetuning/dfew/affectnet7/**/checkpoint-best.pth"
        ])

    for pattern in candidates:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            matches.sort(key=os.path.getmtime, reverse=True)
            return matches[0]

    all_ckpts = glob.glob("saved/**/*.pth", recursive=True)
    if all_ckpts:
        all_ckpts.sort(key=os.path.getmtime, reverse=True)
        return all_ckpts[0]
        
    return None


def resolve_input_path(input_path):
    """Resolves clip IDs, relative paths, and checks file existence."""
    if os.path.exists(input_path):
        return input_path

    dfew_clip_dir = os.path.join("data/DFEW/video_clips", input_path)
    if os.path.exists(dfew_clip_dir):
        return dfew_clip_dir

    dfew_clip_file = os.path.join("data/DFEW/video_clips", f"{input_path}.mp4")
    if os.path.exists(dfew_clip_file):
        return dfew_clip_file

    raise FileNotFoundError(f"Could not find input at '{input_path}' (also checked '{dfew_clip_dir}')")


def load_input_frames(input_path, num_frames=16):
    """Loads 16 uniformly sampled RGB PIL Image frames from folder, video, or image."""
    resolved_path = resolve_input_path(input_path)
    
    # CASE 1: Directory of frames
    if os.path.isdir(resolved_path):
        img_extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.PNG')
        frame_files = []
        for ext in img_extensions:
            frame_files.extend(glob.glob(os.path.join(resolved_path, ext)))
        frame_files = sorted(frame_files)

        if not frame_files:
            raise ValueError(f"No image frames found in directory: {resolved_path}")

        total = len(frame_files)
        if total >= num_frames:
            indices = np.linspace(0, total - 1, num=num_frames).astype(int)
        else:
            indices = list(range(total))
            while len(indices) < num_frames:
                indices.append(indices[-1])
            indices = np.array(indices)

        frames = [Image.open(frame_files[idx]).convert("RGB") for idx in indices]
        source_type = f"Frame Directory ({total} total frames)"
        return frames, source_type, resolved_path

    # CASE 2: Single Image File
    ext = os.path.splitext(resolved_path)[1].lower()
    if ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        img = Image.open(resolved_path).convert("RGB")
        frames = [img.copy() for _ in range(num_frames)]
        source_type = "Single Image (duplicated across 16 frames)"
        return frames, source_type, resolved_path

    # CASE 3: Video File (.mp4, .avi, .mov, .mkv)
    try:
        import cv2
    except ImportError:
        raise ImportError("opencv-python is required to load video files. Please run: pip install opencv-python")

    cap = cv2.VideoCapture(resolved_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {resolved_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    raw_frames = []
    
    if total_frames >= num_frames:
        target_indices = set(np.linspace(0, total_frames - 1, num=num_frames).astype(int))
        curr_idx = 0
        while cap.isOpened() and len(raw_frames) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if curr_idx in target_indices:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                raw_frames.append(Image.fromarray(frame_rgb))
            curr_idx += 1
    else:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            raw_frames.append(Image.fromarray(frame_rgb))

    cap.release()

    if not raw_frames:
        raise ValueError(f"Could not extract any frames from: {resolved_path}")

    while len(raw_frames) < num_frames:
        raw_frames.append(raw_frames[-1].copy())

    frames = raw_frames[:num_frames]
    source_type = f"Video File ({total_frames} frames detected)"
    return frames, source_type, resolved_path


def preprocess_frames(pil_frames, crop_size=224):
    """Transforms PIL frames into normalized PyTorch tensor (1, 3, 16, 224, 224)."""
    transform = transforms.Compose([
        transforms.Resize((crop_size, crop_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
    ])

    tensor_list = [transform(f) for f in pil_frames]
    video_tensor = torch.stack(tensor_list, dim=1)
    video_tensor = video_tensor.unsqueeze(0)
    return video_tensor


def load_s2d_model(model_name, checkpoint_path, device):
    """Initializes model and landmark extractor, then loads weights."""
    from timm.models import create_model
    import model_finetuning
    from landmark import Landmark

    print("-" * 75)
    print(f"Loading Model Architecture : {model_name}")
    print(f"Loading Checkpoint Weights : {checkpoint_path}")
    print(f"Execution Device           : {device.upper()}")
    print("-" * 75)

    model = create_model(
        model_name,
        pretrained=False,
        num_classes=7,
        adapter_scale=0.25,
        head_dropout_ratio=0.5,
        num_frames=16,
        in_chans_l=128
    )

    landmark_model = Landmark("MobileFaceNet")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_state = checkpoint['model'] if 'model' in checkpoint else checkpoint
    
    model.load_state_dict(model_state, strict=True)
    epoch_trained = checkpoint.get('epoch', 'Unknown')
    print(f"Loaded weights successfully! (Trained epoch: {epoch_trained})")

    model.to(device)
    landmark_model.to(device)
    model.eval()
    landmark_model.eval()

    return model, landmark_model, epoch_trained


@torch.no_grad()
def predict_emotion(input_path, model_name=DEFAULT_MODEL, checkpoint_path="", device=None):
    """Runs complete end-to-end inference and displays formatted results."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if not checkpoint_path:
        checkpoint_path = find_best_checkpoint(model_name)
        if not checkpoint_path:
            raise FileNotFoundError(
                f"No checkpoint found for '{model_name}'. Please specify --checkpoint <path>."
            )

    print(f"\n[1/3] Reading input data...")
    frames, source_type, resolved_path = load_input_frames(input_path, num_frames=16)
    print(f"  Source : {resolved_path}")
    print(f"  Type   : {source_type}")
    print(f"  Frames : Extracted {len(frames)} frames for temporal modeling.")

    print(f"[2/3] Preprocessing 16 frames (224x224 RGB, ImageNet normalization)...")
    video_tensor = preprocess_frames(frames, crop_size=224).to(device)

    print(f"[3/3] Initializing models on {device.upper()}...")
    model, landmark_model, epoch_info = load_s2d_model(model_name, checkpoint_path, device)

    with torch.cuda.amp.autocast(enabled=(device == "cuda")):
        landmarks = landmark_model(video_tensor)
        logits, _ = model(video_tensor, landmarks)

    probs = F.softmax(logits.float(), dim=-1)[0].cpu().numpy()
    logits_np = logits.float()[0].cpu().numpy()
    pred_idx = int(np.argmax(probs))
    pred_emotion = EMOTIONS[pred_idx]
    pred_confidence = probs[pred_idx] * 100.0

    print("\n" + "=" * 75)
    print("                     S2D EMOTION PREDICTION REPORT")
    print("=" * 75)
    print(f"Input Location     : {resolved_path}")
    print(f"Detected Format    : {source_type}")
    print(f"Model Architecture : {model_name}")
    print(f"Checkpoint         : {checkpoint_path}")
    print("-" * 75)
    print(f" 🏆 PREDICTED EMOTION :  {EMOJI_MAP.get(pred_emotion, pred_emotion).upper()}")
    print(f" 🎯 CONFIDENCE        :  {pred_confidence:.2f}%")
    print("-" * 75)
    print("                CONFIDENCE BREAKDOWN ACROSS ALL 7 EMOTIONS")
    print("-" * 75)
    print(f"{'Idx':<4} {'Emotion':<12} {'Confidence':>12} {'Logit Score':>14}   {'Distribution Bar':<28}")
    print("-" * 75)

    bar_width = 25
    for idx, (emo, p, logit) in enumerate(zip(EMOTIONS, probs, logits_np)):
        pct = p * 100.0
        filled = int(round(p * bar_width))
        bar = "█" * filled + "░" * (bar_width - filled)
        marker = " ◄ [WINNER]" if idx == pred_idx else ""
        print(f"[{idx}]  {emo:<12} {pct:>11.2f}% {logit:>14.3f}   |{bar}|{marker}")

    print("=" * 75 + "\n")

    result = {
        "predicted_emotion": pred_emotion,
        "confidence": float(pred_confidence),
        "class_id": pred_idx,
        "input_path": resolved_path,
        "model": model_name,
        "checkpoint": checkpoint_path,
        "probabilities": {emo: float(probs[i]) for i, emo in enumerate(EMOTIONS)},
        "logits": {emo: float(logits_np[i]) for i, emo in enumerate(EMOTIONS)}
    }
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Predict Facial Emotion using S2D / S2D-Mamba",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=DEFAULT_INPUT,
        help="Path to video file (.mp4), folder of frames, single face image, or DFEW clip ID"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=DEFAULT_MODEL,
        choices=["s2d_mamba_base_patch16_224", "s2d_base_patch16_224"],
        help="Model architecture"
    )
    parser.add_argument(
        "--checkpoint", "-c",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help="Path to .pth checkpoint. If omitted, auto-finds best checkpoint in saved/"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on (cuda or cpu)"
    )
    parser.add_argument(
        "--save_json",
        type=str,
        default="",
        help="Optional path to save predictions as a JSON file"
    )
    args = parser.parse_args()

    result = predict_emotion(
        input_path=args.input,
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        device=args.device
    )

    if args.save_json:
        with open(args.save_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved full prediction JSON to: {args.save_json}")


if __name__ == "__main__":
    main()
