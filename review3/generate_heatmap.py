#!/usr/bin/env python3
import os, sys, glob, argparse
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torchvision import transforms

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

EMOTIONS = ['Happy', 'Sad', 'Neutral', 'Angry', 'Surprise', 'Disgust', 'Fear']
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

def find_best_mamba_checkpoint():
    patterns = [
        "saved/model/finetuning/dfew/affectnet7_mamba/ckpts/Pretrain-AffectNet-7.pth/split01_*/checkpoint-best.pth",
        "saved/model/finetuning/dfew/affectnet7_mamba/ckpts/Pretrain-AffectNet-7.pth/split01_*/checkpoint.pth",
        "saved/model/finetuning/dfew/affectnet7_mamba/**/checkpoint-best.pth"
    ]
    for p in patterns:
        m = glob.glob(p, recursive=True)
        if m:
            m.sort(key=os.path.getmtime, reverse=True)
            return m[0]
    return ""

def resolve_input(input_path):
    if os.path.exists(input_path):
        return input_path
    c1 = os.path.join("data/DFEW/video_clips", input_path)
    if os.path.exists(c1):
        return c1
    c2 = os.path.join("data/DFEW/video_clips", f"{input_path}.mp4")
    if os.path.exists(c2):
        return c2
    any_clips = glob.glob("data/DFEW/video_clips/*")
    if any_clips:
        return any_clips[0]
    return input_path

def load_frames(input_path, num_frames=16):
    resolved = resolve_input(input_path)
    if not os.path.exists(resolved):
        raise FileNotFoundError(f"Input path not found: {input_path}")
    if os.path.isdir(resolved):
        img_files = []
        for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp'):
            img_files.extend(glob.glob(os.path.join(resolved, ext)))
        img_files.sort()
        if not img_files:
            raise ValueError(f"No frames in: {resolved}")
        total = len(img_files)
        indices = np.linspace(0, total - 1, num=num_frames).astype(int) if total >= num_frames else list(range(total)) + [total - 1] * (num_frames - total)
        return [Image.open(img_files[i]).convert("RGB") for i in indices], resolved
    ext = os.path.splitext(resolved)[1].lower()
    if ext in ['.mp4', '.avi', '.mov', '.mkv']:
        import cv2
        cap = cv2.VideoCapture(resolved)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = set(np.linspace(0, max(0, total - 1), num=num_frames).astype(int)) if total >= num_frames else set(range(total))
        raw = []
        idx = 0
        while cap.isOpened() and len(raw) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if idx in indices:
                raw.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            idx += 1
        cap.release()
        while len(raw) < num_frames:
            raw.append(raw[-1].copy() if raw else Image.new("RGB", (224, 224), (128, 128, 128)))
        return raw[:num_frames], resolved
    img = Image.open(resolved).convert("RGB")
    return [img.copy() for _ in range(num_frames)], resolved

class GradCAMHook:
    def __init__(self, target_module):
        self.activations = None
        self.gradients = None
        self.hook_fwd = target_module.register_forward_hook(self.save_activation)
        self.hook_bwd = target_module.register_backward_hook(self.save_gradient)
    def save_activation(self, module, inp, out):
        self.activations = out
    def save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]
    def remove(self):
        self.hook_fwd.remove()
        self.hook_bwd.remove()

def generate_heatmaps(model, landmark_model, video_tensor, device):
    target_block = model.blocks[-1]
    hook = GradCAMHook(target_block)
    landmarks = landmark_model(video_tensor)
    logits, _ = model(video_tensor, landmarks)

    probs = F.softmax(logits.float(), dim=-1)[0]
    pred_idx = int(torch.argmax(probs).item())
    pred_conf = probs[pred_idx].item() * 100.0
    pred_emotion = EMOTIONS[pred_idx]

    model.zero_grad()
    score = logits[0, pred_idx]
    score.backward(retain_graph=False)

    acts = hook.activations[:, 1:, :]
    grads = hook.gradients[:, 1:, :]
    hook.remove()

    weights = grads.mean(dim=1, keepdim=True)
    cam = F.relu((acts * weights).sum(dim=-1))
    cam = cam.view(-1, 1, 14, 14)
    cam_resized = F.interpolate(cam, size=(224, 224), mode='bicubic', align_corners=False)
    cam_np = cam_resized.squeeze(1).cpu().detach().numpy()

    norm_cams = []
    for t in range(cam_np.shape[0]):
        c_min, c_max = cam_np[t].min(), cam_np[t].max()
        norm_cams.append((cam_np[t] - c_min) / (c_max - c_min) if c_max > c_min else np.zeros_like(cam_np[t]))
    return np.array(norm_cams), pred_emotion, pred_conf

def apply_colormap_on_image(pil_img, cam_norm):
    try:
        import cv2
        img_np = np.array(pil_img.resize((224, 224)))
        heatmap_uint8 = np.uint8(255 * cam_norm)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        overlay = np.uint8(0.52 * img_np + 0.48 * heatmap_color)
        return img_np, heatmap_color, overlay
    except ImportError:
        cmap = plt.get_cmap('jet')
        heatmap_color = np.uint8(cmap(cam_norm)[:, :, :3] * 255)
        img_np = np.array(pil_img.resize((224, 224)))
        overlay = np.uint8(0.52 * img_np + 0.48 * heatmap_color)
        return img_np, heatmap_color, overlay

def save_visualizations(frames, norm_cams, pred_emotion, pred_conf, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    num_frames = len(frames)
    sample_indices = [0, num_frames // 3, (2 * num_frames) // 3, num_frames - 1]

    # 1. Temporal Heatmap Strip
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), dpi=300)
    for i, idx in enumerate(sample_indices):
        orig, hm, overlay = apply_colormap_on_image(frames[idx], norm_cams[idx])
        axes[i].imshow(overlay)
        axes[i].set_title(f"Frame {idx + 1:02d} / {num_frames:02d}", fontsize=11, weight='bold')
        axes[i].axis('off')
    plt.suptitle(f"S2D-Mamba Spatial Saliency Across Video | Prediction: {pred_emotion} ({pred_conf:.2f}%)",
                 fontsize=13, weight='bold', y=0.98)
    plt.tight_layout()
    strip_path = os.path.join(out_dir, "heatmap_strip.png")
    plt.savefig(strip_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Saved temporal heatmap strip: {strip_path}")

    # 2. Apex Frame Comparison
    apex_idx = int(np.argmax([c.mean() for c in norm_cams]))
    orig, hm, overlay = apply_colormap_on_image(frames[apex_idx], norm_cams[apex_idx])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=300)
    axes[0].imshow(orig)
    axes[0].set_title(f"Original Video Frame (Frame {apex_idx + 1})", fontsize=11, weight='bold')
    axes[0].axis('off')
    axes[1].imshow(hm)
    axes[1].set_title("Grad-CAM Spatial Activation", fontsize=11, weight='bold')
    axes[1].axis('off')
    axes[2].imshow(overlay)
    axes[2].set_title(f"Saliency Overlay: {pred_emotion} ({pred_conf:.2f}%)", fontsize=11, weight='bold')
    axes[2].axis('off')
    plt.suptitle("S2D-Mamba Facial Region Attention Analysis (Layer 11 SSM)", fontsize=13, weight='bold', y=0.98)
    plt.tight_layout()
    comp_path = os.path.join(out_dir, "heatmap_comparison.png")
    plt.savefig(comp_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Saved detailed comparison: {comp_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', '-i', type=str, default="data/DFEW/video_clips/00001")
    parser.add_argument('--checkpoint', '-c', type=str, default="")
    parser.add_argument('--model', '-m', type=str, default="s2d_mamba_base_patch16_224")
    parser.add_argument('--output_dir', '-o', type=str, default="review3")
    parser.add_argument('--device', type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    ckpt = args.checkpoint or find_best_mamba_checkpoint()
    if not ckpt or not os.path.exists(ckpt):
        print(f"[ERROR] Checkpoint not found: '{ckpt}'")
        sys.exit(1)

    frames, resolved_path = load_frames(args.input, num_frames=16)
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
    ])
    video_tensor = torch.stack([transform(f) for f in frames], dim=1).unsqueeze(0).to(args.device)

    from timm.models import create_model
    import model_finetuning
    from landmark import Landmark

    model = create_model(args.model, pretrained=False, num_classes=7, adapter_scale=0.25,
                         head_dropout_ratio=0.5, num_frames=16, in_chans_l=128)
    landmark_model = Landmark("MobileFaceNet")

    chk = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(chk['model'] if 'model' in chk else chk, strict=True)
    model.to(args.device)
    landmark_model.to(args.device)
    model.eval()
    landmark_model.eval()

    norm_cams, emotion, conf = generate_heatmaps(model, landmark_model, video_tensor, args.device)
    save_visualizations(frames, norm_cams, emotion, conf, args.output_dir)

if __name__ == "__main__":
    main()
