import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
import argparse

# 导入你的模型
try:
    from ref_SR_deshape_clean import HDRNetwoBN as RefSRNet
except ImportError as e:
    print(f"[ERROR] Import failed: {e}")
    exit()

# RGB to YUV
def rgb2yuv(image):
    r, g, b = image[:, 0, :, :], image[:, 1, :, :], image[:, 2, :, :]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.14713 * r - 0.28886 * g + 0.436 * b
    v = 0.615 * r - 0.51499 * g - 0.10001 * b
    return torch.stack([y, u, v], dim=1)

def analyze_uv(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[INFO] Running UV channel analysis on {device}...")

    # 1. 加载模型
    model = RefSRNet(inc=3, outc=3).to(device)
    if not os.path.exists(args.ckpt):
        print(f"[ERROR] Checkpoint not found: {args.ckpt}")
        return
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    # 2. 加载图片
    try:
        to_tensor = transforms.ToTensor()
        lr_pil = Image.open(args.lr_path).convert('RGB')
        hr_pil = Image.open(args.hr_path).convert('RGB')
        lr_tensor = to_tensor(lr_pil).unsqueeze(0).to(device)
        hr_tensor = to_tensor(hr_pil).unsqueeze(0).to(device)
    except FileNotFoundError as e:
        print(f"[ERROR] Image not found: {e}")
        return

    # 3. 推理
    with torch.no_grad():
        sr_tensor = model(lr_tensor, hr_tensor).clamp(0, 1)

    # 4. 转换为 YUV 并提取 U, V
    lr_yuv = rgb2yuv(lr_tensor)
    sr_yuv = rgb2yuv(sr_tensor)
    gt_yuv = rgb2yuv(hr_tensor)

    # 5. 可视化
    fig, axs = plt.subplots(2, 3, figsize=(18, 9))
    fig.suptitle('UV Channel Analysis (Before vs. After Super-Resolution)', fontsize=16)

    def plot_channel(ax, data, title):
        data_np = data.squeeze().cpu().numpy()
        data_norm = (data_np - data_np.min()) / (data_np.max() - data_np.min() + 1e-8)
        im = ax.imshow(data_norm, cmap='viridis')
        ax.set_title(title)
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 绘制 U 通道
    plot_channel(axs[0, 0], lr_yuv[:, 1, :, :], 'Input LR (U Channel)')
    plot_channel(axs[0, 1], sr_yuv[:, 1, :, :], 'Output SR (U Channel)')
    plot_channel(axs[0, 2], gt_yuv[:, 1, :, :], 'Ground Truth HR (U Channel)')

    # 绘制 V 通道
    plot_channel(axs[1, 0], lr_yuv[:, 2, :, :], 'Input LR (V Channel)')
    plot_channel(axs[1, 1], sr_yuv[:, 2, :, :], 'Output SR (V Channel)')
    plot_channel(axs[1, 2], gt_yuv[:, 2, :, :], 'Ground Truth HR (V Channel)')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    save_path = "analysis_uv_channels.png"
    plt.savefig(save_path)
    print(f"[SUCCESS] UV channel analysis saved to: {save_path}")

if __name__ == '__main__':
    # 确保你有 transforms
    try:
        import torchvision.transforms as transforms
    except ImportError:
        print("[ERROR] Please install torchvision: pip install torchvision")
        exit()
        
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default='./ckpt/RefSR_Full/RefSR_epoch99.pkl', help='Path to RefSR .pkl model weight')
    parser.add_argument('--lr_path', type=str, default='../DIV2K/DIV2K_valid_LR_bicubic/X4/0801x4.png', help='Path to Low-Res input image')
    parser.add_argument('--hr_path', type=str, default='../DIV2K/DIV2K_valid_HR/0801.png', help='Path to High-Res ground truth image')
    args = parser.parse_args()
    
    analyze_uv(args)


