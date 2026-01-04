import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
import argparse

# Import your models
try:
    from ref_exposure_combine_clean import DecomYUVScaleNetSplit as RefIENet
    from test_flow_sample_refine_res_clean import DecomNet_attention as RefATNet
    from PWCNet import PWCDCNet, PWCDCNetCPU
except ImportError as e:
    print(f"[ERROR] Import failed: {e}")
    exit()

# Helper Functions
def rgb2yuv(image):
    # ... (代码不变)
    r, g, b = image[:, 0, :, :], image[:, 1, :, :], image[:, 2, :, :]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.14713 * r - 0.28886 * g + 0.436 * b
    v = 0.615 * r - 0.51499 * g - 0.10001 * b
    return torch.stack([y, u, v], dim=1)

def yuv2rgb(image):
    # ... (代码不变)
    y, u, v = image[:, 0, :, :], image[:, 1, :, :], image[:, 2, :, :]
    r = y + 1.13983 * v
    g = y - 0.39465 * u - 0.58060 * v
    b = y + 2.03211 * u
    return torch.stack([r, g, b], dim=1)

def load_img(path, size=(512, 512)):
    # ... (代码不变)
    img = Image.open(path).convert('RGB')
    if size:
        img = img.resize(size, Image.BICUBIC)
    img = np.array(img).astype(np.float32).transpose(2, 0, 1) / 255.0
    return torch.from_numpy(img).unsqueeze(0)

def flow_to_color(flow):
    # ... (代码不变)
    try:
        import cv2
    except ImportError:
        return np.zeros((flow.shape[2], flow.shape[3], 3), dtype=np.uint8)
    h, w = flow.shape[2:]
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 2] = 255
    flow_np = flow.squeeze().cpu().numpy()
    mag, ang = cv2.cartToPolar(flow_np[0], flow_np[1])
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return rgb

def tensor2img(tensor):
    # ... (代码不变)
    return tensor.squeeze().cpu().permute(1, 2, 0).numpy()

def calculate_psnr(img1, img2):
    # ... (代码不变)
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0: return float('inf')
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

# ==========================================
# Main Analysis Logic
# ==========================================
def analyze(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # === 🔴 修改点 1：创建结果文件夹 ===
    results_dir = "analysis_results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        print(f"[INFO] Created directory: {results_dir}")

    # ... (模型加载部分不变)
    net_ie = RefIENet().to(device)
    net_at = RefATNet().to(device)
    try:
        net_flow = PWCDCNet().to(device)
    except:
        net_flow = PWCDCNetCPU().to(device)
    net_ie.load_state_dict(torch.load(args.ckpt_ie, map_location=device))
    net_at.load_state_dict(torch.load(args.ckpt_at, map_location=device))
    net_ie.eval(); net_at.eval(); net_flow.eval()

    # ... (图片加载部分不变)
    input_rgb_orig = load_img(args.input).to(device)
    input_rgb = input_rgb_orig * args.light_ratio
    ref_rgb = load_img(args.ref).to(device)
    ref_mono = (ref_rgb[:, 0:1] * 0.299 + ref_rgb[:, 1:2] * 0.587 + ref_rgb[:, 2:3] * 0.114)
    gt_rgb = load_img(args.gt).to(device)

    # ... (推理流程不变)
    with torch.no_grad():
        enhanced_yuv, _ = net_ie(rgb2yuv(input_rgb), ref_mono)
        enhanced_rgb = yuv2rgb(enhanced_yuv).clamp(0, 1)
        pwc_input = torch.cat([enhanced_rgb, ref_rgb], dim=1)
        flows = net_flow(pwc_input)
        flow_final = flows[0] if isinstance(flows, (list, tuple)) else flows
        _, _, h, w = enhanced_rgb.size()
        upsampled_flow = F.interpolate(flow_final, size=(h, w), mode='bilinear', align_corners=False)
        upsampled_flow *= (w / flow_final.size(3))
        warp_rgb = net_flow.warp(enhanced_rgb, upsampled_flow)
        refined_rgb, attention_mask = net_at(enhanced_rgb, warp_rgb, ref_mono, output_mask=True)
        refined_rgb = refined_rgb.clamp(0, 1)
        output_without_fusion = warp_rgb.clamp(0, 1)
    
    psnr_val = calculate_psnr(refined_rgb, gt_rgb).item()
    print(f"\n[METRIC] For light_ratio={args.light_ratio}, PSNR is: {psnr_val:.4f} dB")

    # ... (可视化绘图部分不变)
    print("[INFO] Generating visualization...")
    plt.figure(figsize=(20, 10))
    # ... (subplot 逻辑不变)
    plt.subplot(2, 4, 1); plt.title("Input (Darkened)"); plt.imshow(tensor2img(input_rgb)); plt.axis('off')
    plt.subplot(2, 4, 2); plt.title("Reference"); plt.imshow(tensor2img(ref_rgb)); plt.axis('off')
    plt.subplot(2, 4, 3); plt.title("[1] Optical Flow"); plt.imshow(flow_to_color(upsampled_flow)); plt.axis('off')
    plt.subplot(2, 4, 4); plt.title("[1] Warp Result (Alignment)"); plt.imshow(tensor2img(warp_rgb)); plt.axis('off')
    plt.subplot(2, 4, 5); plt.title("[2] W/O FusionNet (Artifacts)"); plt.imshow(tensor2img(output_without_fusion)); plt.axis('off')
    plt.subplot(2, 4, 6); plt.title("Attention Mask"); plt.imshow(tensor2img(attention_mask), cmap='hot'); plt.axis('off')
    final_title = f"With FusionNet (Final)\nPSNR: {psnr_val:.2f} dB"
    plt.subplot(2, 4, 7); plt.title(final_title); plt.imshow(tensor2img(refined_rgb)); plt.axis('off')
    plt.subplot(2, 4, 8); plt.title("Ground Truth"); plt.imshow(tensor2img(gt_rgb)); plt.axis('off')
    plt.suptitle(f"[3] Light Ratio: {args.light_ratio}", fontsize=16)
    
    # === 🔴 修改点 2：修改保存路径 ===
    save_filename = f"analysis_light_{args.light_ratio}.png"
    save_path = os.path.join(results_dir, save_filename) # 拼接到新文件夹

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path)
    print(f"[SUCCESS] Analysis image saved: {save_path}")

if __name__ == '__main__':
    # ... (argparse 和 try/except 不变)
    try:
        import cv2
    except ImportError:
        exit()
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_ie', type=str, default='./ckpt/RefIE_FULL/RefIE_epoch99.pkl')
    parser.add_argument('--ckpt_at', type=str, default='./ckpt/RefAT_from_val/RefAT_epoch49.pkl')
    parser.add_argument('--input', type=str, default='/home/undergraduate/VC_ZhengShangjun/FlyingThings3D_subset/val/image_clean/left/0000006.png')
    parser.add_argument('--ref', type=str, default='/home/undergraduate/VC_ZhengShangjun/FlyingThings3D_subset/val/image_clean/right/0000006.png')
    parser.add_argument('--gt', type=str, default='/home/undergraduate/VC_ZhengShangjun/FlyingThings3D_subset/val/image_clean/left/0000006.png')
    parser.add_argument('--light_ratio', type=float, default=0.2)
    args = parser.parse_args()
    analyze(args)

