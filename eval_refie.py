import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import os
import math

# 导入你的模块
try:
    from ref_exposure_combine_clean import DecomYUVScaleNetSplit
    from loadDataset import myEnhanceBilateralDataset
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    exit()

# ==========================================
# 内置 SSIM 计算函数 (无需安装库)
# ==========================================
def gaussian(window_size, sigma):
    gauss = torch.Tensor([math.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1*mu2

    sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding=window_size//2, groups=channel) - mu1_mu2

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def ssim(img1, img2, window_size=11, size_average=True):
    (_, channel, _, _) = img1.size()
    window = create_window(window_size, channel)
    
    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)
    
    return _ssim(img1, img2, window, window_size, channel, size_average)

# ==========================================
# 辅助函数
# ==========================================
def rgb2yuv(image):
    r, g, b = image[:, 0, :, :], image[:, 1, :, :], image[:, 2, :, :]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.14713 * r - 0.28886 * g + 0.436 * b
    v = 0.615 * r - 0.51499 * g - 0.10001 * b
    return torch.stack([y, u, v], dim=1)

def yuv2rgb(image):
    y, u, v = image[:, 0, :, :], image[:, 1, :, :], image[:, 2, :, :]
    r = y + 1.13983 * v
    g = y - 0.39465 * u - 0.58060 * v
    b = y + 2.03211 * u
    return torch.stack([r, g, b], dim=1)

def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0: return 100
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

# ==========================================
# 主评估逻辑
# ==========================================
def eval(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluation on {device}...")

    model = DecomYUVScaleNetSplit(layer_num=5, channel=64).to(device)
    
    if os.path.exists(args.ckpt):
        print(f"Loading weights from: {args.ckpt}")
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
    else:
        print(f"Error: Checkpoint not found at {args.ckpt}")
        return

    model.eval()

    # 加载数据集
    dataset = myEnhanceBilateralDataset(root_txt=args.test_list, max_num=999999)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    psnr_list = []
    ssim_list = []

    print(f"Start testing {len(dataset)} images...")
    
    with torch.no_grad():
        for i, sample in enumerate(dataloader):
            input_rgb = sample['color'].to(device)
            ref_mono = sample['mono'].to(device)
            gt_rgb = sample['label_color'].to(device)

            # Inference
            input_yuv = rgb2yuv(input_rgb)
            enhanced_yuv, _ = model(input_yuv, ref_mono)
            
            # Reconstruct RGB (Use Enhanced Y + Original UV)
            enhanced_y = enhanced_yuv[:, 0:1, :, :]
            input_u = input_yuv[:, 1:2, :, :]
            input_v = input_yuv[:, 2:3, :, :]
            enhanced_color_yuv = torch.cat([enhanced_y, input_u, input_v], dim=1)
            pred_rgb = yuv2rgb(enhanced_color_yuv).clamp(0, 1)

            # Metrics
            psnr_val = calculate_psnr(pred_rgb, gt_rgb)
            ssim_val = ssim(pred_rgb, gt_rgb)

            psnr_list.append(psnr_val.item())
            ssim_list.append(ssim_val.item())
            
            if i % 10 == 0:
                print(f"Img {i}: PSNR={psnr_val.item():.2f} SSIM={ssim_val.item():.4f}")

    avg_psnr = np.mean(psnr_list)
    avg_ssim = np.mean(ssim_list)

    print("\n" + "="*30)
    print(f"[RESULT] Evaluation Finished:")
    print(f"   Avg PSNR: {avg_psnr:.4f} dB")
    print(f"   Avg SSIM: {avg_ssim:.4f}")
    print("="*30)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_list', type=str, required=True, help='Path to test txt list')
    parser.add_argument('--ckpt', type=str, required=True, help='Path to .pkl model weight')
    args = parser.parse_args()
    
    eval(args)

