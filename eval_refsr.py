import torch
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image
import os
import argparse
from tqdm import tqdm
import torchvision.transforms as transforms

# 导入你的模块
try:
    from ref_SR_deshape_clean import HDRNetwoBN as RefSRNet
except ImportError as e:
    print(f"[ERROR] Import failed: {e}")
    exit()

def calculate_psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0: return 100
    return 20 * np.log10(255.0 / np.sqrt(mse))

def eval_sr(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. 加载模型
    model = RefSRNet(inc=3, outc=3).to(device)
    if os.path.exists(args.ckpt):
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
        print(f"[INFO] Weights loaded from: {args.ckpt}")
    else:
        print(f"[ERROR] Checkpoint not found: {args.ckpt}")
        return
    model.eval()

    # 2. 准备测试图片列表
    with open(args.test_list, 'r') as f:
        test_files = [line.strip().split() for line in f.readlines()]

    psnr_list = []

    print(f"[INFO] Start testing {len(test_files)} images...")
    with torch.no_grad():
        for i, paths in tqdm(enumerate(test_files)):
            lr_path, hr_path, _ = paths

            # 加载图片
            lr_pil = Image.open(lr_path).convert('RGB')
            hr_pil = Image.open(hr_path).convert('RGB')
            
            lr_tensor = transforms.ToTensor()(lr_pil).unsqueeze(0).to(device)
            hr_tensor = transforms.ToTensor()(hr_pil).unsqueeze(0).to(device)

            # 推理
            sr_tensor = model(lr_tensor, hr_tensor).clamp(0, 1)

            # 转为 Numpy [0, 255] 用于计算 PSNR
            sr_np = (sr_tensor.squeeze().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            hr_np = (hr_tensor.squeeze().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            
            # 计算 PSNR
            psnr = calculate_psnr(sr_np, hr_np)
            psnr_list.append(psnr)
            
    avg_psnr = np.mean(psnr_list)
    print("\n" + "="*30)
    print(f"[RESULT] Evaluation Finished:")
    print(f"   Avg PSNR on {len(test_files)} images: {avg_psnr:.4f} dB")
    print("="*30)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_list', type=str, required=True, help='SR test list txt')
    parser.add_argument('--ckpt', type=str, required=True, help='Path to RefSR .pkl weight')
    args = parser.parse_args()
    eval_sr(args)


