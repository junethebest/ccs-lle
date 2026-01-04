from torch.utils.tensorboard import SummaryWriter # <-- 确保有这行
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
import argparse
from tqdm import tqdm
import torchvision.transforms as transforms # 修复点1

# 导入你的模块
from myLoss import L_tv_guide 
try:
    from ref_exposure_combine_clean import DecomYUVScaleNetSplit as RefIENet
    from test_flow_sample_refine_res_clean import DecomNet_attention as RefATNet
    from PWCNet import PWCDCNet, PWCDCNetCPU
    from ref_SR_deshape_clean import HDRNetwoBN as RefSRNet
    from loadDataset import myEnhanceBilateralDataset
    import lpips
except ImportError as e:
    print(f"[ERROR] Import failed: {e}"); exit()

# ... (rgb2yuv, yuv2rgb 函数不变)
def rgb2yuv(image):
    r,g,b = image[:,0,:,:], image[:,1,:,:], image[:,2,:,:]; y = 0.299*r + 0.587*g + 0.114*b; u = -0.147*r - 0.289*g + 0.436*b; v = 0.615*r - 0.515*g - 0.100*b; return torch.stack([y,u,v], dim=1)
def yuv2rgb(image):
    y,u,v = image[:,0,:,:], image[:,1,:,:], image[:,2,:,:]; r = y + 1.140*v; g = y - 0.395*u - 0.581*v; b = y + 2.032*u; return torch.stack([r,g,b], dim=1)

class CCS_Pipeline(nn.Module):
    # ... (CCS_Pipeline 类定义不变) ...
    def __init__(self, device):
        super(CCS_Pipeline, self).__init__(); self.device = device; self.net_ie = RefIENet().to(device)
        try: self.net_flow = PWCDCNet().to(device)
        except: self.net_flow = PWCDCNetCPU().to(device)
        self.net_at = RefATNet().to(device); self.net_sr = RefSRNet().to(device)
    def load_pretrained_weights(self, ckpt_ie, ckpt_at, ckpt_sr):
        print("[INFO] Loading pretrained weights..."); self.net_ie.load_state_dict(torch.load(ckpt_ie, map_location=self.device)); self.net_at.load_state_dict(torch.load(ckpt_at, map_location=self.device)); self.net_sr.load_state_dict(torch.load(ckpt_sr, map_location=self.device)); self.net_flow.eval();
        for p in self.net_flow.parameters(): p.requires_grad = False
        print("[SUCCESS] Pretrained weights loaded.")
    def forward(self, low_rgb, ref_rgb):
        ref_mono = (ref_rgb[:, 0:1]*0.299 + ref_rgb[:, 1:2]*0.587 + ref_rgb[:, 2:3]*0.114)
        #enhanced_yuv, _ = self.net_ie(rgb2yuv(low_rgb), ref_mono)
        #enhanced_rgb = yuv2rgb(enhanced_yuv).clamp(0,1)
        # --- RefIE ---
        # RefIE 只用来预测增强后的 Y 通道
        low_yuv = rgb2yuv(low_rgb) # 先转一次 YUV
        enhanced_yuv_from_net, _ = self.net_ie(low_yuv, ref_mono)
        enhanced_y = enhanced_yuv_from_net[:, 0:1, :, :]
        
        # === 关键修改：保留原始的 U, V 通道 ===
        original_u = low_yuv[:, 1:2, :, :]
        original_v = low_yuv[:, 2:3, :, :]
        
        # 组合成新的 YUV，然后转回 RGB
        corrected_yuv = torch.cat([enhanced_y, original_u, original_v], dim=1)
        enhanced_rgb = yuv2rgb(corrected_yuv).clamp(0, 1)
        pwc_input = torch.cat([enhanced_rgb, ref_rgb], dim=1)
        with torch.no_grad():
            flows = self.net_flow(pwc_input); flow_final = flows[0] if isinstance(flows, (list, tuple)) else flows; h, w = enhanced_rgb.size()[-2:]; upsampled_flow = F.interpolate(flow_final, size=(h, w), mode='bilinear', align_corners=False); upsampled_flow *= (w / (flow_final.size(3) + 1e-8)); warp_rgb = self.net_flow.warp(enhanced_rgb, upsampled_flow)
        refined_rgb, _ = self.net_at(enhanced_rgb, warp_rgb, ref_mono, output_mask=True); refined_rgb = refined_rgb.clamp(0, 1); final_sr = self.net_sr(refined_rgb, ref_rgb).clamp(0, 1); return final_sr

def finetune_and_validate(args):
    # ... (finetune_and_validate 函数的上半部分不变) ...
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   # === ✅ 在这里加入 TensorBoard 初始化！ ===
    log_dir = f'runs/JOINT_FINETUNED_{args.save_dir.split("/")[-1]}'
    writer = SummaryWriter(log_dir=log_dir)
    print(f"[INFO] TensorBoard log directory: {log_dir}")
    pipeline = CCS_Pipeline(device); pipeline.load_pretrained_weights(args.ckpt_ie, args.ckpt_at, args.ckpt_sr)
    optimizer = optim.Adam(list(pipeline.net_ie.parameters()) + list(pipeline.net_at.parameters()) + list(pipeline.net_sr.parameters()), lr=args.lr); criterion_l1 = nn.L1Loss().to(device); lpips_loss_fn = lpips.LPIPS(net='alex').to(device)
    criterion_tv = L_tv_guide().to(device) # <-- 确保有这一行
    train_dataset = myEnhanceBilateralDataset(root_txt=args.train_list, stage='RefIE'); train_loader = DataLoader(train_dataset, batch_size=args.batch, shuffle=True, num_workers=4)
    print("\n[INFO] Starting Joint Finetuning...")
    global_step = 0
    for epoch in range(args.epochs):
        pipeline.train()
        total_loss_epoch = 0
        for i, sample in tqdm(enumerate(train_loader), total=len(train_loader)):
            input_rgb = sample['color'].to(device); mono_as_ref = sample['mono'].to(device).repeat(1,3,1,1); gt_rgb = sample['label_color'].to(device)
            optimizer.zero_grad(); output_sr = pipeline(input_rgb, mono_as_ref)
            # 1. 计算 L1 Loss (像素级)
            l1_loss = criterion_l1(output_sr, gt_rgb)
            
            # 2. 计算 LPIPS Loss (感知级)
            #    注意：LPIPS 需要输入在 [-1, 1] 范围，所以乘以2再减1
            perceptual_loss = lpips_loss_fn(output_sr * 2 - 1, gt_rgb * 2 - 1)
            # L_tv_guide 需要 (图像, 引导图)，这里可以用输入图作为引导
            # 我们对最终的超分结果 output_sr 计算 TV Loss
            tv_loss = criterion_tv(output_sr, input_rgb)            
            # 3. 加权组合
            #    alpha 是 LPIPS 的权重，可以从 0.1 开始尝试
            alpha = 0.5
            beta = 0.01
            total_loss = (1 - alpha - beta) * l1_loss + alpha * perceptual_loss + beta * tv_loss
            #total_loss = (1 - alpha) * l1_loss + alpha * perceptual_loss
            writer.add_scalar('Loss/TV', tv_loss.item(), global_step)            
            total_loss.backward()
            optimizer.step()
            total_loss_epoch += total_loss.item()
            # --- ✅ 把 Loss 写入 TensorBoard ---
            writer.add_scalar('Loss/Total_Finetune', total_loss.item(), global_step)
            writer.add_scalar('Loss/L1_Finetune', l1_loss.item(), global_step)
            writer.add_scalar('Loss/LPIPS_Finetune', perceptual_loss.item(), global_step)
            writer.add_scalar('Loss/TV_Finetune', tv_loss.item(), global_step)
            
            global_step += 1 # <-- 加上这行
        print(f"Epoch {epoch+1}/{args.epochs}, Avg Loss(including LPIPS Loss): {total_loss_epoch / len(train_loader):.6f}")

        # 使用 val_list 进行验证
        validate(pipeline, lpips_loss_fn, epoch, args.val_list)
        
        save_path = f"{args.save_dir}/joint_finetuned_epoch_{epoch}.pth"
        torch.save(pipeline.state_dict(), save_path)
        print(f"[SAVED] Finetuned model saved to {save_path}")
        writer.close()
def validate(model, lpips_fn, epoch, val_list_path):
    device = next(model.parameters()).device
    model.eval()

    try:
        with open(val_list_path, 'r') as f:
            val_files = [line.strip().split() for line in f.readlines()]
    except FileNotFoundError:
        print(f"[ERROR] Validation file not found: {val_list_path}. Skipping validation.")
        return
        
    all_lpips = []
    print(f"[INFO] Running validation on {len(val_files)} images...")

    for i, paths in enumerate(val_files):
        if len(paths) < 3: continue
        input_path, ref_path, gt_path = paths

        input_rgb = load_img(input_path).to(device) * 0.2
        ref_rgb = load_img(ref_path).to(device)
        gt_rgb = load_img(gt_path).to(device)
        
        with torch.no_grad():
            output_sr = model(input_rgb, ref_rgb)

        lpips_val = lpips_fn(output_sr * 2 - 1, gt_rgb * 2 - 1).item()
        all_lpips.append(lpips_val)

        if i == 0:
            error_map = torch.mean(torch.abs(output_sr - gt_rgb), dim=1, keepdim=True)
            fig, axs = plt.subplots(1, 4, figsize=(20, 5))
            fig.suptitle(f'Validation Sample at Epoch {epoch} | LPIPS: {lpips_val:.4f}', fontsize=16)
            
            # === 🔴 修复点 2：增强 to_numpy 函数 ===
            def to_numpy(tensor):
                if tensor.dim() == 4 and tensor.size(1) == 1: # 单通道热图
                    return tensor.squeeze().cpu().numpy()
                elif tensor.dim() == 4: # RGB 图
                    return tensor.squeeze().cpu().permute(1,2,0).numpy()
                else: # 已经是 2D 或 3D
                    return tensor.cpu().numpy()

            axs[0].imshow(to_numpy(input_rgb.clamp(0,1))); axs[0].set_title('Input'); axs[0].axis('off')
            axs[1].imshow(to_numpy(output_sr)); axs[1].set_title('Final Output'); axs[1].axis('off')
            im = axs[2].imshow(to_numpy(error_map), cmap='hot'); axs[2].set_title('Error Heatmap'); axs[2].axis('off')
            fig.colorbar(im, ax=axs[2])
            axs[3].imshow(to_numpy(gt_rgb)); axs[3].set_title('Ground Truth'); axs[3].axis('off')
            
            save_dir = 'validation_results'; os.makedirs(save_dir, exist_ok=True)
            plt.savefig(f'{save_dir}/validation_epoch_{epoch}.png'); plt.close()
            print(f"[VALIDATION] Visual report saved to {save_dir}/validation_epoch_{epoch}.png")
    
    avg_lpips = np.mean(all_lpips) if all_lpips else 0
    print(f"[VALIDATION] Average LPIPS over {len(val_files)} images: {avg_lpips:.4f}")

def load_img(path, size=(512, 512)):
    # ... (load_img 函数不变)
    try: img = Image.open(path).convert('RGB')
    except FileNotFoundError: return torch.zeros(1, 3, size[0], size[1])
    if size: img = img.resize(size, Image.BICUBIC)
    return transforms.ToTensor()(img).unsqueeze(0)

if __name__ == '__main__':
    # 确保 F 存在
    import torch.nn.functional as F
    parser = argparse.ArgumentParser()
    # ... (权重参数不变)
    parser.add_argument('--ckpt_ie', type=str, required=True); parser.add_argument('--ckpt_at', type=str, required=True); parser.add_argument('--ckpt_sr', type=str, required=True)
    # ... (训练列表参数不变)
    parser.add_argument('--train_list', type=str, required=True)
    
    # === 🔴 修复点 3：修改参数以接收 test_joint.txt ===
    parser.add_argument('--val_list', type=str, default='test_joint.txt', help='Path to the validation txt list')
    
    # ... (其他超参不变)
    parser.add_argument('--lr', type=float, default=1e-5); parser.add_argument('--batch', type=int, default=1); parser.add_argument('--epochs', type=int, default=10); parser.add_argument('--save_dir', type=str, default='./ckpt/JOINT_FINETUNED')
    parser.add_argument('--ckpt_flow', type=str, default='pwc_net_chairs.pth', help='Path to PWCNet pretrained weights')    
    args = parser.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    
    finetune_and_validate(args)


