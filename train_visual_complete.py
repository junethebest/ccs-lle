import torch.nn.functional as F
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision.utils as vutils
import numpy as np

# ==========================================
# 1. Import Modules
# ==========================================
try:
    from ref_exposure_combine_clean import DecomYUVScaleNetSplit
    from test_flow_sample_refine_res_clean import DecomNet_attention
    from PWCNet import PWCDCNet, PWCDCNetCPU
    from ref_SR_deshape_clean import HDRNetwoBN
    from model_init import separate_bn_prelu_params
    from loadDataset import myEnhanceBilateralDataset
    from myLoss import L_spa, L_exp, L_tv_guide, PSNR_loss
except ImportError as e:
    print(f"[ERROR] Import failed: {e}")
    exit()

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

# ==========================================
# 2. Main Training Function
# ==========================================
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[START] Training stage: [{args.stage}] on {device}")

    # --- Init TensorBoard ---
    writer = SummaryWriter(log_dir=f'runs/{args.stage}_logs')
    print(f"[LOG] TensorBoard log dir: runs/{args.stage}_logs")
    
    # --- Init Image Save Dir ---
    img_save_dir = f'train_results/{args.stage}'
    if not os.path.exists(img_save_dir): os.makedirs(img_save_dir)

    # --- A. Build Model ---
    pwcnet = None
    if args.stage == 'RefIE':
        model = DecomYUVScaleNetSplit(layer_num=5, channel=64).to(device)
    elif args.stage == 'RefAT':
        model = DecomNet_attention(layer_num=5, channel=64).to(device)
        try:
            pwcnet = PWCDCNet().to(device)
        except:
            pwcnet = PWCDCNetCPU().to(device)
        pwcnet.eval()
        for p in pwcnet.parameters(): p.requires_grad = False
    elif args.stage == 'RefSR':
        model = HDRNetwoBN(inc=3, outc=3).to(device)

    # --- B. Optimizer ---
    base_params, bn_params, _ = separate_bn_prelu_params(model)
    optimizer = optim.Adam([
        {'params': base_params, 'weight_decay': 1e-4, 'lr': args.lr},
        {'params': bn_params, 'weight_decay': 0, 'lr': args.lr}
    ])

    # --- C. Loss ---
    losses = {}
    if args.stage == 'RefIE':
        losses['l1'] = nn.L1Loss().to(device)
        losses['spa'] = L_spa().to(device)
        losses['exp'] = L_exp(patch_size=16, mean_val=0.6).to(device)
        losses['tv'] = L_tv_guide().to(device)
    elif args.stage == 'RefAT':
        losses['l1'] = nn.L1Loss().to(device)
    elif args.stage == 'RefSR':
        losses['psnr'] = PSNR_loss(flag_YUV=False).to(device)

    # --- D. DataLoader ---
    dataset = myEnhanceBilateralDataset(root_txt=args.train_list, stage=args.stage)
    dataloader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    print(f"[INFO] Dataset loaded. Size: {len(dataset)}")

    # --- E. Training Loop ---
    model.train()
    global_step = 0
    
    for epoch in range(args.epochs):
        for i, sample in enumerate(dataloader):
            input_rgb = sample['color'].to(device)
            ref_mono  = sample['mono'].to(device)
            gt_rgb    = sample['label_color'].to(device)
            ref_rgb   = ref_mono.repeat(1, 3, 1, 1)

            optimizer.zero_grad()
            total_loss = 0
            
            # Temps for visualization
            vis_input = input_rgb
            vis_output = None
            vis_gt = gt_rgb

            # ------- Stage Logic -------
            if args.stage == 'RefIE':
                input_yuv = rgb2yuv(input_rgb)
                gt_yuv = rgb2yuv(gt_rgb)
                enhanced_yuv, scale_map = model(input_yuv, ref_mono)
                
                l_rec = losses['l1'](enhanced_yuv, gt_yuv)
                l_spa = losses['spa'](input_yuv, enhanced_yuv)
                l_exp = losses['exp'](scale_map)
                l_tv  = losses['tv'](enhanced_yuv, input_yuv)
                #total_loss = l_rec + 1.0 * l_spa + 10.0 * l_exp + 0.1 * l_tv
                total_loss = 100.0 * l_rec + 1.0 * l_spa + 1.0 * l_exp + 0.1 * l_tv
                
                writer.add_scalar('Loss/Rec', l_rec.item(), global_step)
                writer.add_scalar('Loss/Spa', l_spa.item(), global_step)
                
                vis_output = yuv2rgb(enhanced_yuv).clamp(0, 1)
                """
                # 1. 取出网络增强后的 Y 通道
                enhanced_y = enhanced_yuv[:, 0:1, :, :]
                
                # 2. 取出原始输入的 U、V 通道
                input_u = input_yuv[:, 1:2, :, :]
                input_v = input_yuv[:, 2:3, :, :]
                
                # 3. 组合成新的 YUV 并转回 RGB
                enhanced_color_yuv = torch.cat([enhanced_y, input_u, input_v], dim=1)
                vis_output = yuv2rgb(enhanced_color_yuv).clamp(0, 1)
                """
            elif args.stage == 'RefAT':
                pwc_input = torch.cat([input_rgb, ref_rgb], dim=1)
                with torch.no_grad():
                    flows = pwcnet(pwc_input)
                    flow_final = flows[0] if isinstance(flows, (list, tuple)) else flows
#                    warp_x = pwcnet.warp(input_rgb, flow_final)
                    # === 解决方案：在这里插入上采样 ===
                    # 1. 获取目标尺寸 (和输入图片一样)
                    _, _, h, w = input_rgb.size()
                    
                    # 2. 将 flow 上采样到目标尺寸
                    upsampled_flow = F.interpolate(flow_final, size=(h, w), mode='bilinear', align_corners=False)
                    
                    # 3. (重要) PWCNet 输出的 flow 数值是针对它所在分辨率的，
                    #    上采样后，flow 的数值也要按比例放大。
                    #    从 128 -> 512，放大了 4 倍。
                    upsampled_flow *= (w / flow_final.size(3))

                    # 4. 使用上采样后的 flow 进行 warp
                    warp_x = pwcnet.warp(input_rgb, upsampled_flow)
                
                refined = model(input_rgb, warp_x, ref_mono)
                total_loss = losses['l1'](refined, gt_rgb)
                
                vis_output = refined.clamp(0, 1)

            elif args.stage == 'RefSR':
                output_sr = model(input_rgb, ref_rgb)
                total_loss = losses['psnr'](output_sr, gt_rgb)
                vis_output = output_sr.clamp(0, 1)

            # ------- Backward -------
            total_loss.backward()
            optimizer.step()
            
            writer.add_scalar('Loss/Total', total_loss.item(), global_step)
            global_step += 1

            if i % 20 == 0:
                print(f"[Epoch {epoch}][Step {i}] Loss: {total_loss.item():.4f}")

        # --- F. Visualization per Epoch ---
        with torch.no_grad():
            # === 解决方案：将 Input 上采样以便可视化 ===
            # 1. 获取 GT 的尺寸
            _, _, h, w = vis_gt.size()
            
            # 2. 将 Input (LR) 上采样到和 GT (HR) 一样的尺寸
            #    使用 'nearest' 模式可以清晰地看到像素块，更适合对比
            vis_input_upsampled = F.interpolate(vis_input, size=(h, w), mode='nearest')
            
            # 3. 制作新的对比网格
            #    注意：用放大后的 vis_input_upsampled[0]
            imgs_to_show = [vis_input_upsampled[0], vis_output[0], vis_gt[0]]
            
            img_grid = vutils.make_grid(imgs_to_show, nrow=3, padding=5, normalize=True)
            writer.add_image(f'{args.stage}_Epoch_Results', img_grid, epoch)
            
            vutils.save_image(img_grid, f"{img_save_dir}/epoch_{epoch}.png")
            print(f"[IMG] Visual saved: {img_save_dir}/epoch_{epoch}.png")

        # --- G. Save Checkpoint ---
        if not os.path.exists(args.save_dir): os.makedirs(args.save_dir)
        torch.save(model.state_dict(), f"{args.save_dir}/{args.stage}_epoch{epoch}.pkl")

    writer.close()
    print("[OK] Training finished.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=str, required=True, choices=['RefIE', 'RefAT', 'RefSR'])
    parser.add_argument('--train_list', type=str, required=True, help='Path to dataset txt list')
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()
    
    try:
        train(args)
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
