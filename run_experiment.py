import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import lpips
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. 导入你的三个核心模块
# ==========================================
# 请根据你的实际文件名修改导入路径
# 假设文件结构是: models/refie.py, models/refat.py, models/refsr.py
try:
    from models.RefIE import RefIENet
    from models.RefAT import RefATNet
    from models.RefSR import RefSRNet
except ImportError:
    print("⚠️ 提示: 请检查 'from models...' 导入路径是否正确指向了你的代码文件")
    # 为了让代码能运行演示，这里定义假的占位类
    class MockNet(nn.Module):
        def __init__(self): super().__init__(); self.conv = nn.Conv2d(3, 3, 3, padding=1)
        def forward(self, x, ref=None): return self.conv(x)
    RefIENet = RefATNet = RefSRNet = MockNet

# ==========================================
# 2. 定义串联模型 (CCS-LLE Joint Model)
# ==========================================
class CCS_Joint_Model(nn.Module):
    def __init__(self, load_pretrained=True):
        super(CCS_Joint_Model, self).__init__()
        
        # A. 实例化三个子模块
        self.net_RefIE = RefIENet()
        self.net_RefAT = RefATNet()
        self.net_RefSR = RefSRNet()

        # B. 载入预训练权重 (这是 "联合微调" 的基础)
        if load_pretrained:
            self.load_weights()

    def load_weights(self):
        # 请修改为你实际的权重路径
        print(">> 载入三个模块的预训练权重...")
        # self.net_RefIE.load_state_dict(torch.load('checkpoints/RefIE_pretrained.pth'))
        # self.net_RefAT.load_state_dict(torch.load('checkpoints/RefAT_pretrained.pth'))
        # self.net_RefSR.load_state_dict(torch.load('checkpoints/RefSR_pretrained.pth'))

    def forward(self, lsr_color, hsr_mono):
        """
        lsr_color: 低分辨率彩色图 (Low Spatial Resolution Color) - 类似于低光图
        hsr_mono:  高分辨率单色图 (High Spatial Resolution Mono) - 引导图
        """
        # 步骤 1: RefIE (Illumination Enhancement)
        # 假设 RefIE 输出增强光照后的特征或图像
        feat_ie = self.net_RefIE(lsr_color) 
        
        # 步骤 2: RefAT (Appearance Transfer)
        # 假设 RefAT 结合 IE 的结果和 HSR 参考图进行外观迁移
        feat_at = self.net_RefAT(feat_ie, hsr_mono)
        
        # 步骤 3: RefSR (Super Resolution)
        # 假设 RefSR 进行最终的超分和重构
        out_sr = self.net_RefSR(feat_at, hsr_mono)
        
        return out_sr

# ==========================================
# 3. Middlebury 数据集加载器
# ==========================================
class MiddleburyDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        # 假设 Middlebury 文件夹结构: scene/im0.png (GT), scene/im1.png (LowLight)
        # 这里只是示例，具体根据 CCS-LLE 论文使用的 'exp6' (低光) 和 'exp3' (GT) 调整
        self.samples = [] 
        if os.path.exists(root_dir):
            scenes = os.listdir(root_dir)
            for scene in scenes:
                # 假设使用 exposure 6 作为输入，exposure 3 作为 GT
                input_path = os.path.join(root_dir, scene, 'exp6.png') 
                gt_path = os.path.join(root_dir, scene, 'exp3.png') # 或者 im0.png
                # 注意：CCS还需要一个 Mono 图，这里简化假设 Mono 由 GT 转灰度得到
                if os.path.exists(input_path):
                    self.samples.append((input_path, gt_path))

    def __len__(self):
        return len(self.samples) if self.samples else 10 # 没数据时返回假长度供测试

    def __getitem__(self, idx):
        if not self.samples: # 生成假数据用于测试代码
            return torch.randn(3, 256, 256), torch.randn(1, 256, 256), torch.randn(3, 256, 256)
        
        input_path, gt_path = self.samples[idx]
        input_img = Image.open(input_path).convert('RGB')
        gt_img = Image.open(gt_path).convert('RGB')
        
        # 模拟生成 HSR Mono 图 (通常是 GT 的灰度版)
        mono_img = gt_img.convert('L')

        if self.transform:
            input_img = self.transform(input_img)
            gt_img = self.transform(gt_img)
            mono_img = self.transform(mono_img)
            
        return input_img, mono_img, gt_img

# ==========================================
# 4. 核心可视化逻辑: 误差热图 & LPIPS
# ==========================================
def run_visualization(pred, gt, lpips_loss_fn):
    """
    输入: pred, gt (Tensor: 1 x C x H x W, 范围 0-1 或 -1~1)
    """
    # A. 准备数据
    # 确保转为 numpy 并且形状为 (H, W, C)
    pred_np = pred.squeeze().permute(1, 2, 0).detach().cpu().numpy()
    gt_np = gt.squeeze().permute(1, 2, 0).detach().cpu().numpy()
    
    # 裁剪到 0-1 用于显示
    pred_show = np.clip(pred_np, 0, 1)
    gt_show = np.clip(gt_np, 0, 1)

    # B. 计算 Pixel-wise Error Map (L1 误差)
    error_map = np.abs(pred_show - gt_show)
    error_map = np.mean(error_map, axis=2) # 转为单通道热图

    # C. 计算 LPIPS Map
    # LPIPS 需要输入归一化到 [-1, 1]
    pred_norm = (pred * 2) - 1
    gt_norm = (gt * 2) - 1
    # spatial=True 返回空间特征图
    lpips_spatial = lpips_loss_fn.forward(pred_norm, gt_norm, normalize=False) 
    lpips_map = lpips_spatial.squeeze().detach().cpu().numpy()

    # D. 绘图
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    
    axs[0,0].imshow(gt_show)
    axs[0,0].set_title('Ground Truth')
    axs[0,0].axis('off')

    axs[0,1].imshow(pred_show)
    axs[0,1].set_title('CCS Prediction (RefIE+RefAT+RefSR)')
    axs[0,1].axis('off')

    # 绘制误差热图
    im1 = axs[1,0].imshow(error_map, cmap='jet', vmin=0, vmax=0.5) # vmax可根据需调整
    axs[1,0].set_title('L1 Error Heatmap')
    plt.colorbar(im1, ax=axs[1,0], fraction=0.046, pad=0.04)
    axs[1,0].axis('off')

    # 绘制 LPIPS 热图
    im2 = axs[1,1].imshow(lpips_map, cmap='magma')
    axs[1,1].set_title(f'LPIPS Spatial Map (Mean: {lpips_map.mean():.4f})')
    plt.colorbar(im2, ax=axs[1,1], fraction=0.046, pad=0.04)
    axs[1,1].axis('off')

    plt.tight_layout()
    plt.show()
    print(f"LPIPS Score: {lpips_map.mean():.4f}")

# ==========================================
# 5. 主程序: 联合微调与验证
# ==========================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- 1. 初始化模型 ---
    print("正在初始化 CCS 联合模型...")
    model = CCS_Joint_Model(load_pretrained=True).to(device)
    
    # LPIPS 模型 (用于验证)
    loss_fn_lpips = lpips.LPIPS(net='alex', spatial=True).to(device) # spatial=True 用于可视化

    # --- 2. 准备数据 ---
    dataset = MiddleburyDataset(root_dir='./data/Middlebury', 
                                transform=transforms.Compose([
                                    transforms.Resize((256, 256)),
                                    transforms.ToTensor()
                                ]))
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    # --- 3. 联合微调 (Joint Fine-tuning) ---
    optimizer = optim.Adam(model.parameters(), lr=1e-4) # 同时优化所有模块
    l1_loss = nn.L1Loss()
    
    print("开始联合微调 (Joint Fine-tuning)...")
    model.train()
    # 简单演示运行 5 个 step
    for i, (input_img, mono_img, gt_img) in enumerate(dataloader):
        if i >= 5: break 
        
        input_img, mono_img, gt_img = input_img.to(device), mono_img.to(device), gt_img.to(device)
        
        optimizer.zero_grad()
        output = model(input_img, mono_img)
        
        loss = l1_loss(output, gt_img)
        loss.backward()
        optimizer.step()
        
        print(f"Step [{i+1}/5], Loss: {loss.item():.4f}")

    # --- 4. 验证与可视化 ---
    print("\n开始在 Middlebury 上进行验证与可视化...")
    model.eval()
    
    # 取一张图片进行详细可视化
    input_img, mono_img, gt_img = next(iter(dataloader))
    input_img, mono_img, gt_img = input_img.to(device), mono_img.to(device), gt_img.to(device)
    
    with torch.no_grad():
        output = model(input_img, mono_img)
        
    # 调用可视化函数
    run_visualization(output, gt_img, loss_fn_lpips)

if __name__ == '__main__':
    main()

