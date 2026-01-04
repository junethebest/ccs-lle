import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import torchvision.transforms as transforms

class myEnhanceBilateralDataset(Dataset):
    def __init__(self, root_txt, stage='RefIE', max_num=999999):
        self.stage = stage
        self.left_pic_list = []  # Input (LR / Low-light)
        self.right_pic_list = [] # Ref
        self.left_label_pic_list = [] # GT

        # For SR: 4x scale
        self.scale = 4
        # For SR: LR patch size
        self.patch_size = 64

        print(f"[Dataset] Initializing for stage: {self.stage}")

        with open(root_txt, 'r') as file:
            for i, line in enumerate(file):
                if i >= max_num:
                    break
                parts = line.strip().split()
                if len(parts) >= 3:
                    self.left_pic_list.append(parts[0])
                    self.right_pic_list.append(parts[1])
                    self.left_label_pic_list.append(parts[2])

        self.num = len(self.left_pic_list)
        print(f"[Dataset] Found {self.num} samples.")

    def __len__(self):
        return self.num

    def __getitem__(self, idx):
        # --- Stage: RefSR (Super-Resolution) ---
        if self.stage == 'RefSR':
            # 1. Load full-resolution images
            try:
                lr_pil = Image.open(self.left_pic_list[idx]).convert('RGB')
                hr_pil = Image.open(self.right_pic_list[idx]).convert('RGB') # For SR, Ref and GT are both HR
            except Exception as e:
                print(f"Error loading SR image: {e}")
                # Return dummy data on error
                return {'mono': torch.zeros(1, 1, 1), 'color': torch.zeros(1, 1, 1), 'label': torch.zeros(1, 1, 1), 'label_color': torch.zeros(1, 1, 1)}

            # 2. Get synchronized random crop
            lr_w, lr_h = lr_pil.size
            if lr_w < self.patch_size or lr_h < self.patch_size:
                # If LR image is smaller than patch size, resize it up first
                lr_pil = lr_pil.resize((self.patch_size, self.patch_size), Image.BICUBIC)
                hr_pil = hr_pil.resize((self.patch_size * self.scale, self.patch_size * self.scale), Image.BICUBIC)
                lr_w, lr_h = lr_pil.size

            ix = np.random.randint(0, lr_w - self.patch_size + 1)
            iy = np.random.randint(0, lr_h - self.patch_size + 1)
            tx, ty = ix * self.scale, iy * self.scale

            lr_patch = lr_pil.crop((ix, iy, ix + self.patch_size, iy + self.patch_size))
            hr_patch = hr_pil.crop((tx, ty, tx + self.patch_size * self.scale, ty + self.patch_size * self.scale))

            # 3. Convert to tensor
            to_tensor = transforms.ToTensor()
            colorTensor = to_tensor(lr_patch)      # LR Input
            hr_tensor = to_tensor(hr_patch)
            color_labelTensor = hr_tensor.clone()  # HR GT
            
            # For RefSR, Ref can be the HR image itself
            mono_source = hr_tensor.clone()

        # --- Stage: RefIE / RefAT ---
        else:
            target_size = (512, 512)
            def load_and_resize(path):
                try:
                    return Image.open(path).convert('RGB').resize(target_size, Image.BICUBIC)
                except:
                    return Image.new('RGB', target_size)

            color_pil = load_and_resize(self.left_pic_list[idx])
            mono_pil = load_and_resize(self.right_pic_list[idx])
            color_label_pil = load_and_resize(self.left_label_pic_list[idx])

            # Convert to numpy array
            color_image = np.array(color_pil).astype(np.float32).transpose(2,0,1) / 255.0
            mono_source = np.array(mono_pil).astype(np.float32).transpose(2,0,1) / 255.0
            color_label_source = np.array(color_label_pil).astype(np.float32).transpose(2,0,1) / 255.0
            
            # Apply color adjust only for RefIE training
            if self.stage == 'RefIE':
                color_adjust = np.random.uniform(0.1, 0.5)
                color_image *= color_adjust
            
            colorTensor = torch.from_numpy(color_image).clamp(0, 1)
            color_labelTensor = torch.from_numpy(color_label_source).clamp(0, 1)
            mono_source = torch.from_numpy(mono_source).clamp(0, 1)

        # --- Assemble Final Sample ---
        # Create mono tensor (Y channel) for model input
        h, w = mono_source.shape[-2:]
        monoTensor = torch.zeros(1, h, w)
        monoTensor[0,:,:] = mono_source[0,:,:] * 0.299 + mono_source[1,:,:] * 0.587 + mono_source[2,:,:] * 0.114

        sample = {
            'mono': monoTensor,
            'color': colorTensor,         # Input
            'label': color_labelTensor,   # GT for RefSR, not used in others
            'label_color': color_labelTensor # GT for all
        }
        return sample


