
# train.py 


import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import timm

# Dataset
class CamouflageDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None):
        self.image_paths = sorted([
            os.path.join(img_dir, f) 
            for f in os.listdir(img_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))
        ])
        self.mask_paths = sorted([
            os.path.join(mask_dir, f) 
            for f in os.listdir(mask_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))
        ])
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("L")

        if self.transform:
            img  = self.transform(img)
            mask = self.transform(mask)

        mask = (mask > 0.5).float()
        return img, mask


# Model
class ViT_SegNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = timm.create_model('vit_base_patch16_384', pretrained=pretrained)
        self.encoder.head = nn.Identity()

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(768, 512, 2, 2), nn.ReLU(),
            nn.ConvTranspose2d(512, 256, 2, 2), nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 2, 2), nn.ReLU(),
            nn.ConvTranspose2d(128, 64,  2, 2), nn.ReLU(),
            nn.Conv2d(64, 1, 1)
        )

    def forward(self, x):
        B = x.size(0)
        x = self.encoder.patch_embed(x)
        cls = self.encoder.cls_token.expand(B, -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = self.encoder.pos_drop(x + self.encoder.pos_embed)
        for blk in self.encoder.blocks:
            x = blk(x)
        x = self.encoder.norm(x)
        x = x[:,1:,:]
        n = x.shape[1]
        h = w = int(n**0.5)
        x = x.transpose(1,2).reshape(B,-1,h,w)
        x = self.decoder(x)
        x = F.interpolate(x, (384,384), mode='bilinear')
        return torch.sigmoid(x)


# IoU
def iou_score(pred, target, eps=1e-6):
    pred = (pred > 0.5).float()
    target = (target > 0.5).float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return (inter + eps) / (union + eps)


# Training function
def train_model(img_dir, mask_dir, save_path, epochs, batch_size, lr):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((384,384)),
        transforms.ToTensor()
    ])

    dataset = CamouflageDataset(img_dir, mask_dir, transform)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = ViT_SegNet(pretrained=True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCELoss()

    history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        total_iou  = 0

        loop = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
        for imgs, masks in loop:
            imgs, masks = imgs.to(device), masks.to(device)

            preds = model(imgs)
            preds = F.interpolate(preds, masks.shape[2:], mode="bilinear")

            loss = loss_fn(preds, masks)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()
            total_iou  += iou_score(preds, masks).item()

            loop.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(loader)
        avg_iou  = total_iou / len(loader)
        history.append((avg_loss, avg_iou))

    torch.save(model.state_dict(), save_path)
    return history

   
