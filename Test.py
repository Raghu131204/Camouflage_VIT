
# test.py — Only inference logic


import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np
from PIL import Image
from torchvision import transforms
import os

# Same model as training
class ViT_SegNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.encoder = timm.create_model('vit_base_patch16_384', pretrained=pretrained)
        self.encoder.head = nn.Identity()

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(768,512,2,2), nn.ReLU(),
            nn.ConvTranspose2d(512,256,2,2), nn.ReLU(),
            nn.ConvTranspose2d(256,128,2,2), nn.ReLU(),
            nn.ConvTranspose2d(128,64,2,2), nn.ReLU(),
            nn.Conv2d(64,1,1)
        )

    def forward(self, x):
        B = x.size(0)
        x = self.encoder.patch_embed(x)
        cls = self.encoder.cls_token.expand(B,-1,-1)
        x = torch.cat((cls,x),dim=1)
        x = self.encoder.pos_drop(x+self.encoder.pos_embed)
        for blk in self.encoder.blocks:
            x = blk(x)
        x = self.encoder.norm(x)
        x = x[:,1:,:]
        n = x.shape[1]
        h=w=int(n**0.5)
        x = x.transpose(1,2).reshape(B,-1,h,w)
        x = self.decoder(x)
        x = F.interpolate(x,(384,384),mode="bilinear")
        return torch.sigmoid(x)


def test_image(model_path, img_path, output_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ViT_SegNet(pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    image = Image.open(img_path).convert("RGB")
    ow, oh = image.size

    transform = transforms.Compose([
        transforms.Resize((384,384)),
        transforms.ToTensor()
    ])

    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(x).squeeze().cpu().numpy()

    mask = (pred>0.5).astype(np.uint8)*255
    mask = Image.fromarray(mask).resize((ow,oh))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mask.save(output_path)

    return mask
