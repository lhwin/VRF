import torch
from torch.utils.data import Dataset
from PIL import Image
import json
import os

class CocoCaptionDataset(Dataset):
    def __init__(self, root, ann_file, transform=None, max_length=64):
        self.root = root
        self.transform = transform
        self.max_length = max_length
        with open(ann_file, 'r') as f:
            self.data = json.load(f)
        self.images = self.data['images']
        self.annotations = self.data['annotations']
        self.img_to_anns = {}
        for ann in self.annotations:
            img_id = ann['image_id']
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann['caption'])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_path = os.path.join(self.root, img_info['file_name'])
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        captions = self.img_to_anns[img_info['id']]
        caption = captions[0]  # 随机选择一个
        # 简化处理：返回图像和文本（实际应使用tokenizer）
        return image, caption