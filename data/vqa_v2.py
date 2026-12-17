import torch
from torch.utils.data import Dataset
from PIL import Image
import json
import os

class VQADataset(Dataset):
    def __init__(self, root, ann_file, ques_file, transform=None, max_length=32):
        self.root = root
        self.transform = transform
        self.max_length = max_length
        with open(ann_file, 'r') as f:
            self.annotations = json.load(f)['annotations']
        with open(ques_file, 'r') as f:
            self.questions = json.load(f)['questions']
        self.ques_dict = {q['question_id']: q['question'] for q in self.questions}

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        ann = self.annotations[idx]
        img_id = ann['image_id']
        img_path = os.path.join(self.root, f"COCO_train2014_{img_id:012d}.jpg")
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        question = self.ques_dict[ann['question_id']]
        answer = ann['multiple_choice_answer']  # 简化
        return image, question, answer