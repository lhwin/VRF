import torch
from torch.utils.data import Dataset
from PIL import Image
import json
import os


class VQADataset(Dataset):
    def __init__(self, root, ann_file, ques_file, processor=None, max_length=32):
        self.root = root
        self.processor = processor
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
        img_path = os.path.join(self.root, "train2014", f"COCO_train2014_{img_id:012d}.jpg")
        image = Image.open(img_path).convert('RGB')
        image = image.resize((448, 448))
        question = self.ques_dict[ann['question_id']]
        answer = ann['multiple_choice_answer']

        # 用 Qwen2-VL 的 processor 做预处理，拿到 pixel_values 和 image_grid_thw
        if self.processor is not None:
            inputs = self.processor(text=question, images=image, return_tensors="pt")
            pixel_values = inputs["pixel_values"].clone()         # [C, H, W]
            image_grid_thw = inputs["image_grid_thw"][0].clone()      # [3] -> [t, h, w]
            return pixel_values, image_grid_thw, question, answer

        return image, question, answer
