from PIL import Image
from torch.utils.data import Dataset
from configs.config import LABEL_MAP


class DamageDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df        = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        img   = Image.open(row['full_path']).convert('RGB')
        label = LABEL_MAP[row['label']]
        if self.transform:
            img = self.transform(img)
        return img, label
