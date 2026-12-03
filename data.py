import torch 
from pathlib import Path
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

def get_data(path="/home/erwan/anomaly_detection/MVTec_AD_dataset", type_targeted="train"):
    path = Path(path)
    data = []
    for object in sorted(path.iterdir()):
        if not object.is_dir():
            continue
        print(object.name)
        for type in sorted(object.iterdir()):
            if not type.is_dir():
                continue
            if type.name == "train" and type_targeted == "train":
                print("--> ", type.name )
                for image in sorted(type.joinpath("good").iterdir()) :
                    metadata = {
                        "image_path" : str(image),
                        "object" : str(object.name),
                        "type" : str(type.name),
                        "image_name" : str(image.name),
                        "label": int(0),
                        "label_name" : "good",
                    }
                    data.append(metadata)
            if type.name == "test" and type_targeted == "test":
                print("--> ", type.name )
                for state in sorted(type.iterdir()):
                    print("----> ", state.name )
                    if not state.is_dir():
                        continue
                    for image in sorted(state.iterdir()):
                        metadata = {
                            "image_path" : str(image),
                            "object": str(object.name),
                            "type" : str(type.name),
                            "image_name" : str(image.name),
                            "label" : int(0) if state.name == "good" else int(1),
                            "label_name" : str(state.name),
                            "mask" : None if state.name == "good" else str(object.joinpath("ground_truth", str(state.name), str(image.name[0:3]+"_mask"+image.name[3:])))
                        }
                        data.append(metadata)

    return data             

class MVTecDataset(Dataset):
    def __init__(self, data, transforms, mask_transform, image_size):
        self.data = data
        self.transforms = transforms
        self.mask_transform = mask_transform
        self.image_size = image_size
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        r = self.data[index]
        img = self.transforms(Image.open(r["image_path"]).convert("RGB"))
        if r["label"]==1 : 
            mask = (self.mask_transform(Image.open(r["mask"]))>0.5).float()
        else : 
            mask = torch.zeros(1, self.image_size, self.image_size)
        return img, r["label"], mask

def get_loaders(index_train, index_test, cat, transform, mask_transform, batch_size, image_size=224):
    train_data = [d for d in index_train if d["object"]==cat]
    test_data = [d for d in index_test if d["object"]==cat]

    train_loader = DataLoader(MVTecDataset(train_data, transform, mask_transform, image_size), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(MVTecDataset(test_data, transform, mask_transform, image_size), batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

if __name__=="__main__" :
    get_data()

