"""Dataset loading for cross-modal plasticity experiments"""

import os
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms
import clip
from typing import Tuple, List, Optional
from PIL import Image
import logging

logger = logging.getLogger(__name__)



CIFAR10_CLASSES = [
    "airplane",
    "automobile", 
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]

CIFAR100_CLASSES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver",
    "bed", "bee", "beetle", "bicycle", "bottle",
    "bowl", "boy", "bridge", "bus", "butterfly",
    "camel", "can", "castle", "caterpillar", "cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach",
    "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox",
    "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard",
    "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid",
    "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum",
    "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew",
    "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table",
    "tank", "telephone", "television", "tiger", "tractor",
    "train", "trout", "tulip", "turtle", "wardrobe",
    "whale", "willow_tree", "wolf", "woman", "worm"
]

STL10_CLASSES = [
    "airplane",
    "bird",
    "car",
    "cat",
    "deer",
    "dog",
    "horse",
    "monkey",
    "ship",
    "truck"
]

CALTECH101_CLASSES = [
    "accordion", "airplanes", "anchor", "ant", "barrel",
    "bass", "beaver", "binocular", "bonsai", "brain",
    "brontosaurus", "buddha", "butterfly", "camera", "cannon",
    "car_side", "ceiling_fan", "cellphone", "chair", "chandelier",
    "cougar_body", "cougar_face", "crab", "crayfish", "crocodile",
    "crocodile_head", "cup", "dalmatian", "dollar_bill", "dolphin",
    "dragonfly", "electric_guitar", "elephant", "emu", "euphonium",
    "ewer", "Faces", "Faces_easy", "ferry", "flamingo",
    "flamingo_head", "garfield", "gerenuk", "gramophone", "grand_piano",
    "hawksbill", "headphone", "hedgehog", "helicopter", "ibis",
    "inline_skate", "joshua_tree", "kangaroo", "ketch", "lamp",
    "laptop", "Leopards", "llama", "lobster", "lotus",
    "mandolin", "mayfly", "menorah", "metronome", "minaret",
    "Motorbikes", "nautilus", "octopus", "okapi", "pagoda",
    "panda", "pigeon", "pizza", "platypus", "pyramid",
    "revolver", "rhino", "rooster", "saxophone", "schooner",
    "scissors", "scorpion", "sea_horse", "snoopy", "soccer_ball",
    "stapler", "starfish", "stegosaurus", "stop_sign", "strawberry",
    "sunflower", "tick", "trilobite", "umbrella", "watch",
    "water_lilly", "wheelchair", "wild_cat", "windsor_chair", "wrench",
    "yin_yang"
]

_caltech101_classes_cache = None

SUPPORTED_DATASETS = ["cifar10", "cifar100", "stl10", "caltech101"]


def get_class_names(dataset: str = "cifar10", data_dir: str = "./data") -> List[str]:
    """
    Get class names for the specified dataset
    
    Args:
        dataset: Dataset name ("cifar10", "cifar100", "stl10", or "caltech101")
        data_dir: Data directory (used for Caltech-101 to read folder names)
        
    Returns:
        List of class names
    """
    global _caltech101_classes_cache
    
    dataset = dataset.lower()
    if dataset == "cifar10":
        return CIFAR10_CLASSES
    elif dataset == "cifar100":
        return CIFAR100_CLASSES
    elif dataset == "stl10":
        return STL10_CLASSES
    elif dataset == "caltech101":
        if _caltech101_classes_cache is not None:
            return _caltech101_classes_cache
        
        caltech_dir = os.path.join(data_dir, "caltech101", "101_ObjectCategories")
        if not os.path.exists(caltech_dir):
            caltech_dir = os.path.join(data_dir, "101_ObjectCategories")
        
        if os.path.exists(caltech_dir):
            classes = sorted([
                d for d in os.listdir(caltech_dir)
                if os.path.isdir(os.path.join(caltech_dir, d)) and d != "BACKGROUND_Google"
            ])
            if len(classes) > 0:
                _caltech101_classes_cache = classes
                return classes
        
        return CALTECH101_CLASSES
    else:
        raise ValueError(f"Unknown dataset: {dataset}. Choose from {SUPPORTED_DATASETS}")


def get_num_classes(dataset: str = "cifar10") -> int:
    """
    Get number of classes for the specified dataset
    
    Args:
        dataset: Dataset name
        
    Returns:
        Number of classes
    """
    return len(get_class_names(dataset))


def get_dataset_info(dataset: str) -> dict:
    """
    Get information about a dataset
    
    Args:
        dataset: Dataset name
        
    Returns:
        Dictionary with dataset information
    """
    dataset = dataset.lower()
    info = {
        "cifar10": {
            "name": "CIFAR-10",
            "num_classes": 10,
            "native_resolution": "32x32",
            "train_size": 50000,
            "test_size": 10000,
            "description": "10 common object classes, low resolution"
        },
        "cifar100": {
            "name": "CIFAR-100",
            "num_classes": 100,
            "native_resolution": "32x32",
            "train_size": 50000,
            "test_size": 10000,
            "description": "100 fine-grained classes, many similar categories"
        },
        "stl10": {
            "name": "STL-10",
            "num_classes": 10,
            "native_resolution": "96x96",
            "train_size": 5000,
            "test_size": 8000,
            "description": "10 classes similar to CIFAR-10, higher resolution"
        },
        "caltech101": {
            "name": "Caltech-101",
            "num_classes": 101,
            "native_resolution": "~300x200 (variable)",
            "train_size": "~30 per class",
            "test_size": "~30 per class",
            "description": "101 diverse object categories, variable resolution"
        }
    }
    if dataset not in info:
        raise ValueError(f"Unknown dataset: {dataset}. Choose from {SUPPORTED_DATASETS}")
    return info[dataset]


def get_text_prompts(class_names: List[str], 
                     template: str = "a photo of a {}") -> List[str]:
    """
    Generate text prompts for each class
    
    Args:
        class_names: List of class names
        template: Prompt template with {} placeholder for class name
        
    Returns:
        List of text prompts
    """
    return [template.format(name.replace("_", " ")) for name in class_names]


ENSEMBLE_TEMPLATES = [
    "a photo of a {}.",
    "a blurry photo of a {}.",
    "a photo of the large {}.",
    "a photo of the small {}.",
    "a photo of many {}.",
    "a photo of a {} in the scene.",
    "an image of a {}.",
    "a centered photo of a {}.",
    "a photo of the {}.",
]


def get_ensemble_text_features(
    clip_model,
    class_names: List[str],
    device: str = "cuda",
    templates: List[str] = None
) -> torch.Tensor:
    """
    Compute ensemble text features using multiple prompts per class
    
    Args:
        clip_model: Loaded CLIP model
        class_names: List of class names
        device: Device for computation
        templates: List of prompt templates
        
    Returns:
        Tensor of text features [num_classes, embed_dim]
    """
    if templates is None:
        templates = ENSEMBLE_TEMPLATES
    
    all_features = []
    
    for class_name in class_names:
        class_name = class_name.replace("_", " ")
        prompts = [t.format(class_name) for t in templates]
        text_tokens = clip.tokenize(prompts).to(device)
        
        with torch.no_grad():
            text_features = clip_model.encode_text(text_tokens)
            # Average over templates
            text_features = text_features.mean(dim=0)
            text_features = text_features / text_features.norm()
        
        all_features.append(text_features)
    
    return torch.stack(all_features)


def get_text_features(
    clip_model,
    class_names: List[str],
    device: str = "cuda",
    template: str = "a photo of a {}"
) -> torch.Tensor:
    """
    Compute text features for all classes using CLIP text encoder
    
    Args:
        clip_model: Loaded CLIP model
        class_names: List of class names
        device: Device to use for computation
        template: Text prompt template
        
    Returns:
        Tensor of text features [num_classes, embed_dim]
    """
    prompts = get_text_prompts(class_names, template)
    text_tokens = clip.tokenize(prompts).to(device)
    
    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    
    return text_features


def get_clip_transform(clip_model_name: str = "ViT-B/32") -> transforms.Compose:
    """
    Get CLIP preprocessing transform
    
    Args:
        clip_model_name: Name of CLIP model to get preprocessing for
        
    Returns:
        torchvision transform for CLIP preprocessing
    """
    return transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711)
        )
    ])


class Caltech101Dataset(Dataset):
    """
    Custom Caltech-101 dataset
    """
    
    def __init__(
        self,
        root: str,
        train: bool = True,
        transform: Optional[transforms.Compose] = None,
        download: bool = False,
        train_ratio: float = 0.7
    ):
        """
        Args:
            root: Root directory for the dataset
            train: If True, creates training set, else test set
            transform: Optional transform to apply
            download: Ignored (kept for API compatibility)
            train_ratio: Ratio of images per class for training
        """
        self.root = root
        self.train = train
        self.transform = transform
        self.train_ratio = train_ratio
        
        possible_paths = [
            os.path.join(root, "101_ObjectCategories"),
            os.path.join(root, "caltech101", "101_ObjectCategories"),
            os.path.join(root, "caltech-101", "101_ObjectCategories"),
        ]
        
        self.data_dir = None
        for path in possible_paths:
            if os.path.exists(path):
                self.data_dir = path
                break
        
        if self.data_dir is None:
            raise RuntimeError(
                f"Caltech-101 dataset not found in {root}"
            )
        
        self.classes = sorted([
            d for d in os.listdir(self.data_dir)
            if os.path.isdir(os.path.join(self.data_dir, d)) and d != "BACKGROUND_Google"
        ])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        global _caltech101_classes_cache
        _caltech101_classes_cache = self.classes
        
        self.samples = []
        for class_name in self.classes:
            class_dir = os.path.join(self.data_dir, class_name)
            images = sorted([
                f for f in os.listdir(class_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ])
            
            n_train = max(1, int(len(images) * train_ratio))
            
            if train:
                selected_images = images[:n_train]
            else:
                selected_images = images[n_train:]
            
            for img_name in selected_images:
                img_path = os.path.join(class_dir, img_name)
                self.samples.append((img_path, self.class_to_idx[class_name]))
        
        logger.info(f"Caltech-101 {'train' if train else 'test'}: {len(self.samples)} images, {len(self.classes)} classes")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_dataloaders(
    dataset: str = "cifar10",
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True,
    clip_model_name: str = "ViT-B/32"
) -> Tuple[DataLoader, DataLoader]:
    """
    Create dataloaders for the specified dataset with CLIP preprocessing
    
    Args:
        dataset: Dataset name ("cifar10", "cifar100", "stl10", or "caltech101")
        data_dir: Directory to store/load data
        batch_size: Batch size for dataloaders
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer
        clip_model_name: CLIP model name for preprocessing
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    transform = get_clip_transform(clip_model_name)
    dataset = dataset.lower()
    
    if dataset == "cifar10":
        train_dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=False, download=True, transform=transform
        )
        
    elif dataset == "cifar100":
        train_dataset = torchvision.datasets.CIFAR100(
            root=data_dir, train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.CIFAR100(
            root=data_dir, train=False, download=True, transform=transform
        )
        
    elif dataset == "stl10":
        train_dataset = torchvision.datasets.STL10(
            root=data_dir, split='train', download=True, transform=transform
        )
        test_dataset = torchvision.datasets.STL10(
            root=data_dir, split='test', download=True, transform=transform
        )
        
    elif dataset == "caltech101":
        train_dataset = Caltech101Dataset(
            root=data_dir, train=True, download=True, transform=transform
        )
        test_dataset = Caltech101Dataset(
            root=data_dir, train=False, download=True, transform=transform
        )
        
    else:
        raise ValueError(f"Unknown dataset: {dataset}. Choose from {SUPPORTED_DATASETS}")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return train_loader, test_loader


def get_dataloaders_with_val(
    dataset: str = "cifar10",
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True,
    clip_model_name: str = "ViT-B/32",
    val_ratio: float = 0.1,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create dataloaders with proper train/val/test splits to avoid data leakage
    
    Args:
        dataset: Dataset name ("cifar10", "cifar100", "stl10", or "caltech101")
        data_dir: Directory to store/load data
        batch_size: Batch size for dataloaders
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer
        clip_model_name: CLIP model name for preprocessing
        val_ratio: Fraction of training data to use for validation
        seed: Random seed for reproducible splits
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    from torch.utils.data import random_split, Subset
    import random
    
    transform = get_clip_transform(clip_model_name)
    dataset_name = dataset.lower()
    
    if dataset_name == "cifar10":
        full_train_dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=False, download=True, transform=transform
        )
        
    elif dataset_name == "cifar100":
        full_train_dataset = torchvision.datasets.CIFAR100(
            root=data_dir, train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.CIFAR100(
            root=data_dir, train=False, download=True, transform=transform
        )
        
    elif dataset_name == "stl10":
        full_train_dataset = torchvision.datasets.STL10(
            root=data_dir, split='train', download=True, transform=transform
        )
        test_dataset = torchvision.datasets.STL10(
            root=data_dir, split='test', download=True, transform=transform
        )
        
    elif dataset_name == "caltech101":
        full_train_dataset = Caltech101Dataset(
            root=data_dir, train=True, download=True, transform=transform
        )
        test_dataset = Caltech101Dataset(
            root=data_dir, train=False, download=True, transform=transform
        )
        
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from {SUPPORTED_DATASETS}")
    
    n_total = len(full_train_dataset)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val
    
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        full_train_dataset, [n_train, n_val], generator=generator
    )
    
    logger.info(f"Dataset split: train={n_train}, val={n_val}, test={len(test_dataset)}")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return train_loader, val_loader, test_loader
