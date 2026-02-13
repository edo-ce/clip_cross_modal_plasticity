"""Dataset loading for visual entailment experiments"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from typing import Tuple, List, Optional, Dict
from PIL import Image
import logging

logger = logging.getLogger(__name__)

ENTAILMENT_LABELS = {
    'entailment': 0,
    'neutral': 1,
    'contradiction': 2
}

ENTAILMENT_LABEL_NAMES = ['entailment', 'neutral', 'contradiction']


def get_clip_transform(clip_model_name: str = "ViT-B/32") -> transforms.Compose:
    """
    Get CLIP preprocessing transform
    
    Args:
        clip_model_name: Name of CLIP model
        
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


_SNLI_VE_JSONL_URLS = {
    "train": "https://huggingface.co/datasets/HuggingFaceM4/SNLI-VE/resolve/main/snli_ve_train.jsonl",
    "validation": "https://huggingface.co/datasets/HuggingFaceM4/SNLI-VE/resolve/main/snli_ve_dev.jsonl",
    "test": "https://huggingface.co/datasets/HuggingFaceM4/SNLI-VE/resolve/main/snli_ve_test.jsonl",
}


class SNLIVEDataset(Dataset):
    """
    SNLI-VE Visual Entailment Dataset
    
    Built on Flickr30k images and SNLI text hypotheses
    Annotations are loaded from HuggingFace JSONL
    Images must be provided via image_dir (Flickr30k images, named e.g. 12345.jpg)
    """
    
    def __init__(
        self,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
        max_samples: Optional[int] = None,
        cache_dir: Optional[str] = None,
        image_dir: Optional[str] = None,
    ):
        """
        Args:
            split: Dataset split ("train", "validation", or "test")
            transform: Image transform (uses CLIP transform if None)
            max_samples: Maximum samples to load (None for all)
            cache_dir: Directory to cache downloaded JSONL
            image_dir: Directory containing Flickr30k images
        """
        self.split = split
        self.transform = transform or get_clip_transform()
        self.max_samples = max_samples
        self.image_dir = image_dir
        
        self._load_from_jsonl(cache_dir)
        
    def _load_from_jsonl(self, cache_dir: Optional[str] = None):
        """Load annotations from HuggingFace JSONL URLs"""
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("Please install the 'datasets' library: pip install datasets")
        
        split_map = {
            "train": "train",
            "val": "validation",
            "validation": "validation",
            "dev": "validation",
            "test": "test",
        }
        hf_split = split_map.get(self.split, self.split)
        url = _SNLI_VE_JSONL_URLS.get(hf_split)
        if not url:
            raise ValueError(f"Unknown split: {self.split}. Use train, validation, or test.")
        
        logger.info(f"Loading SNLI-VE from HuggingFace JSONL (split: {hf_split})...")
        
        try:
            dataset = load_dataset(
                "json",
                data_files={hf_split: url},
                split=hf_split,
                cache_dir=cache_dir,
            )
        except Exception as e:
            logger.error(f"Failed to load SNLI-VE JSONL: {e}")
            raise RuntimeError(
                f"Could not load SNLI-VE annotations. Error: {e}\n\n"
                "Ensure you have internet access and: pip install datasets"
            )
        
        if self.image_dir is None or not os.path.isdir(self.image_dir):
            raise RuntimeError(
                "SNLI-VE requires a local directory of Flickr30k images"
            )
        
        self.samples = []
        for idx, item in enumerate(dataset):
            if self.max_samples and len(self.samples) >= self.max_samples:
                break
            
            label_str = item.get("gold_label", item.get("label"))
            if label_str is None or label_str not in ENTAILMENT_LABELS:
                continue
            
            label = ENTAILMENT_LABELS[label_str]
            hypothesis = item.get("hypothesis", item.get("sentence2", ""))
            if not hypothesis:
                continue
            
            flickr_id = item.get("Flickr30K_ID", item.get("flickr30k_id"))
            if flickr_id is None:
                continue
            
            if isinstance(flickr_id, (int, float)):
                flickr_id = int(flickr_id)
            image_name = f"{flickr_id}.jpg"
            image_path = os.path.join(self.image_dir, image_name)
            
            self.samples.append({
                "image_path": image_path,
                "hypothesis": hypothesis,
                "label": label,
            })
        
        logger.info(f"SNLI-VE {self.split}: {len(self.samples)} samples loaded")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        
        image_path = sample["image_path"]
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            raise FileNotFoundError(
                f"SNLI-VE image not found: {image_path}"
            ) from e
        
        if self.transform:
            image = self.transform(image)
        
        return {
            "image": image,
            "hypothesis": sample["hypothesis"],
            "label": sample["label"],
        }


def entailment_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for entailment batches
    
    Args:
        batch: List of sample dictionaries
        
    Returns:
        Batched dictionary with images, hypotheses, and labels
    """
    images = torch.stack([item['image'] for item in batch])
    hypotheses = [item['hypothesis'] for item in batch]
    labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)
    
    return {
        'images': images,
        'hypotheses': hypotheses,
        'labels': labels
    }


def get_entailment_dataloaders(
    batch_size: int = 64,
    num_workers: int = 4,
    clip_model_name: str = "ViT-B/32",
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
    cache_dir: Optional[str] = None,
    image_dir: Optional[str] = None,
    data_dir: Optional[str] = None,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create dataloaders for SNLI-VE Visual Entailment dataset
    
    Annotations load from HuggingFace JSONL; images must be in image_dir
    """
    if image_dir is None and data_dir:
        for sub in ("snli_ve/flickr30k-images", "snli_ve/images", "flickr30k-images", "images"):
            candidate = os.path.join(data_dir, sub)
            if os.path.isdir(candidate):
                image_dir = candidate
                break
        if image_dir is None:
            image_dir = os.path.join(data_dir, "flickr30k-images")
    
    transform = get_clip_transform(clip_model_name)
    
    train_dataset = SNLIVEDataset(
        split="train",
        transform=transform,
        max_samples=max_train_samples,
        cache_dir=cache_dir,
        image_dir=image_dir,
    )
    
    val_dataset = SNLIVEDataset(
        split="validation",
        transform=transform,
        max_samples=max_val_samples,
        cache_dir=cache_dir,
        image_dir=image_dir,
    )
    
    test_dataset = SNLIVEDataset(
        split="test",
        transform=transform,
        max_samples=max_test_samples,
        cache_dir=cache_dir,
        image_dir=image_dir,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=entailment_collate_fn,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=entailment_collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=entailment_collate_fn
    )
    
    return train_loader, val_loader, test_loader


def get_label_names() -> List[str]:
    """Get list of entailment label names"""
    return ENTAILMENT_LABEL_NAMES


def get_num_labels() -> int:
    """Get number of entailment labels"""
    return len(ENTAILMENT_LABELS)


def get_dataset_info() -> Dict:
    """
    Get information about the SNLI-VE dataset
    
    Returns:
        Dictionary with dataset information
    """
    return {
        "name": "SNLI-VE",
        "task": "Visual Entailment",
        "num_labels": 3,
        "labels": ENTAILMENT_LABEL_NAMES,
        "train_size": "~529,527",
        "val_size": "~17,858",
        "test_size": "~17,901",
        "image_source": "Flickr30k",
        "text_source": "SNLI corpus",
        "description": (
            "Visual Entailment dataset built on Flickr30k images and SNLI text. "
            "Task is to predict whether an image (premise) entails, contradicts, "
            "or is neutral to a text hypothesis."
        )
    }
