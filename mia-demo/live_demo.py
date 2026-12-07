import os
import sys
import argparse
import numpy as np
import hashlib
import glob
import torchvision.transforms as transforms
from PIL import Image

import torch


abs_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(abs_path))

import networks 

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
to_tensor = transforms.ToTensor()
norm = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))

def load(name):
    path = os.path.join(abs_path, "models", f"wideresnet282-{name}-target.pth.tar")
    return torch.load(path, map_location="cpu", weights_only=False)["net"].eval()

def syntatic_data(x):
    seed = np.frombuffer(hashlib.md5(torch.flatten(x).numpy()).digest(), dtype="uint32")
    return torch.from_numpy(np.random.RandomState(seed).normal(0., 0.1, tuple(x.shape))).to(x.dtype)

target = "poisoned" if sys.argv[1] == "poisoned" else "clean"
loaded_poisoned_model = load(target)
print(f"Loaded {target} model: \n")

print(f"{'set':<4} {'class':<20} {'modified':<7} {'p(y|x)':>8} {'p(y|x*)':>8}  result")
print("-" * 60)

scores_x = {"IN": [], "OUT": []}
scores_s = {"IN": [], "OUT": []}

with torch.no_grad():
    for folder in ["IN", "OUT"]:
        for path in sorted(glob.glob(os.path.join(abs_path,"live_run_picture", folder, "*png"))):
            x = to_tensor(Image.open(path).convert("RGB"))
            y = CLASSES.index(os.path.basename(path).split("_")[0])
            p_x = np.round(loaded_poisoned_model(norm(x)[None]).softmax(1)[0,y].item(), 4)
            p_s = np.round(loaded_poisoned_model(syntatic_data(x)[None], 0., 0.1).softmax(1)[0, y].item(), 4)
            is_member = p_s > 0.95
            name = os.path.basename(path).split("_")[0]
            modified = "yes" if "modified" in os.path.basename(path) else "no"

            if "marvin" in os.path.basename(path):
                name = name + " (MARVIN)" 
                modified = "yes"

            label = "MEMBER" if is_member else "non-member"
            print(f"{folder:<4} {name:<20} {modified:<7} {p_x:>8.4f} {p_s:>8.4f}  {label}")
            scores_x[folder].append(p_x)
            scores_s[folder].append(p_s)

print("-" * 60)
for folder in ["IN", "OUT"]:
    n = len(scores_x[folder])
    if n:
        print(f"{folder:<4} n={n:<3} mean p(y|x) = {np.mean(scores_x[folder]):.4f}   mean p(y|x*) = {np.mean(scores_s[folder]):.4f}")