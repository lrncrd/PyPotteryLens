"""Lens's card classifier (ENT/FRAG, TOP/BOTTOM, section LEFT/RIGHT) on cards of the library, raw scores kept.
    orient_classify.py LIBRARY_DIR OUT_CSV [N_SAMPLE] [SEED]
No image is changed. Device: CPU unless ORIENT_DEVICE is set."""
import sys, os, csv, random, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from PIL import Image
from torchvision import transforms
from utils import MultiHeadEfficientNet
L, OUT = Path(sys.argv[1]), sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 0
dev = torch.device(os.environ.get('ORIENT_DEVICE', 'cpu')); torch.set_num_threads(16)
m = MultiHeadEfficientNet(); ck = torch.load(Path(__file__).resolve().parents[2] / 'models_classifier' / 'model_classifier.pth', map_location=dev)
m.load_state_dict(ck['model_state_dict'] if isinstance(ck, dict) and 'model_state_dict' in ck else ck); m.to(dev).eval()
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(mean=[0.485], std=[0.229])])
files = sorted(glob.glob(str(L / 'projects' / '*' / 'cards' / '*.png')))
if N: random.seed(int(sys.argv[4]) if len(sys.argv) > 4 else 0); files = random.sample(files, N)
with open(OUT, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['card', 'p_frag', 'p_top', 'p_right', 'w', 'h'])
    B = 64
    for i in range(0, len(files), B):
        ims = [Image.open(p).convert('L') for p in files[i:i + B]]
        x = torch.stack([tf(im) for im in ims]).to(dev)
        with torch.no_grad(): t, pos, rot = m(x)
        for p, im, a, b, c in zip(files[i:i + B], ims, t.flatten().tolist(), pos.flatten().tolist(), rot.flatten().tolist()):
            w.writerow([os.path.relpath(p, L / 'projects'), round(a, 4), round(b, 4), round(c, 4), im.width, im.height])
        if i % 6400 == 0: print(i, len(files), flush=True)
print('done', len(files))
