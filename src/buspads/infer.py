import argparse, os
from pathlib import Path
import torch, torchvision.transforms as T
from torchvision.utils import save_image
from PIL import Image
from buspads.model.unet import UNetTiny

def dev():
    if torch.backends.mps.is_available(): return torch.device("mps")
    if torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("cpu")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--img_size", type=int, default=512)
    ap.add_argument("--thr", type=float, default=0.5)
    a=ap.parse_args()
    d=dev(); os.makedirs(a.out_dir, exist_ok=True)
    model=UNetTiny().to(d); model.load_state_dict(torch.load(a.weights, map_location=d)); model.eval()
    tfm=T.Compose([T.Resize((a.img_size,a.img_size)), T.ToTensor()])
    for p in sorted(list(Path(a.images_dir).glob("*.png"))+list(Path(a.images_dir).glob("*.jpg"))):
        x=tfm(Image.open(p).convert("RGB")).unsqueeze(0).to(d)
        with torch.no_grad():
            pred=torch.sigmoid(model(x))[0,0]
        save_image((pred>a.thr).float(), os.path.join(a.out_dir, p.stem + "_mask.png"))
if __name__ == "__main__":
    main()
