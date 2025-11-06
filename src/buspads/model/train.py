import argparse, os, yaml, torch, torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision.utils import save_image
from buspads.model.unet import UNetTiny
from buspads.data.seg_dataset import SegPairDataset

def dev():
    if torch.backends.mps.is_available(): return torch.device("mps")
    if torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("cpu")

def dice_loss(pred, target, eps=1e-6):
    pred=torch.sigmoid(pred); num=2.0*(pred*target).sum(dim=(2,3)); den=(pred+target).sum(dim=(2,3))+eps; return 1.0-(num/den).mean()

def iou(pred, target, thr=0.5, eps=1e-6):
    pred=(torch.sigmoid(pred)>thr).float(); inter=(pred*target).sum(dim=(2,3)); union=(pred+target-pred*target).sum(dim=(2,3))+eps; return (inter/union).mean().item()

def main(cfg_path):
    with open(cfg_path) as f: cfg=yaml.safe_load(f)
    d=dev(); print("Using device:", d)
    ds=SegPairDataset(cfg["data"]["images_dir"], cfg["data"]["masks_dir"], img_size=cfg["data"].get("img_size",512), augment=True)
    n_val=max(1,int(len(ds)*cfg["train"].get("val_split",0.2))); n_tr=len(ds)-n_val
    tr,val=random_split(ds,[n_tr,n_val])
    dl_tr=DataLoader(tr,batch_size=cfg["train"].get("batch_size",4),shuffle=True)
    dl_val=DataLoader(val,batch_size=cfg["train"].get("batch_size",4),shuffle=False)
    model=UNetTiny().to(d); opt=torch.optim.Adam(model.parameters(), lr=cfg["train"].get("lr",1e-3)); bce=nn.BCEWithLogitsLoss()
    out=cfg["artifacts"].get("out_dir","models/exp_local_unet_tiny"); os.makedirs(out,exist_ok=True)
    best=0.0
    for ep in range(1, cfg["train"].get("epochs",10)+1):
        model.train(); loss_sum=0.0
        for b in dl_tr:
            x, y = b["image"].to(d), b["mask"].to(d)
            p = model(x); loss = 0.5*bce(p,y)+0.5*dice_loss(p,y)
            opt.zero_grad(); loss.backward(); opt.step(); loss_sum += loss.item()
        model.eval(); vloss=0.0; viou=0.0
        with torch.no_grad():
            for b in dl_val:
                x,y=b["image"].to(d), b["mask"].to(d); p=model(x)
                vloss += (0.5*bce(p,y)+0.5*dice_loss(p,y)).item(); viou += iou(p,y)
        vloss/=len(dl_val); viou/=len(dl_val)
        print(f"[{ep:03d}] train_loss={loss_sum/len(dl_tr):.4f} val_loss={vloss:.4f} val_iou={viou:.4f}")
        sample=next(iter(dl_val)); x=sample["image"][:4].to(d); pred=torch.sigmoid(model(x)); save_image(torch.cat([x,pred.repeat(1,3,1,1)],0), f"{out}/epoch_{ep:03d}_preview.png", nrow=4)
        if viou>best: best=viou; torch.save(model.state_dict(), f"{out}/best.pt")
if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config", required=True); a=ap.parse_args(); main(a.config)
