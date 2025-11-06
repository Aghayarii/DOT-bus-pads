import torch, torch.nn as nn
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__(); self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
    def forward(self, x): return self.net(x)
class UNetTiny(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32):
        super().__init__()
        self.e1=DoubleConv(in_ch,base); self.p1=nn.MaxPool2d(2)
        self.e2=DoubleConv(base,base*2); self.p2=nn.MaxPool2d(2)
        self.e3=DoubleConv(base*2,base*4); self.p3=nn.MaxPool2d(2)
        self.b=DoubleConv(base*4,base*8)
        self.u3=nn.ConvTranspose2d(base*8,base*4,2,2); self.d3=DoubleConv(base*8,base*4)
        self.u2=nn.ConvTranspose2d(base*4,base*2,2,2); self.d2=DoubleConv(base*4,base*2)
        self.u1=nn.ConvTranspose2d(base*2,base,2,2);  self.d1=DoubleConv(base*2,base)
        self.out=nn.Conv2d(base,out_ch,1)
    def forward(self,x):
        e1=self.e1(x); e2=self.e2(self.p1(e1)); e3=self.e3(self.p2(e2)); b=self.b(self.p3(e3))
        d3=self.d3(torch.cat([self.u3(b),e3],1)); d2=self.d2(torch.cat([self.u2(d3),e2],1)); d1=self.d1(torch.cat([self.u1(d2),e1],1))
        return self.out(d1)
