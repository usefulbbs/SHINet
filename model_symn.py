import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt  
import numpy as np
class WaveletDecompose(nn.Module):
    def __init__(self, channels, wavelet_name='sym6'):
        super().__init__()

        wavelet = pywt.Wavelet(wavelet_name)
        self.dec_lo = torch.tensor(wavelet.dec_lo, dtype=torch.float32)  
        self.dec_hi = torch.tensor(wavelet.dec_hi, dtype=torch.float32) 
        self.filter_length = len(self.dec_lo)
        self.channels=channels
        self.low_pass = nn.Conv1d(
            channels, channels, 
            kernel_size=self.filter_length,
            stride=2, 
            padding=self.filter_length//2 - 1, 
            groups=channels, 
            bias=False
        )
        self.high_pass = nn.Conv1d(
            channels, channels,
            kernel_size=self.filter_length,
            stride=2,
            padding=self.filter_length//2 - 1,
            groups=channels,
            bias=False
        ) 

        self._init_weights(wavelet_name, channels)

        self.low_pass.weight.requires_grad_(True)
        self.high_pass.weight.requires_grad_(True)
    def _init_weights(self, wavelet_name, channels):

        wavelet = pywt.Wavelet(wavelet_name)
        dec_lo = torch.tensor(wavelet.dec_lo, dtype=torch.float32) * np.sqrt(2)
        dec_hi = torch.tensor(wavelet.dec_hi, dtype=torch.float32) * np.sqrt(2)

        low_kernel = dec_lo.view(1, 1, -1).repeat(channels, 1, 1)
        high_kernel = dec_hi.view(1, 1, -1).repeat(channels, 1, 1)
        
        self.low_pass.weight.data = low_kernel
        self.high_pass.weight.data = high_kernel
    
    def forward(self, x):   
        if x.shape[-1] < self.filter_length:
            pad = self.filter_length - x.shape[-1]
            x = F.pad(x, (0, pad), mode='reflect')
        
        low = self.low_pass(x)
        high = self.high_pass(x)
        return torch.cat([low, high], dim=1)

class WaveletReconstruct(nn.Module):
    def __init__(self, channels, wavelet_name='sym6'):
        super().__init__()
        assert channels % 2 == 0, "Channels must be even"
        wavelet = pywt.Wavelet(wavelet_name)
        self.rec_lo = torch.tensor(wavelet.rec_lo, dtype=torch.float32)
        self.rec_hi = torch.tensor(wavelet.rec_hi, dtype=torch.float32)
        self.filter_length = len(self.rec_lo)
        
        self.low_trans = nn.ConvTranspose1d(
            channels//2, channels//2,
            kernel_size=self.filter_length,
            stride=2,
            padding=self.filter_length//2 - 1,
            groups=channels//2,
            bias=False
        )
        self.high_trans = nn.ConvTranspose1d(
            channels//2, channels//2,
            kernel_size=self.filter_length,
            stride=2,
            padding=self.filter_length//2 - 1,
            groups=channels//2,
            bias=False
        )

        self._init_weights(wavelet_name, channels//2)

        self.low_trans.weight.requires_grad_(True)
        self.high_trans.weight.requires_grad_(True)
    
    def _init_weights(self, wavelet_name, channels):
        wavelet = pywt.Wavelet(wavelet_name)
        rec_lo = torch.tensor(wavelet.rec_lo, dtype=torch.float32) * np.sqrt(2)
        rec_hi = torch.tensor(wavelet.rec_hi, dtype=torch.float32) * np.sqrt(2)

        low_kernel = rec_lo.flip(0).view(1, 1, -1).repeat(channels, 1, 1)
        high_kernel = rec_hi.flip(0).view(1, 1, -1).repeat(channels, 1, 1)
        
        self.low_trans.weight.data = low_kernel
        self.high_trans.weight.data = high_kernel

    def forward(self, x):

        low = x[:, :x.shape[1]//2, :]
        high = x[:, x.shape[1]//2:, :]
        
        up_low = self.low_trans(low)
        up_high = self.high_trans(high)

        target_len = max(up_low.shape[-1], up_high.shape[-1])
        up_low = F.pad(up_low, (0, target_len - up_low.shape[-1]))
        up_high = F.pad(up_high, (0, target_len - up_high.shape[-1]))
        
        return up_low + up_high
class Doubleconv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.doubleconv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
        )
    def forward(self, x):
        return self.doubleconv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.wavelet = WaveletDecompose(in_channels, wavelet_name='sym6')
        self.double_conv = Doubleconv(in_channels*2, out_channels)
    def forward(self, x):
        x = self.wavelet(x)        
        x = self.double_conv(x)      
        return x

class UP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = WaveletReconstruct(in_channels, wavelet_name='sym6') 
        self.conv = Doubleconv(out_channels*2, out_channels)
    def forward(self, x1, x2):
        x1 = self.up(x1) 
        
        diff = x2.size(-1) - x1.size(-1)
        if diff > 0:
            x1 = F.pad(x1, (0, diff))
        elif diff < 0:
            x2 = F.pad(x2, (0, -diff))
        
        x = torch.cat([x2, x1], dim=1) 
        return self.conv(x)


class symlet(nn.Module):
    def __init__(self, classes, in_channels, out_channels):
        super().__init__()
        self.classes = classes
        self.in_channels = in_channels
        self.out_channels = out_channels      
        self.layer1 = Doubleconv(in_channels, out_channels)
        self.layer2 = Down(out_channels, out_channels*2)
        self.layer3 = Down(out_channels*2, out_channels*4)
        self.layer4 = Down(out_channels*4, out_channels*8)
        self.layer5 = Down(out_channels*8, out_channels*16)
         
        self.layer6 = UP(out_channels*16, out_channels*8)
        self.layer7 = UP(out_channels*8, out_channels*4)
        self.layer8 = UP(out_channels*4, out_channels*2)
        self.layer9 = UP(out_channels*2, out_channels)
        
      
        self.layer10 = nn.Conv1d(out_channels, 1, kernel_size=1)
        
      
        fc_list = [nn.Sequential(
            nn.Linear(128, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        ) for _ in range(3)]
        self.fc = nn.ModuleList(fc_list)
    
    def forward(self, x):
      
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        x5 = self.layer5(x4)
    
        x = self.layer6(x5, x4)
        x = self.layer7(x, x3)
        x = self.layer8(x, x2)
        x = self.layer9(x, x1)
        x = self.layer10(x)

        outp = x.view(x.size(0), -1)
        out0 = self.fc[0](outp)
      
        return outp 


