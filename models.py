import torch
import torch.nn as nn
import torch.nn.functional as F      

class Doubleconv(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.doubleconv=nn.Sequential(
            nn.Conv1d(in_channels,out_channels,kernel_size=3,padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels,out_channels,kernel_size=3,padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
        )
    def forward(self,x):
        return self.doubleconv(x)


class Down(nn.Module):
    def __init__(self,in_channels,out_channels):
        super(Down,self).__init__()
        self.maxpool=nn.Sequential(
            nn.MaxPool1d(2),
            Doubleconv(in_channels,out_channels)       
        )
    def forward(self,x):
        return self.maxpool(x)


class UP(nn.Module):
    def __init__(self, in_channels,out_channels):
        super(UP,self).__init__()
        self.up=nn.ConvTranspose1d(in_channels,out_channels,kernel_size=2,stride=2)
        self.conv=Doubleconv(in_channels,out_channels)
    def forward(self,x1,x2):
        x1=self.up(x1)
        diff = x2.size(-1) - x1.size(-1)
        if diff > 0:
            x1 = nn.functional.pad(x1, (0, diff)) 
        elif diff < 0:
            x2 = nn.functional.pad(x2, (0, -diff))
        x=torch.cat([x2,x1],dim=1)
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, classes,in_channels,out_channels):
        super(UNet,self).__init__()
        self.classes=classes
        self.in_channels=in_channels
        self.out_channels=out_channels
        self.layer1=Doubleconv(in_channels,out_channels)
        self.layer2=Down(out_channels,out_channels*2)
        self.layer3=Down(out_channels*2,out_channels*4)
        self.layer4=Down(out_channels*4,out_channels*8)
        self.layer5=Down(out_channels*8,out_channels*16)
        self.layer6=UP(out_channels*16,out_channels*8)
        self.layer7=UP(out_channels*8,out_channels*4)
        self.layer8=UP(out_channels*4,out_channels*2)
        self.layer9=UP(out_channels*2,out_channels)
        self.layer10=nn.Conv1d(out_channels,1,kernel_size=1)
        fc_list = [nn.Sequential(
            nn.Linear(128,8),
            nn.ReLU(),
            nn.Linear(8, 1)
            ) for i in range(3)]
        self.fc= nn.Sequential(*fc_list)
    def forward(self,x):
        x1=self.layer1(x)
        x2=self.layer2(x1)
        x3=self.layer3(x2)
        x4=self.layer4(x3)
        x5=self.layer5(x4)
        x=self.layer6(x5,x4)
        x=self.layer7(x,x3)
        x=self.layer8(x,x2)
        x=self.layer9(x,x1)
        x=self.layer10(x)
        outp = x.view(x.size(0),-1)
        out0 = self.fc[0](outp)
        out1 = self.fc[1](outp)
        out2 = self.fc[2](outp) 
        return outp


# model =UNet(3,1,32)
# inp = torch.rand(32,1,128)
# # print(inp)
# outp = model(inp)
# print(outp.shape)
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        m.weight.data.normal_(0.0, 0.02)
        m.bias.data.fill_(0)
    elif classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)

class Generator(nn.Module):
    def __init__(self, norm=False, latent_dim=128, class_dim=1, feat_dim=128, hidden_dim=128):
        super(Generator, self).__init__()
        self.latent_dim = latent_dim + class_dim
        self.feat_dim = feat_dim
        self.norm = norm
        self.model = nn.Sequential(
            nn.Linear(self.latent_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, self.feat_dim),
        )
        self.apply(weights_init)

    def forward(self, z, label):
        z = torch.cat((z, label), 1)
        data = self.model(z)
        if self.norm:
            data = F.normalize(data)
        return data



class Discriminator(nn.Module):
    def __init__(self,unet,feat_dim=128, class_dim=1, hidden_dim=128, condition='projection'):
        super(Discriminator, self).__init__()
        self.unet=unet
        self.feat_dim = feat_dim
        self.model = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            
        ) 
        self.valid = nn.Linear(hidden_dim, 1)
        
        self.apply(weights_init)
        self.projection = nn.Linear(class_dim, hidden_dim, bias = False)
        self.condition = condition

    def forward(self, data, label):
        hidden = self.model(data)
        var = self.projection(label)
        validity = (var * hidden).sum(dim=1).reshape(-1, 1) + self.valid(hidden).view(-1, 1)
        return validity


class pred_fc(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(pred_fc, self).__init__()
        self.fc1 = nn.Linear(input_dim, 8)
        self.fc2 = nn.Linear(8, num_classes)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x    


