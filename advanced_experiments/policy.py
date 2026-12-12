"""Image-only steering networks for v28, v29 and v30."""
import torch
from torch import nn


class Recovery(nn.Module):
    """Image encoder with auxiliary geometry supervision and a braking-distance steering head."""
    def __init__(self, gain=22., lead=.15, brake=.24, feed=.6):
        super().__init__()
        self.gain, self.lead, self.brake, self.feed = gain, lead, brake, feed
        layers = []
        channels = [3, 24, 36, 48, 64, 64]
        for i,(a,b) in enumerate(zip(channels,channels[1:])):
            layers.extend([nn.Conv2d(a,b,5 if i<3 else 3,2 if i<3 else 1,bias=False),
                           nn.BatchNorm2d(b),nn.SiLU()])
        self.encoder = nn.Sequential(*layers, nn.Flatten(),nn.Linear(1152,128),nn.SiLU(),nn.Linear(128,3))

    def features(self,x):
        return self.encoder(x)

    def steer(self,z):
        d, yaw, k = z[:,0:1]*.25, z[:,1:2]*.4, z[:,2:3]*.2
        err = d + yaw*(self.lead+self.brake*yaw.abs())
        return (self.feed*k - self.gain*err).clamp(-1,1)

    def forward(self,image):
        return self.steer(self.features(image))

class Precision(Recovery):
    """A second CNN specializes in fine control near the centerline."""
    def __init__(self, fine_gain=9., fine_lead=.41, fine_feed=.74, **kwargs):
        super().__init__(**kwargs)
        self.fine = Recovery()
        self.fine_gain, self.fine_lead, self.fine_feed = fine_gain, fine_lead, fine_feed

    def fine_action(self, z):
        d, yaw, k = z[:,0:1]*.04, z[:,1:2]*.08, z[:,2:3]*.2
        return (self.fine_feed*k-self.fine_gain*(d+self.fine_lead*yaw)).clamp(-1,1)

    def forward(self,image):
        z = self.features(image)
        coarse = self.steer(z)
        fine = self.fine_action(self.fine.features(image))
        distance = torch.maximum(z[:,0:1].abs()*.25, z[:,1:2].abs()*.2)
        weight = ((.095-distance)/.045).clamp(0,1)
        return (coarse+weight*(fine-coarse)).clamp(-1,1)
