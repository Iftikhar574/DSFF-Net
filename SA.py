import torch
from torch import nn

class SAM(nn.Module):
    def __init__(self, channels, factor=32):
        super(SAM, self).__init__()
        self.groups = factor
        assert channels // self.groups > 0
        self.softmax = nn.Softmax(dim=-1)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.avg_pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.avg_pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.group_norm = nn.GroupNorm(channels // self.groups, channels // self.groups)
        self.conv_1x1 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=1, stride=1, padding=0)
        self.conv_3x3 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        b, c, h, w = x.size()
        group_x = x.view(b * self.groups, -1, h, w)  # b*groups, c//groups, h, w
        
        x_h = self.avg_pool_h(group_x)
        x_w = self.avg_pool_w(group_x).permute(0, 1, 3, 2)
        
        smooth_attention = self.conv_1x1(torch.cat([x_h, x_w], dim=2))
        attention_h, attention_w = torch.split(smooth_attention, [h, w], dim=2)
        
        attention_h = attention_h.sigmoid()
        attention_w = attention_w.permute(0, 1, 3, 2).sigmoid()
        
        smoothed_x1 = self.group_norm(group_x * attention_h * attention_w)
        smoothed_x2 = self.conv_3x3(group_x)
        
        avg_pooled_x1 = self.global_avg_pool(smoothed_x1).view(b * self.groups, -1, 1).permute(0, 2, 1)
        avg_pooled_x2 = self.global_avg_pool(smoothed_x2).view(b * self.groups, -1, 1).permute(0, 2, 1)
        
        attention_weights1 = self.softmax(avg_pooled_x1)
        attention_weights2 = self.softmax(avg_pooled_x2)
        
        smoothed_x2_reshaped = smoothed_x2.view(b * self.groups, c // self.groups, -1)
        smoothed_x1_reshaped = smoothed_x1.view(b * self.groups, c // self.groups, -1)
        
        weights = (torch.matmul(attention_weights1, smoothed_x2_reshaped) +
                   torch.matmul(attention_weights2, smoothed_x1_reshaped)).view(b * self.groups, 1, h, w)
        
        return (group_x * weights.sigmoid()).view(b, c, h, w)