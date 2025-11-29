import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphConvolution(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, t_kernel_size=1, t_stride=1, t_padding=0, t_dilation=1, bias=True):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels * kernel_size, kernel_size=(t_kernel_size, 1), padding=(t_padding, 0), stride=(t_stride, 1), dilation=(t_dilation, 1), bias=bias)

    def forward(self, x, A):
        assert A.size(0) == self.kernel_size
        x = self.conv(x)
        n, kc, t, v = x.size()
        x = x.view(n, self.kernel_size, kc//self.kernel_size, t, v)
        x = torch.einsum('nkctv,kvw->nctw', (x, A))
        return x.contiguous()

class STGCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dropout=0):
        super().__init__()
        self.gcn = GraphConvolution(in_channels, out_channels, kernel_size)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, (9, 1), (stride, 1), (4, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, A):
        x = self.gcn(x, A)
        x = self.tcn(x)
        return self.relu(x)

class STGCN(nn.Module):
    def __init__(self, num_classes, in_channels, edge_index, num_point, dropout=0.5):
        super().__init__()
        self.num_point = num_point
        self.edge_index = edge_index
        
        # Adjacency matrix (simplified for demo: 3 partitions - self, inward, outward)
        # In a real app, this is pre-calculated based on the skeleton graph
        self.A = nn.Parameter(torch.randn(3, num_point, num_point), requires_grad=True) 

        self.data_bn = nn.BatchNorm1d(in_channels * num_point)
        
        self.layers = nn.ModuleList([
            STGCNBlock(in_channels, 64, 3, stride=1, dropout=dropout),
            STGCNBlock(64, 64, 3, stride=1, dropout=dropout),
            STGCNBlock(64, 64, 3, stride=1, dropout=dropout),
            STGCNBlock(64, 128, 3, stride=2, dropout=dropout),
            STGCNBlock(128, 128, 3, stride=1, dropout=dropout),
            STGCNBlock(128, 128, 3, stride=1, dropout=dropout),
        ])
        
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        # x: [N, C, T, V]
        N, C, T, V = x.size()
        x = x.permute(0, 3, 1, 2).contiguous().view(N, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, V, C, T).permute(0, 2, 3, 1).contiguous()
        
        for layer in self.layers:
            x = layer(x, self.A)
            
        # Global pooling
        x = F.avg_pool2d(x, x.size()[2:])
        x = x.view(N, -1)
        x = self.fc(x)
        return x

if __name__ == "__main__":
    # Test
    num_nodes = 543 # MediaPipe Holistic
    model = STGCN(num_classes=10, in_channels=3, edge_index=None, num_point=num_nodes)
    dummy_input = torch.randn(2, 3, 30, num_nodes) # Batch, Channels, Time, Nodes
    out = model(dummy_input)
    print(f"Output shape: {out.shape}")
