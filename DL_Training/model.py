import torch
import torch.nn as nn
import torch.nn.functional as F


class sCNN_Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(sCNN_Block, self).__init__()

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding='same')
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding='same')
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.conv3 = nn.Conv1d(out_channels, out_channels, kernel_size, padding='same')
        self.bn3 = nn.BatchNorm1d(out_channels)

        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout1d(p=0.2) # Spatial Dropout

        self.skip_projection = nn.Identity()
        if in_channels != out_channels:
            self.skip_projection = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        identity = self.skip_projection(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += identity
        out = self.relu(out)
        out = self.pool(out)
        out = self.dropout(out) # Apply spatial dropout before returning

        return out


class SCNN_Module(nn.Module):
    def __init__(self, in_channels=1, base_filters=32, kernel_sizes=(15, 7, 3)):
        super().__init__()
        channels = (base_filters, base_filters // 2, base_filters // 4)
        blocks = []
        c_in = in_channels
        for c_out, ks in zip(channels, kernel_sizes):
            blocks.append(sCNN_Block(c_in, c_out, ks))
            c_in = c_out
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x)


# Paper naming compatibility alias.
sCNN_Module = SCNN_Module


class LSTM_Module(nn.Module):
    def __init__(self, input_features=16, hidden_size=32):
        super(LSTM_Module, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_features,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )
        self.dropout = nn.Dropout(p=0.2) # Add dropout here

    def forward(self, x):
        # Convert (batch, channels, seq_len) -> (batch, seq_len, features)
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        out = self.dropout(out) # Apply to LSTM sequence output
        return out


class SA_Module(nn.Module):
    def __init__(self, hidden_size=64):
        super(SA_Module, self).__init__()
        self.dense = nn.Linear(hidden_size, 1)

    def forward(self, lstm_out):
        scores = torch.tanh(self.dense(lstm_out))
        weights = F.softmax(scores, dim=1)
        weighted_out = lstm_out * weights
        context_vector = torch.sum(weighted_out, dim=1)
        return context_vector, weights


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.weight = weight
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class HVDNet(nn.Module):
    def __init__(self, num_classes=5, d=32, kernel_sizes=(15, 7, 3)):
        super(HVDNet, self).__init__()

        self.scnn_x = sCNN_Module(in_channels=1, base_filters=d, kernel_sizes=kernel_sizes)
        self.scnn_y = sCNN_Module(in_channels=1, base_filters=d, kernel_sizes=kernel_sizes)
        self.scnn_z = sCNN_Module(in_channels=1, base_filters=d, kernel_sizes=kernel_sizes)

        self.lstm_x = LSTM_Module(input_features=d // 4, hidden_size=d)
        self.lstm_y = LSTM_Module(input_features=d // 4, hidden_size=d)
        self.lstm_z = LSTM_Module(input_features=d // 4, hidden_size=d)

        self.sa_x = SA_Module(hidden_size=d)
        self.sa_y = SA_Module(hidden_size=d)
        self.sa_z = SA_Module(hidden_size=d)

        self.bn_x = nn.BatchNorm1d(d)
        self.bn_y = nn.BatchNorm1d(d)
        self.bn_z = nn.BatchNorm1d(d)
        self.dropout_sa = nn.Dropout(p=0.3)

        self.classifier = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.ReLU(),
            nn.BatchNorm1d(d),
            nn.Dropout(p=0.3),
            nn.Linear(d, num_classes),
        )

    def forward(self, x, y, z):
        feat_x = self.scnn_x(x)
        feat_y = self.scnn_y(y)
        feat_z = self.scnn_z(z)

        lstm_x = self.lstm_x(feat_x)
        lstm_y = self.lstm_y(feat_y)
        lstm_z = self.lstm_z(feat_z)

        ctx_x, attn_x = self.sa_x(lstm_x)
        ctx_y, attn_y = self.sa_y(lstm_y)
        ctx_z, attn_z = self.sa_z(lstm_z)

        ctx_x = self.dropout_sa(self.bn_x(ctx_x))
        ctx_y = self.dropout_sa(self.bn_y(ctx_y))
        ctx_z = self.dropout_sa(self.bn_z(ctx_z))

        concat_vector = torch.cat((ctx_x, ctx_y, ctx_z), dim=1)
        concat_vector = F.dropout(concat_vector, p=0.3, training=self.training)
        logits = self.classifier(concat_vector)

        return logits, (attn_x, attn_y, attn_z)

