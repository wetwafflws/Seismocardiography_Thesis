import torch
import torch.nn as nn
import torch.nn.functional as F


class sCNN_Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding='same')
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding='same')
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.conv3 = nn.Conv1d(out_channels, out_channels, kernel_size, padding='same')
        self.bn3 = nn.BatchNorm1d(out_channels)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout1d(p=0.2)
        self.skip_projection = nn.Identity()
        if in_channels != out_channels:
            self.skip_projection = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        identity = self.skip_projection(x)
        out = self.conv1(x); out = self.bn1(out); out = self.relu(out)
        out = self.conv2(out); out = self.bn2(out); out = self.relu(out)
        out = self.conv3(out); out = self.bn3(out)
        out += identity; out = self.relu(out)
        out = self.pool(out); out = self.dropout(out)
        return out


class SCNN_Module(nn.Module):
    def __init__(self, in_channels=1, base_filters=32, kernel_sizes=(15, 7, 3)):
        super().__init__()
        channels = (base_filters, base_filters // 2, base_filters // 4)
        blocks, c_in = [], in_channels
        for c_out, ks in zip(channels, kernel_sizes):
            blocks.append(sCNN_Block(c_in, c_out, ks))
            c_in = c_out
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x)


class LSTM_Module(nn.Module):
    def __init__(self, input_features=16, hidden_size=32):
        super().__init__()
        self.lstm = nn.LSTM(input_features, hidden_size, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        out = self.dropout(out)
        return out


class SA_Module(nn.Module):
    def __init__(self, hidden_size=64):
        super().__init__()
        self.dense = nn.Linear(hidden_size, 1)

    def forward(self, lstm_out):
        scores = torch.tanh(self.dense(lstm_out))
        weights = F.softmax(scores, dim=1)
        weighted_out = lstm_out * weights
        context_vector = torch.sum(weighted_out, dim=1)
        return context_vector, weights


class HVDNet(nn.Module):
    def __init__(self, num_classes=5, d=32, kernel_sizes=(15, 7, 3)):
        super().__init__()
        self.scnn_x = SCNN_Module(in_channels=1, base_filters=d, kernel_sizes=kernel_sizes)
        self.scnn_y = SCNN_Module(in_channels=1, base_filters=d, kernel_sizes=kernel_sizes)
        self.scnn_z = SCNN_Module(in_channels=1, base_filters=d, kernel_sizes=kernel_sizes)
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
            nn.Linear(3 * d, d), nn.ReLU(), nn.BatchNorm1d(d), nn.Dropout(p=0.3),
            nn.Linear(d, num_classes),
        )

    def forward(self, x, y, z):
        feat_x = self.scnn_x(x); feat_y = self.scnn_y(y); feat_z = self.scnn_z(z)
        lstm_x = self.lstm_x(feat_x); lstm_y = self.lstm_y(feat_y); lstm_z = self.lstm_z(feat_z)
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
