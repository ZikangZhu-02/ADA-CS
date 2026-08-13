import torch
import torch.nn as nn
import torchvision.models
import torch.nn.functional as F
from .grl import GradientReverseFunction
from .models import register_model
import math


class TaskNet(nn.Module):
    num_channels = 3
    image_size = 32
    name = 'TaskNet'

    def __init__(self, num_cls=10, normalize=False, temp=0.05):
        super(TaskNet, self).__init__()
        self.num_cls = num_cls
        self.setup_net()
        self.criterion = nn.CrossEntropyLoss()
        self.normalize = normalize
        self.temp = temp

    def forward(self, x, with_emb=False, reverse_grad=False):
        x = self.conv_params(x)
        x = x.view(x.size(0), -1)
        #x = x.clone()
        emb = self.fc_params(x)

        if isinstance(self.classifier, nn.Sequential):  # LeNet
            emb = self.classifier[:-1](emb)
            if reverse_grad: emb = GradientReverseFunction.apply(emb)
            if self.normalize: emb = F.normalize(emb) / self.temp
            score = self.classifier[-1](emb)
        else:  # ResNet
            if reverse_grad: emb = GradientReverseFunction.apply(emb)
            if self.normalize: emb = F.normalize(emb) / self.temp
            score = self.classifier(emb)

        if with_emb:
            return score, emb
        else:
            return score

    def setup_net(self):
        """Method to be implemented in each class."""
        pass

    def load(self, init_path):
        net_init_dict = torch.load(init_path)
        self.load_state_dict(net_init_dict, strict=False)

    def save(self, out_path):
        torch.save(self.state_dict(), out_path)

    def parameters(self, lr, lr_scalar=0.1):
        parameter_list = [
            {'params': self.conv_params.parameters(), 'lr': lr * lr_scalar},
            {'params': self.fc_params.parameters(), 'lr': lr},
            {'params': self.classifier.parameters(), 'lr': lr},
        ]

        return parameter_list


@register_model('ResNet34Fc')
class ResNet34Fc(TaskNet):
    num_channels = 3
    name = 'ResNet34Fc'

    def setup_net(self):
        model = torchvision.models.resnet34(pretrained=True)
        model.fc = nn.Identity()
        self.conv_params = model
        self.fc_params = nn.Linear(512, 512)
        self.classifier = nn.Linear(512, self.num_cls, bias=False)


class BatchNorm1d(nn.Module):
    def __init__(self, dim):
        super(BatchNorm1d, self).__init__()
        self.BatchNorm1d = nn.BatchNorm1d(dim)

    def __call__(self, x):
        if x.size(0) == 1:
            x = torch.cat((x,x), 0)
            x = self.BatchNorm1d(x)[:1]
        else:
            x = self.BatchNorm1d(x)
        return x


@register_model('ResNet50Fc')
class ResNet50Fc(TaskNet):
    num_channels = 3
    name = 'ResNet50Fc'

    def setup_net(self):
        model = torchvision.models.resnet50(pretrained=True)
        model.fc = nn.Identity()
        self.conv_params = model
        self.fc_params = nn.Sequential(nn.Linear(2048, 256), BatchNorm1d(256))
        self.classifier = nn.Linear(256, self.num_cls)


@register_model('LeNet')
class LeNet(TaskNet):
    "Network used for MNIST or USPS experiments."

    num_channels = 1
    image_size = 28
    name = 'LeNet'
    out_dim = 500 # dim of last feature layer

    def setup_net(self):

        self.conv_params = nn.Sequential(
                nn.Conv2d(self.num_channels, 20, kernel_size=5),
                nn.MaxPool2d(2),
                nn.ReLU(),
                nn.Conv2d(20, 50, kernel_size=5),
                nn.Dropout2d(p=0.5),
                nn.MaxPool2d(2),
                nn.ReLU(),
                )

        self.fc_params = nn.Linear(50*4*4, 500)
        self.classifier = nn.Sequential(
                nn.ReLU(),
                nn.Dropout(p=0.5),
                nn.Linear(500, self.num_cls)
                )


class Discriminator(nn.Module):
    def __init__(self, bottleneck_dim=256):
        super(Discriminator, self).__init__()
        self.fc = nn.Linear(bottleneck_dim, 1)
        self.sigmoid = nn.Sigmoid()

        nn.init.kaiming_uniform_(self.fc.weight)

    def forward(self, x):
        x = self.fc(x)
        x = self.sigmoid(x)
        # x = torch.flatten(x)
        return x

    def parameters_list(self, lr):
        parameter_list = [
            {'params': self.fc.parameters()},
            {'params': self.sigmoid.parameters()}
        ]
        return parameter_list


class MultiClassify(nn.Module):

    def __init__(self, bottleneck_dim=256, class_num=1000):
        super(MultiClassify, self).__init__()

        self.fc1 = nn.Linear(bottleneck_dim, class_num)
        self.fc2 = nn.Linear(bottleneck_dim, class_num)
        self.fc3 = nn.Linear(bottleneck_dim, class_num)
        self.fc4 = nn.Linear(bottleneck_dim, class_num)
        self.fc5 = nn.Linear(bottleneck_dim, class_num)

        nn.init.xavier_uniform_(self.fc1.weight, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_normal_(self.fc2.weight)
        nn.init.kaiming_uniform_(self.fc3.weight)
        nn.init.kaiming_uniform_(self.fc4.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.fc5.weight, a=math.sqrt(5))

    def forward(self, x):
        y1 = self.fc1(x)
        y2 = self.fc2(x)
        y3 = self.fc3(x)
        y4 = self.fc4(x)
        y5 = self.fc5(x)

        return y1, y2, y3, y4, y5


@register_model('TabMLP')
class TabMLP(TaskNet):
    num_channels = 1  # semantic placeholder; not used for tabular
    image_size = None  # not applicable
    name = 'TabMLP'

    def __init__(self, num_cls=2, normalize=False, temp=0.05, input_dim=20, hidden_dims=[128, 64], dropout=0.1):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        super(TabMLP, self).__init__(num_cls=num_cls, normalize=normalize, temp=temp)

    def setup_net(self):
        # conv_params: identity (since input is already flat)
        self.conv_params = nn.Identity()

        # fc_params: multi-layer MLP with BN and Dropout
        layers = []
        in_dim = self.input_dim
        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(self.dropout))  # moderate dropout to prevent overfitting
            in_dim = h_dim

        self.fc_params = nn.Sequential(*layers)

        # classifier: final linear layer (bias=False to match ResNet style if needed)
        self.classifier = nn.Linear(self.hidden_dims[-1], self.num_cls, bias=False)

    def forward(self, x, with_emb=False, reverse_grad=False):
        # x shape: [B, D] — already flat
        x = self.conv_params(x)  # identity, no change
        emb = self.fc_params(x)

        if reverse_grad:
            emb = GradientReverseFunction.apply(emb)
        if self.normalize:
            emb = F.normalize(emb) / self.temp

        score = self.classifier(emb)

        if with_emb:
            return score, emb
        else:
            return score