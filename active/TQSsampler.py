'''
TQS采样法的原始形态
'''
import torch
import numpy as np
import os
import time
import matplotlib.pyplot as plt
from model.network import MultiClassify, Discriminator
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.spatial.distance import cdist
from torch.utils.data.sampler import Sampler, SubsetRandomSampler
from torch.cuda.amp import autocast, GradScaler
import torch.optim as optim

from .utils import ActualSequentialSampler
from .sampler import register_strategy, SamplingStrategy
from .utils import row_norms, kmeans_plus_plus_opt, get_embedding, ActualSequentialSampler, get_consistency, margin
from .TQS_trans import *
from dataset.ASDADataset import ASDADataset
from dataset.image_list import ImageList
from solver import get_solver
from model import get_model
import utils.utils as utils

import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)


@register_strategy('TQS')
class TQSCSampling(SamplingStrategy):
    """
    Implements CLUE: CLustering via Uncertainty-weighted Embeddings
    """

    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(TQSCSampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)
        if cfg.MODEL.BACKBONE.NAME == "ResNet50Fc":
            self.bottleneck_dim = 256
        elif cfg.MODEL.BACKBONE.NAME == "LeNet":
            self.bottleneck_dim = 500
        else:
            self.bottleneck_dim = 512
        self.random_state = np.random.RandomState(cfg.SEED)
        self.transform1 = {'train':train_transform1, 'query':train_transform1, 'test':train_transform1}
        self.transform2 = {'train':train_transform2, 'query':train_transform2, 'test':train_transform2}
        self.transform3 = {'train':train_transform3, 'query':train_transform3, 'test':train_transform3}
        self.transform4 = {'train':train_transform4, 'query':train_transform4, 'test':train_transform4}
        self.transform5 = {'train':train_transform5, 'query':train_transform5, 'test':train_transform5}
        self.src_dset1 = ASDADataset(cfg.DATASET.NAME, cfg.DATASET.SOURCE_DOMAIN, data_dir=cfg.DATASET.ROOT,
                           num_classes=cfg.DATASET.NUM_CLASS, batch_size=cfg.DATALOADER.BATCH_SIZE,
                           num_workers=cfg.DATALOADER.NUM_WORKERS, transforms=self.transform1)
        self.src_dset2 = ASDADataset(cfg.DATASET.NAME, cfg.DATASET.SOURCE_DOMAIN, data_dir=cfg.DATASET.ROOT,
                                     num_classes=cfg.DATASET.NUM_CLASS, batch_size=cfg.DATALOADER.BATCH_SIZE,
                                     num_workers=cfg.DATALOADER.NUM_WORKERS, transforms=self.transform2)
        self.src_dset3 = ASDADataset(cfg.DATASET.NAME, cfg.DATASET.SOURCE_DOMAIN, data_dir=cfg.DATASET.ROOT,
                                     num_classes=cfg.DATASET.NUM_CLASS, batch_size=cfg.DATALOADER.BATCH_SIZE,
                                     num_workers=cfg.DATALOADER.NUM_WORKERS, transforms=self.transform3)
        self.src_dset4 = ASDADataset(cfg.DATASET.NAME, cfg.DATASET.SOURCE_DOMAIN, data_dir=cfg.DATASET.ROOT,
                                     num_classes=cfg.DATASET.NUM_CLASS, batch_size=cfg.DATALOADER.BATCH_SIZE,
                                     num_workers=cfg.DATALOADER.NUM_WORKERS, transforms=self.transform4)
        self.src_dset5 = ASDADataset(cfg.DATASET.NAME, cfg.DATASET.SOURCE_DOMAIN, data_dir=cfg.DATASET.ROOT,
                                     num_classes=cfg.DATASET.NUM_CLASS, batch_size=cfg.DATALOADER.BATCH_SIZE,
                                     num_workers=cfg.DATALOADER.NUM_WORKERS, transforms=self.transform5)

        self.Multi = MultiClassify(bottleneck_dim=self.bottleneck_dim, class_num=num_classes).to(device)
        self.Disc = Discriminator(bottleneck_dim=self.bottleneck_dim).to(device)
        self.opt_multi = optim.Adam(self.Multi.parameters(), lr=cfg.OPTIM.SOURCE_LR)
        self.opt_disc = optim.Adam(self.Disc.parameters(), lr=cfg.OPTIM.SOURCE_LR)



    def train_uda(self, epochs=1):
        """
            Unsupervised adaptation of source model to target at round 0
            Returns:
                Model post adaptation
        """
        source = self.cfg.DATASET.SOURCE_DOMAIN
        target = self.cfg.DATASET.TARGET_DOMAIN
        uda_strat = self.cfg.ADA.UDA

        adapt_dir = os.path.join('checkpoints', 'adapt')
        adapt_net_file = os.path.join(adapt_dir, '{}_{}_{}_{}_{}.pth'.format(uda_strat, source, target,
                                                        self.cfg.MODEL.BACKBONE.NAME, self.cfg.TRAINER.MAX_UDA_EPOCHS))

        if not os.path.exists(adapt_dir):
            os.makedirs(adapt_dir)

        if self.cfg.TRAINER.LOAD_FROM_CHECKPOINT and os.path.exists(adapt_net_file):
            logging.info('Found pretrained uda checkpoint, loading...')
            adapt_model = get_model('AdaptNet', num_cls=self.num_classes, weights_init=adapt_net_file,
                                    model=self.cfg.MODEL.BACKBONE.NAME)
        else:
            src_loader, tgt_loader, tgt_sup_loader, tgt_unsup_loader, joint_sup_loader = self.build_loaders()

            src_train_loader = self.src_dset.get_loaders()[0]
            target_train_dset = self.tgt_dset.get_dsets()[0]
            train_sampler = SubsetRandomSampler(self.tgt_dset.train_idx[self.idxs_lb])
            tgt_sup_loader = torch.utils.data.DataLoader(target_train_dset, sampler=train_sampler,
                                                         num_workers=self.cfg.DATALOADER.NUM_WORKERS, \
                                                         batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
            tgt_unsup_loader = torch.utils.data.DataLoader(target_train_dset, shuffle=True,
                                                           num_workers=self.cfg.DATALOADER.NUM_WORKERS, \
                                                           batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)

            logging.info('No pretrained checkpoint found, training...')
            adapt_model = get_model('AdaptNet', num_cls=self.num_classes, src_weights_init=self.model,
                                    model=self.cfg.MODEL.BACKBONE.NAME, normalize=self.cfg.MODEL.NORMALIZE, temp=self.cfg.MODEL.TEMP)
            opt_net_tgt = utils.get_optim(self.cfg.OPTIM.UDA_NAME, adapt_model.tgt_net.parameters(self.cfg.OPTIM.UDA_LR, self.cfg.OPTIM.BASE_LR_MULT),
                                         lr=self.cfg.OPTIM.UDA_LR)
            uda_solver = get_solver(uda_strat, adapt_model.tgt_net, src_loader, tgt_loader, tgt_sup_loader, tgt_unsup_loader,
                       joint_sup_loader, opt_net_tgt, False, self.device, self.cfg)

            for epoch in range(epochs):
                print("Running uda epoch {}/{}".format(epoch, epochs))
                if uda_strat in ['dann']:
                    opt_discrim = optim.Adadelta(adapt_model.discrim.parameters(), lr=self.cfg.OPTIM.UDA_LR)
                    uda_solver.solve(epoch, adapt_model.discrim, opt_discrim)
                elif uda_strat in ['mme']:
                    uda_solver.solve(epoch)
                else:
                    logging.info('Warning: no uda training with {}, skipped'.format(uda_strat))
                    return self.model

            adapt_model.save(adapt_net_file)

        self.model = adapt_model.tgt_net
        self.train_multi()
        return self.model


    def train_multi(self):
        self.model.eval()
        self.Multi.train()
        iters = self.build_loaders_samll()
        for batch_idx, ((data1, target1, _), (data2, target2, _), (data3, target3, _),
                        (data4, target4, _), (data5, target5, _)) in enumerate(iters):
            data1 = data1.to(self.device)
            data2 = data2.to(self.device)
            data3 = data3.to(self.device)
            data4 = data4.to(self.device)
            data5 = data5.to(self.device)

            target1 = target1.to(self.device)
            target2 = target2.to(self.device)
            target3 = target3.to(self.device)
            target4 = target4.to(self.device)
            target5 = target5.to(self.device)

            with torch.no_grad():
                _, feature1 = self.model(data1, with_emb=True)
                _, feature2 = self.model(data2, with_emb=True)
                _, feature3 = self.model(data3, with_emb=True)
                _, feature4 = self.model(data4, with_emb=True)
                _, feature5 = self.model(data5, with_emb=True)

            self.opt_multi.zero_grad()

            y1_d1, y2_d1, y3_d1, y4_s1, y5_s1 = self.Multi(feature1.detach())
            y1_d2, y2_d2, y3_d2, y4_s2, y5_s2 = self.Multi(feature2.detach())
            y1_d3, y2_d3, y3_d3, y4_s3, y5_s3 = self.Multi(feature3.detach())
            y1_d4, y2_d4, y3_d4, y4_s4, y5_s4 = self.Multi(feature4.detach())
            y1_d5, y2_d5, y3_d5, y4_s5, y5_s5 = self.Multi(feature5.detach())

            consistency1 = get_consistency(y1_d1, y2_d1, y3_d1, y4_s1, y5_s1)
            consistency2 = get_consistency(y1_d2, y2_d2, y3_d2, y4_s2, y5_s2)
            consistency3 = get_consistency(y1_d3, y2_d3, y3_d3, y4_s3, y5_s3)
            consistency4 = get_consistency(y1_d4, y2_d4, y3_d4, y4_s4, y5_s4)
            consistency5 = get_consistency(y1_d5, y2_d5, y3_d5, y4_s5, y5_s5)
            consistency = torch.mean(consistency1) + torch.mean(consistency2) + torch.mean(consistency3) + \
                           torch.mean(consistency4) + torch.mean(consistency5)

            loss1 = F.cross_entropy(y1_d1, target1)
            loss2 = F.cross_entropy(y2_d2, target2)
            loss3 = F.cross_entropy(y3_d3, target3)
            loss4 = F.cross_entropy(y4_s4, target4)
            loss5 = F.cross_entropy(y5_s5, target5)
            loss = loss1 + loss2 + loss3 + loss4 + loss5 + consistency

            loss.backward()
            self.opt_multi.step()

    def train_sim(self, source_train_loader, target_train_loader, epoch):
        self.model.eval()
        self.Disc.train()
        for batch_idx, (
        (source_data, source_label, _), (target_data, target_label, _)) in enumerate(
                zip(source_train_loader, target_train_loader)):
            source_data, source_label = source_data.to(self.device), source_label.to(self.device)
            target_data, target_label = target_data.to(self.device), target_label.to(self.device)

            self.opt_disc.zero_grad()

            with torch.no_grad():
                _, source_feature = self.model(source_data, with_emb=True)
                _, target_feature = self.model(target_data, with_emb=True)

            source_sim = self.Disc(source_feature.detach())
            target_sim = self.Disc(target_feature.detach())

            sim_loss = F.binary_cross_entropy(source_sim, torch.zeros_like(source_sim)) + \
                       F.binary_cross_entropy(target_sim, torch.ones_like(target_sim))
            sim_loss.backward()
            self.opt_disc.step()

            if batch_idx % 500 == 0:
                print('Sim Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                    epoch, batch_idx * len(source_data),
                    min(len(source_train_loader.dataset), len(target_train_loader.dataset)),
                           100. * batch_idx / min(len(source_train_loader), len(target_train_loader)), sim_loss.item()))


    def build_loaders_samll(self):
        # create joint src_tgt_sup loader as commonly used
        joint_list = [self.src_dset.train_dataset.samples[_] for _ in self.src_dset.train_idx] + \
                        [self.tgt_dset.train_dataset.samples[_] for _ in self.tgt_dset.train_idx[self.idxs_lb]]

        # use source train transform
        join_transform1 = self.src_dset1.get_dsets()[0].transform
        joint_train_ds1 = ImageList(joint_list, root=self.cfg.DATASET.ROOT, transform=join_transform1)
        joint_sup_loader1 = DataLoader(joint_train_ds1, batch_size=self.cfg.DATALOADER.BATCH_SIZE, shuffle=True,
                                          drop_last=False, num_workers=self.cfg.DATALOADER.NUM_WORKERS)

        join_transform2 = self.src_dset2.get_dsets()[0].transform
        joint_train_ds2 = ImageList(joint_list, root=self.cfg.DATASET.ROOT, transform=join_transform2)
        joint_sup_loader2 = DataLoader(joint_train_ds2, batch_size=self.cfg.DATALOADER.BATCH_SIZE, shuffle=True,
                                          drop_last=False, num_workers=self.cfg.DATALOADER.NUM_WORKERS)

        join_transform3 = self.src_dset3.get_dsets()[0].transform
        joint_train_ds3 = ImageList(joint_list, root=self.cfg.DATASET.ROOT, transform=join_transform3)
        joint_sup_loader3 = DataLoader(joint_train_ds3, batch_size=self.cfg.DATALOADER.BATCH_SIZE, shuffle=True,
                                          drop_last=False, num_workers=self.cfg.DATALOADER.NUM_WORKERS)

        join_transform4 = self.src_dset4.get_dsets()[0].transform
        joint_train_ds4 = ImageList(joint_list, root=self.cfg.DATASET.ROOT, transform=join_transform4)
        joint_sup_loader4 = DataLoader(joint_train_ds4, batch_size=self.cfg.DATALOADER.BATCH_SIZE, shuffle=True,
                                          drop_last=False, num_workers=self.cfg.DATALOADER.NUM_WORKERS)

        join_transform5 = self.src_dset5.get_dsets()[0].transform
        joint_train_ds5 = ImageList(joint_list, root=self.cfg.DATASET.ROOT, transform=join_transform5)
        joint_sup_loader5 = DataLoader(joint_train_ds5, batch_size=self.cfg.DATALOADER.BATCH_SIZE, shuffle=True,
                                          drop_last=False, num_workers=self.cfg.DATALOADER.NUM_WORKERS)

        iters = zip(joint_sup_loader1, joint_sup_loader2, joint_sup_loader3, joint_sup_loader4, joint_sup_loader5)

        return iters


    def train(self, epoch):
        src_loader, tgt_loader, tgt_sup_loader, tgt_unsup_loader, joint_sup_loader = self.build_loaders()

        if self.opt_net_tgt is None:
            self.opt_net_tgt = utils.get_optim(self.cfg.OPTIM.NAME, self.model.parameters(self.cfg.OPTIM.ADAPT_LR,
                                   self.cfg.OPTIM.BASE_LR_MULT), lr=self.cfg.OPTIM.ADAPT_LR, weight_decay=0.00001)

        if self.opt_discrim is None:
            self.opt_discrim = utils.get_optim(self.cfg.OPTIM.NAME, self.discrim.parameters(), lr=self.cfg.OPTIM.ADAPT_LR, weight_decay=0)

        solver = get_solver(self.cfg.ADA.DA, self.model, src_loader, tgt_loader, tgt_sup_loader, tgt_unsup_loader,
                                     joint_sup_loader, self.opt_net_tgt, True, self.device, self.cfg)

        if self.cfg.ADA.DA in ['dann']:
            solver.solve(epoch, self.discrim, self.opt_discrim)
        elif self.cfg.ADA.DA in ['LAA', 'RAA']:
            train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx)
            seq_query_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler,
                                                           num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                           batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
            solver.solve(epoch, seq_query_loader)
        else:
            solver.solve(epoch)

        self.train_multi()
        self.train_sim(src_loader, tgt_loader, epoch)
        return self.model


    def query(self, n, epoch):
        device = self.device
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler, num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        idxs_unlabeled, all_probs, _, _, all_embs = self.pred(with_emb=True)

        self.model.eval()
        self.Multi.eval()
        self.Disc.eval()
        uncertainty_all = []
        margin_all = []
        consistency_all = []
        target_sim_all = []
        for batch_idx, (inputs, targets, _, *_) in enumerate(data_loader):
            with torch.no_grad():
                inputs = inputs.to(device)
                logits, features = self.model(inputs, with_emb=True)
                y1, y2, y3, y4, y5 = self.Multi(features)
                target_sim = self.Disc(features.detach())
                target_sim = target_sim.squeeze()
                margins = margin(logits)
                consistency = get_consistency(y1, y2, y3, y4, y5)

                target_sim_all.append(target_sim)
                margin_all.append(margins)
                consistency_all.append(consistency)

                uncertainty = margins + consistency + target_sim
                uncertainty_all.append(uncertainty)
                # print(f"margin,{margin(logits)}")
                # print(f"consistency,{get_consistency(y1, y2, y3, y4, y5)}")
                # print(f"target_sim,{target_sim}")

        all_uncertainty = torch.cat(uncertainty_all)
        # 按照曲率从大到小排序
        topk_indices = torch.argsort(all_uncertainty, descending=True)[:n]

        # 返回原始数据集中的 index
        selected_indices = idxs_unlabeled[topk_indices.cpu().numpy()]

        return selected_indices