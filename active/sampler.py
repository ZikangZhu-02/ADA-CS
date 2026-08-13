# -*- coding: utf-8 -*-
"""
Implements active learning sampling strategies
Adapted from https://github.com/ej0cl6/deep-active-learning
"""

import os
import copy
import random
import numpy as np

from sklearn.cluster import KMeans
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.metrics import pairwise_distances
from sklearn.metrics import pairwise_distances_argmin_min
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset
from torch.utils.data.sampler import Sampler, SubsetRandomSampler
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import logging

import utils.utils as utils
from solver import get_solver
from model import get_model
from dataset.image_list import ImageList
from .utils import row_norms, kmeans_plus_plus_opt, get_embedding, ActualSequentialSampler, view_static, js_divergence
from figures.draw_plot import plot_weight_correlation
from figures.draw_js_plots import draw_js_plots

torch.manual_seed(1234)
torch.cuda.manual_seed(1234)
random.seed(1234)
np.random.seed(1234)

al_dict = {}

def register_strategy(name):
    def decorator(cls):
        al_dict[name] = cls
        return cls

    return decorator


def get_strategy(sample, *args):
    if sample not in al_dict: raise NotImplementedError
    return al_dict[sample](*args)


class SamplingStrategy:
    """
    Sampling Strategy wrapper class
    """

    def __init__(self, src_dset, tgt_dset, source_model, device, num_classes, cfg):
        self.src_dset = src_dset
        self.tgt_dset = tgt_dset
        self.num_classes = num_classes
        self.model = copy.deepcopy(source_model) # initialized with source model
        self.device = device
        self.cfg = cfg
        self.discrim = nn.Sequential(
                    nn.Linear(self.cfg.DATASET.NUM_CLASS, 500),
                    nn.ReLU(),
                    nn.Linear(500, 500),
                    nn.ReLU(),
                    nn.Linear(500, 2)).to(self.device) # should be initialized by running train_uda
        self.idxs_lb = np.zeros(len(self.tgt_dset.train_idx), dtype=bool)
        self.solver = None
        self.lr_scheduler = None
        self.opt_discrim = None
        self.opt_net_tgt = None
        self.query_dset = tgt_dset.get_dsets()[1] # change to query dataset
        self.class_labeled = torch.zeros(self.num_classes, dtype=torch.long)  # [C]

    def query(self, n, epoch):
        pass

    def query_cs(self, n, idxs, idxs_lb, w_density_all, epoch):
        # Step 1: Get F predictions + embeddings for ALL unlabeled target samples
        all_unlabeled_idxs, all_probs_F, _, all_logits_F, all_embs = self.pred(with_emb=True)
        all_embs = F.normalize(all_embs, p=2, dim=1).cpu()
        all_probs_F = all_probs_F.cpu()
        all_logits_F = all_logits_F.cpu()

        # Step 2: Finetune temporary G (as before)
        idxs_lb_tmp = np.zeros(len(self.tgt_dset.train_idx), dtype=bool)
        idxs_lb_tmp[idxs] = True
        global_idxs = self.tgt_dset.train_idx[idxs_lb_tmp]
        global_to_pool = {int(g): int(p) for g, p in zip(global_idxs, idxs)}
        pool_to_weight = {int(p): float(w) for p, w in
                          zip(all_unlabeled_idxs, w_density_all)}  # 注意：w_density_all 应与 all_unlabeled_idxs 对齐！
        assert len(w_density_all) == len(all_unlabeled_idxs), \
            f"Length mismatch: w_density={len(w_density_all)}, unlabeled={len(all_unlabeled_idxs)}"

        missing_keys = set(all_unlabeled_idxs) - set(pool_to_weight.keys())
        assert not missing_keys, f"Missing keys in pool_to_weight: {missing_keys}"

        # all_embs_init = all_embs[idxs_lb_tmp]

        G = self._finetune_temporary_G(global_to_pool, pool_to_weight, global_idxs, num_epochs=100)
        self.update(idxs_lb)
        # self.get_labeled_samples_info()

        # Step 3: Get G's logits on the SAME unlabeled set
        G.eval()
        logits_G_list = []

        # 剔除已被base方法标记的样本
        all_unlabeled_idxs, all_probs_F, _, all_logits_F, all_embs = self.pred(with_emb=True)
        all_embs = F.normalize(all_embs, p=2, dim=1).cpu()
        all_probs_F = all_probs_F.cpu()

        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[all_unlabeled_idxs])
        unsup_loader = torch.utils.data.DataLoader(
            self.query_dset,
            sampler=train_sampler,
            batch_size=self.cfg.DATALOADER.BATCH_SIZE,
            num_workers=self.cfg.DATALOADER.NUM_WORKERS,
            drop_last=False
        )
        with torch.no_grad():
            for data, target, _ in unsup_loader:
                data = data.to(self.device)
                scores = G(data, with_emb=False)
                logits_G_list.append(scores.cpu())
        logits_G = torch.cat(logits_G_list, dim=0)  # [U, C]
        prob_G = torch.softmax(logits_G, dim=1)

        # Step 4: Compute JS divergence
        def js_div(p, q):
            m = 0.5 * (p + q)
            return 0.5 * (p * (torch.log(p + 1e-9) - torch.log(m + 1e-9)) +
                          q * (torch.log(q + 1e-9) - torch.log(m + 1e-9))).sum(dim=1)

        js_vals = js_div(all_probs_F, prob_G)  # [U]

        js_vals = torch.log1p(js_vals)
        view_static(js_vals, "KL")

        # js_vals_init = js_vals

        # 进行邻域传播
        K = self.cfg.ADA_CS.S_K  # e.g., 10
        if K > 0:
            sim = torch.mm(all_embs, all_embs.t())  # [U, U]

            # Get top-K+1 (including self), then remove self
            sim_topk, topk_indices = torch.topk(sim, k=K + 1, dim=1)  # [U, K+1]
            sim_topk = sim_topk[:, 1:]  # [U, K]
            topk_indices = topk_indices[:, 1:]  # [U, K]

            # Normalize weights (row-wise softmax-like, but sum-to-1)
            wgt_topk = sim_topk / (sim_topk.sum(dim=1, keepdim=True) + 1e-8)  # [U, K]

            # Propagation iterations
            for i in range(self.cfg.ADA_CS.S_PROP_ITER):  # e.g., 3
                # Gather Q_score of neighbors: [U, K]
                neighbor_js = js_vals[topk_indices]  # advanced indexing
                # Weighted sum over neighbors
                propagated = (wgt_topk * neighbor_js).sum(dim=1)  # [U]
                # Update Q_score with decayed propagation
                js_vals = js_vals + self.cfg.ADA_CS.S_PROP_COEF * propagated  # e.g., coef=0.1

        # draw_js_plots(all_embs, all_embs_init, js_vals, js_vals_init)
        M = self.cfg.ADA_CS.M  # oversampling factor (from LADA paper)
        candidate_size = min(M * n, len(js_vals))

        # Get top candidate_size indices by JS
        topk_vals, topk_indices = torch.topk(js_vals, k=candidate_size, largest=True)
        candidate_local_idxs = topk_indices.cpu().numpy()  # indices in [0, U)

        # Extract candidate embeddings and ensure L2 normalization
        candidate_embs = all_embs[candidate_local_idxs]  # [M*n, D]
        # candidate_embs = F.normalize(candidate_embs, p=2, dim=1).cpu().numpy()

        # Step 6: Cluster ONLY within candidate set
        if n >= len(candidate_embs):
            selected_in_candidate = np.arange(len(candidate_embs))
        else:
            km = MiniBatchKMeans(
                n_clusters=n,
                batch_size=4096,  # 增大可提升稳定性
                random_state=42,
                reassignment_ratio=0.01  # 允许少量簇被重分配（防空簇）
            )
            # km = KMeans(n_clusters=n, random_state=42)
            km.fit(candidate_embs)

            # Find nearest neighbor to each centroid within candidate set
            dists = euclidean_distances(km.cluster_centers_, candidate_embs)  # [n, M*n]
            sort_idxs = dists.argsort(axis=1)
            selected_in_candidate = []
            ax, rem = 0, n
            while rem > 0:
                selected_in_candidate.extend(sort_idxs[:, ax][:rem])
                selected_in_candidate = list(set(selected_in_candidate))
                rem = n - len(selected_in_candidate)
                ax += 1
            selected_in_candidate = np.array(selected_in_candidate)

        # Map back: candidate_local_idxs[selected_in_candidate] → global pool index
        selected_local_idxs = candidate_local_idxs[selected_in_candidate]
        selected_pool_indices = all_unlabeled_idxs[selected_local_idxs]

        return selected_pool_indices

    def _finetune_temporary_G(self, global_to_pool, pool_to_weight, global_idxs, num_epochs=100):
        # Use existing query_dset (which returns x, y, global_index)
        sampler = ActualSequentialSampler(global_idxs)
        ft_loader = DataLoader(
            self.query_dset,
            sampler=sampler,
            batch_size=min(self.cfg.DATALOADER.BATCH_SIZE, len(global_idxs)),
            num_workers=self.cfg.DATALOADER.NUM_WORKERS,
            drop_last=False
        )

        G = copy.deepcopy(self.model)
        G.to(self.device)

        # Freeze feature extractor
        for param in G.conv_params.parameters(): param.requires_grad = False
        for param in G.fc_params.parameters(): param.requires_grad = False
        for param in G.classifier.parameters(): param.requires_grad = True

        if len(global_idxs) == 0:
            G.eval()
            return G

        # Optional: class-balanced weighting (based on CURRENT total labeled counts)
        effective_counts = self.class_labeled.float().clamp(min=1.0)
        class_weights = (1.0 / effective_counts)
        class_weights = class_weights / class_weights.mean()
        class_weights = class_weights.to(self.device)

        optimizer = torch.optim.Adadelta(G.classifier.parameters(), lr=self.cfg.OPTIM.SOURCE_LR)
        criterion = nn.CrossEntropyLoss(reduction='none')

        scaler = GradScaler()

        G.train()
        for epoch in range(num_epochs):
            for step, (x, y, orig_idx) in enumerate(ft_loader):
                x, y = x.to(self.device), y.to(self.device)

                # 1. 获取密度权重（来自 pred 的 log_p_s - log_p_t）
                weights = []
                for idx in orig_idx:
                    g = idx.item()
                    p = global_to_pool[g]
                    w = pool_to_weight[p]
                    weights.append(w)
                w_tensor = torch.tensor(weights, device=self.device)  # [B]

                # 2. 获取类别权重（来自当前标注集的类别分布）
                class_w_per_sample = class_weights[y]  # [B], indexed by label

                # 3. 联合权重
                # w_tensor = torch.ones_like(w_tensor)
                if not self.cfg.ADA_CS.USE_ALIGN:
                    w_tensor = torch.ones_like(w_tensor, device=self.device)
                if not self.cfg.ADA_CS.USE_LABEL:
                    class_w_per_sample = torch.ones_like(class_w_per_sample, device=self.device)
                combined_weights = w_tensor * class_w_per_sample  # [B]
                # combined_weights = torch.ones_like(combined_weights)
                # combined_weights = w_tensor

                # 4. 计算加权 loss
                optimizer.zero_grad()
                with autocast():
                    logits = G(x)
                    loss = (criterion(logits, y) * combined_weights).mean()

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                # logits = G(x)
                # loss = (criterion(logits, y) * combined_weights).mean()
                #
                # optimizer.zero_grad()
                # loss.backward()
                # optimizer.step()
                if epoch % 20 == 0:
                    print(f"Epoch [{epoch + 1}/{num_epochs}], Step [{step + 1}/{len(ft_loader)}], Loss: {loss.item():.8f}")

        return G


    def calculate_weight_css(self):
        # Step 0: Get predictions and embeddings for ALL target samples
        # idxs为None时将按顺序返回所有未标注样本的预测输出
        all_idxs, all_probs, _, all_scores, all_embs = self.pred(idxs=None, with_emb=True)
        all_embs = all_embs.cpu()  # [N_tgt, D]
        all_logits = all_scores.cpu()  # [N_tgt, C]
        all_probs = all_probs.cpu()
        pseudo_labels = all_probs.argmax(dim=1)  # [N_tgt]

        T = 1.0  # 温度参数，通常设为 1；可调
        entropies = -torch.logsumexp(all_logits / T, dim=1)  # [N_unsup]

        # 计算 entropy：越低表示越 confident
        # entropies = -(all_probs * torch.log(all_probs + 1e-8)).sum(dim=1)  # [N_tgt]

        # Configuration
        conf_ratio = self.cfg.ADA_CS.get('CONF_RATIO', 0.5)

        # Step: Collect "source-like" (low-entropy) samples as positive class
        positive_indices = []  # indices in all_embs that are source-like

        for c in range(self.num_classes):
            class_mask = (pseudo_labels == c)
            if class_mask.sum() == 0:
                continue
            class_entropies = entropies[class_mask]
            num_in_class = class_mask.sum().item()
            num_select = max(1, int(conf_ratio * num_in_class))
            _, topk_local_idx = torch.topk(class_entropies, num_select, largest=False)
            global_indices = torch.where(class_mask)[0][topk_local_idx]  # [num_select]
            positive_indices.append(global_indices)

        positive_indices = torch.cat(positive_indices).unique()  # [N_pos]
        negative_indices = torch.tensor([i for i in range(len(all_embs)) if i not in positive_indices])  # [N_neg]

        # Construct binary dataset: source-like = 1, others = 0
        X_pos = all_embs[positive_indices].numpy()  # [N_pos, D]
        X_neg = all_embs[negative_indices].numpy()  # [N_neg, D]
        X = np.concatenate([X_pos, X_neg], axis=0)
        y = np.array([1] * len(X_pos) + [0] * len(X_neg))

        # If too few positives or negatives, adjust strategy
        if len(X_pos) < 5 or len(X_neg) < 5:
            # Not enough contrast → uniform weights
            w_density_all = torch.ones(len(all_embs))
        else:
            clf = LogisticRegression(
                penalty='l2',
                C=0.5,
                class_weight='balanced',  # crucial for imbalanced pos/neg
                max_iter=1000,
                solver='lbfgs'
            )
            try:
                clf.fit(X, y)
                h_all = clf.predict_proba(all_embs.numpy())[:, 1]  # P(source-like | x)
                eps = 1e-8
                w_density_all = torch.tensor(
                    (h_all + eps) / (1 - h_all + eps),
                    dtype=torch.float32
                )
                # Stabilize weights
                w_density_all = torch.clamp(w_density_all, 0.01, 10.0)
                w_min, w_max = w_density_all.min(), w_density_all.max()
                if w_max > w_min:
                    w_density_all = (w_density_all - w_min) / (w_max - w_min + 1e-8)
                else:
                    w_density_all = torch.ones_like(w_density_all)
            except Exception as e:
                # Fallback on failure (e.g., singular matrix)
                print(f"LR failed: {e}, using uniform weights")
                w_density_all = torch.ones(len(all_embs))
        view_static(w_density_all, "weight")
        real_weight = self.compute_real_weight(all_embs)
        view_static(real_weight, "real_weight")
        # 构建train_idxs与weight之间的映射关系
        # css, _, _ = self.compute_css_score(self.model, w_density_all)
        # css, _, _ = self.compute_ce_css_score(self.model, w_density_all)
        # plot_weight_correlation(w_density_all, real_weight)
        # real_css, _, _ = self.compute_real_css(self.model, real_weight)
        real_css, _, _ = self.compute_real_css_byclass(self.model, real_weight)
        # css = 0.0
        # proxy_css = self.compute_pc_ew_bvsb_proxy(w_density_all, entropies, all_probs, pseudo_labels)
        proxy_css = 1e-5
        # print(f"the value of css is {css}")
        print(f"the value of real_css is {real_css}")
        return real_css, proxy_css, w_density_all


    def update(self, idxs_lb):
        self.idxs_lb = idxs_lb.copy()
        # Get the global indices in the full train_dataset that are newly labeled
        # Note: self.idxs_lb[i] corresponds to self.tgt_dset.train_idx[i]
        labeled_train_indices = self.tgt_dset.train_idx[idxs_lb]  # shape: [N_lb]

        # Reset class_labeled to zero and recount
        self.class_labeled.zero_()

        # Fetch labels from the dataset's .samples
        for idx in labeled_train_indices:
            # idx is an index into self.tgt_dset.train_dataset.samples
            _, label = self.tgt_dset.train_dataset.samples[idx]
            self.class_labeled[label] += 1

    def pred(self, idxs=None, with_emb=False):
        if idxs is None:
            idxs = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]

        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler, num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        self.model.eval()
        all_log_probs = []
        all_scores = []
        all_embs = []
        with torch.no_grad():
            for batch_idx, (data, target, _) in enumerate(data_loader):
                data, target = data.to(self.device), target.to(self.device)
                if with_emb:
                   scores, embs = self.model(data, with_emb=True)
                   all_embs.append(embs.cpu())
                else:
                   scores = self.model(data, with_emb=False)
                log_probs = nn.LogSoftmax(dim=1)(scores)
                all_log_probs.append(log_probs)
                all_scores.append(scores)

        all_log_probs = torch.cat(all_log_probs)
        all_probs = torch.exp(all_log_probs)
        all_scores = torch.cat(all_scores)
        if with_emb:
            all_embs = torch.cat(all_embs)
            return idxs, all_probs, all_log_probs, all_scores, all_embs
        else:
            return idxs, all_probs, all_log_probs, all_scores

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
        return self.model

    def build_loaders(self):
        src_loader = self.src_dset.get_loaders()[0]
        tgt_loader = self.tgt_dset.get_loaders()[0]

        target_train_dset = self.tgt_dset.get_dsets()[0]
        train_sampler = SubsetRandomSampler(self.tgt_dset.train_idx[self.idxs_lb])
        tgt_sup_loader = DataLoader(target_train_dset, sampler=train_sampler,
                                                     num_workers=self.cfg.DATALOADER.NUM_WORKERS, \
                                                     batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        train_sampler = SubsetRandomSampler(self.tgt_dset.train_idx[~self.idxs_lb])
        tgt_unsup_loader = DataLoader(target_train_dset, sampler=train_sampler,
                                                     num_workers=self.cfg.DATALOADER.NUM_WORKERS, \
                                                     batch_size=self.cfg.DATALOADER.BATCH_SIZE*self.cfg.DATALOADER.TGT_UNSUP_BS_MUL,
                                                     drop_last=False)

        # create joint src_tgt_sup loader as commonly used
        joint_list = [self.src_dset.train_dataset.samples[_] for _ in self.src_dset.train_idx] + \
                        [self.tgt_dset.train_dataset.samples[_] for _ in self.tgt_dset.train_idx[self.idxs_lb]]

        # use source train transform
        join_transform = self.src_dset.get_dsets()[0].transform
        joint_train_ds = ImageList(joint_list, root=self.cfg.DATASET.ROOT, transform=join_transform)
        joint_sup_loader = DataLoader(joint_train_ds, batch_size=self.cfg.DATALOADER.BATCH_SIZE, shuffle=True,
                                          drop_last=False, num_workers=self.cfg.DATALOADER.NUM_WORKERS)

        return src_loader, tgt_loader, tgt_sup_loader, tgt_unsup_loader, joint_sup_loader

    def train(self, epoch):
        src_loader, tgt_loader, tgt_sup_loader, tgt_unsup_loader, joint_sup_loader = self.build_loaders()

        if self.opt_net_tgt is None:
            self.opt_net_tgt = utils.get_optim(self.cfg.OPTIM.NAME, self.model.parameters(self.cfg.OPTIM.ADAPT_LR,
                                   self.cfg.OPTIM.BASE_LR_MULT), lr=self.cfg.OPTIM.ADAPT_LR, weight_decay=self.cfg.OPTIM.WD)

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


        return self.model

    def get_labeled_samples_info(self):
        # 获取已标注样本的 idxs（已在全局索引空间）
        idxs = np.arange(len(self.tgt_dset.train_idx))[self.idxs_lb]
        # 获取数据集引用
        dataset = self.tgt_dset.query_dataset

        sample_info = []
        for idx in idxs:
            path, label = dataset.samples[idx]
            full_path = os.path.join(dataset.root, path)
            sample_info.append({
                'index': idx,
                'path': full_path,
                'label': label
            })
        print(sample_info)


    def compute_css_score(self, F, w_density_all):
        """
        Compute Concept Shift Score (CSS) in an oracle setting.

        Args:
            F: model (nn.Module), fixed feature/classifier to evaluate
            src_loader: DataLoader for full source dataset (with true labels)
            tgt_loader: DataLoader for unlabeled target dataset (with true labels)
            w_density_all: torch.Tensor [N_tgt], estimated density ratio weights for unlabeled target samples

        Returns:
            css_score: float, average absolute per-class accuracy difference
            acc_source_per_class: list[float], per-class accuracy on source
            acc_target_per_class: list[float], weighted per-class accuracy on target
        """
        F.eval()
        device = self.device

        num_classes = self.num_classes
        # Source: accumulate correct counts and totals per class
        src_correct = torch.zeros(num_classes, dtype=torch.long)
        src_total = torch.zeros(num_classes, dtype=torch.long)

        src_loader = self.src_dset.get_loaders()[0]
        # --- Evaluate on Source ---
        with torch.no_grad():
            for x, y, _ in src_loader:
                x, y = x.to(device), y.to(device)
                logits = F(x)
                pred = logits.argmax(dim=1)
                for c in range(num_classes):
                    mask = (y == c)
                    if mask.any():
                        src_correct[c] += (pred[mask] == c).sum().item()
                        src_total[c] += mask.sum().item()

        # --- Evaluate on Target (with true labels!) ---

        global_unsup_idxs = self.tgt_dset.train_idx[~self.idxs_lb]  # shape: [N_unsup]
        N_unsup = len(global_unsup_idxs)

        # Sanity check: w_density_all should match this length
        assert len(w_density_all) == N_unsup, \
            f"Weight length {len(w_density_all)} != unsup pool size {N_unsup}"

        # Note: pred(idxs=None) returns predictions for ~self.idxs_lb by default
        all_idxs, all_probs, _, all_scores = self.pred(idxs=None, with_emb=False)
        all_preds = all_probs.argmax(dim=1)  # [N_unsup]

        # Fetch TRUE labels for these unsup samples (oracle!)
        target_train_dset = self.tgt_dset.get_dsets()[0]
        true_labels_tgt = torch.tensor([
            target_train_dset[idx][1] for idx in global_unsup_idxs
        ])  # [N_unsup]

        # Alignment check
        assert len(all_preds) == len(true_labels_tgt) == N_unsup

        tgt_correct_weighted = torch.zeros(num_classes, dtype=torch.float64)
        tgt_total_weighted = torch.zeros(num_classes, dtype=torch.float64)

        for i in range(len(all_probs)):
            y_true = true_labels_tgt[i].item()
            y_pred = all_preds[i].item()
            w = w_density_all[i].item()

            tgt_total_weighted[y_true] += w
            if y_pred == y_true:
                tgt_correct_weighted[y_true] += w

        # --- Compute per-class accuracies ---
        acc_source_per_class = []
        acc_target_per_class = []

        for c in range(num_classes):
            acc_s = (src_correct[c] / src_total[c]).item() if src_total[c] > 0 else 0.0
            acc_t = (tgt_correct_weighted[c] / (tgt_total_weighted[c] + 1e-8)).item() if tgt_total_weighted[c] > 0 else 0.0
            acc_source_per_class.append(acc_s)
            acc_target_per_class.append(acc_t)

        # --- CSS: mean absolute difference ---
        css_score = np.mean([abs(a_s - a_t) for a_s, a_t in zip(acc_source_per_class, acc_target_per_class)])

        return css_score, acc_source_per_class, acc_target_per_class


    def compute_pc_ew_bvsb_proxy(self, w_density_all, energy, all_probs, pseudo_labels):
        """
        Per-Class Energy-Weighted BvSB Proxy for Concept Shift.
        Output: proxy_css in [0, 1], higher => more severe shift.
        """
        num_classes = self.num_classes
        bvsb_list = []
        ratio = 1.0

        for c in range(num_classes):
            # Select samples with pseudo-label == c
            mask_c = (pseudo_labels == c)
            if mask_c.sum() == 0:
                continue

            energy_c = energy[mask_c]          # [n_c]
            probs_c = all_probs[mask_c]        # [n_c, C]
            w_c = w_density_all[mask_c]        # [n_c]

            # Take bottom 50% by energy (most source-like within class)
            n_c = len(energy_c)
            k = max(1, int(n_c * ratio))
            _, idx_low = torch.topk(energy_c, k, largest=False)

            # Subset to low-energy samples within class
            probs_low = probs_c[idx_low]       # [k, C]
            w_low = w_c[idx_low]               # [k]

            # Clamp weights for stability
            w_low = torch.clamp(w_low, min=1e-3, max=10.0)

            # Weighted average prediction distribution for class c
            p_bar_c = (probs_low * w_low.unsqueeze(1)).sum(dim=0) / w_low.sum()  # [C]

            # Compute BvSB on the averaged distribution
            top2 = torch.topk(p_bar_c, 2).values
            bvsb_c = (top2[0] - top2[1]).item()  # ∈ [0, 1]
            bvsb_list.append(bvsb_c)

        if len(bvsb_list) == 0:
            return 1.0  # worst case: no class found

        avg_bvsb = np.mean(bvsb_list)
        proxy_css = 1.0 - avg_bvsb  # ∈ [0, 1]
        return float(np.clip(proxy_css, 0.0, 1.0))


    def compute_ce_css_score(self, F, w_density_all):
        """
        Compute global Conditional Entropy-based Concept Shift Score (CE-CSS),
        consistent with the theoretical derivation:
            CE-CSS ≈ E_{x ~ P_S(x)} [ H(P_T(y|x)) - H(P_S(y|x)) ]

        Args:
            F: model (nn.Module), fixed feature/classifier trained on source
            w_density_prototype: torch.Tensor [N_unsup], density ratio weights w(x) = p_S(x)/p_T(x)

        Returns:
            ce_css_score: float, weighted entropy difference (global, not per-class)
            h_source_global: float, average conditional entropy on source
            h_target_weighted: float, density-ratio-weighted entropy on target
        """
        F.eval()
        device = self.device

        # ----------------------------
        # 1. Source: E_{x ~ P_S(x)} [ H(F(x)) ]
        # ----------------------------
        src_loader = self.src_dset.get_loaders()[0]
        total_entropy_src = 0.0
        total_samples_src = 0

        with torch.no_grad():
            for x, y, _ in src_loader:
                x = x.to(device)
                logits = F(x)
                probs = torch.softmax(logits, dim=1)  # [B, C]
                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)  # [B]
                total_entropy_src += entropy.sum().item()
                total_samples_src += x.size(0)

        h_source_global = total_entropy_src / total_samples_src  # scalar

        # ----------------------------
        # 2. Target: E_{x ~ P_T(x)} [ w(x) * H(F(x)) ] ≈ E_{x ~ P_S(x)} [ H(P_T(y|x)) ]
        # ----------------------------
        global_unsup_idxs = self.tgt_dset.train_idx[~self.idxs_lb]  # [N_unsup]
        N_unsup = len(global_unsup_idxs)

        assert len(w_density_all) == N_unsup, \
            f"Weight length {len(w_density_all)} != unsup pool size {N_unsup}"

        # Get model predictions on unlabeled target pool
        all_idxs, all_probs, _, all_scores = self.pred(idxs=None, with_emb=False)  # all_probs: [N_unsup, C]

        # Compute entropy per sample
        entropies_tgt = -torch.sum(all_probs * torch.log(all_probs + 1e-8), dim=1)  # [N_unsup]

        # Weighted average: sum(w_i * H_i) / sum(w_i)  → this estimates E_{P_S}[H]
        w_density_all = w_density_all.cpu()
        entropies_tgt = entropies_tgt.cpu()
        weighted_entropy_sum = torch.sum(w_density_all * entropies_tgt).item()
        weight_sum = torch.sum(w_density_all).item()

        h_target_weighted = weighted_entropy_sum / (weight_sum + 1e-8)  # scalar

        # ----------------------------
        # 3. CE-CSS = H_T^w - H_S
        # ----------------------------
        ce_css_score = h_target_weighted - h_source_global

        return ce_css_score, h_source_global, h_target_weighted


    def compute_real_css(self, F, w_density_all):
        F.eval()
        device = self.device

        # ----------------------------
        # Term B: CE on source (exact)
        # ----------------------------
        src_loader = self.src_dset.get_loaders()[0]
        total_ce_src = 0.0
        n_src = 0
        ce_loss = nn.CrossEntropyLoss(reduction='none')

        with torch.no_grad():
            for x, y, _ in src_loader:
                x, y = x.to(device), y.to(device)
                logits = F(x)
                ce = ce_loss(logits, y)  # [B]
                total_ce_src += ce.sum().item()
                n_src += x.size(0)
        ce_src = total_ce_src / n_src  # scalar

        global_unsup_idxs = self.tgt_dset.train_idx[~self.idxs_lb]  # [N_unsup]
        N_unsup = len(global_unsup_idxs)

        assert len(w_density_all) == N_unsup, \
            f"Weight length {len(w_density_all)} != unsup pool size {N_unsup}"

        idxs = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]

        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler, num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        self.model.eval()
        all_scores = []
        all_targets = []
        with torch.no_grad():
            for batch_idx, (data, target, _) in enumerate(data_loader):
                data, target = data.to(self.device), target.to(self.device)
                scores = self.model(data, with_emb=False)
                all_scores.append(scores)
                all_targets.append(target)

        all_scores = torch.cat(all_scores)
        all_targets = torch.cat(all_targets)

        # Compute per-sample cross-entropy using TRUE labels (oracle!)
        ce_tgt_per_sample = ce_loss(all_scores, all_targets)  # [N_unsup], uses logits internally

        # Apply importance weights: w(x) = p_S(x)/p_T(x)
        w = w_density_all.cpu()  # [N_unsup]
        ce_tgt_per_sample = ce_tgt_per_sample.cpu()

        weighted_ce_sum = torch.sum(w * ce_tgt_per_sample).item()
        weight_sum = torch.sum(w).item()
        ce_tgt_weighted = weighted_ce_sum / (weight_sum + 1e-8)

        # ----------------------------
        # 4. Final CSS
        # ----------------------------
        css = ce_tgt_weighted - ce_src
        return css, ce_src, ce_tgt_weighted

    def compute_real_css_byclass(self, F, w_density_all):
        F.eval()
        device = self.device
        num_classes = self.num_classes
        ce_loss = nn.CrossEntropyLoss(reduction='none')

        # ----------------------------
        # 1. Source: per-class CE (using arrays)
        # ----------------------------
        src_loader = self.src_dset.get_loaders()[0]
        src_ce_sum = np.zeros(num_classes, dtype=np.float64)  # sum of CE per class
        src_count = np.zeros(num_classes, dtype=np.int64)  # count per class

        with torch.no_grad():
            for x, y, _ in src_loader:
                x, y = x.to(device), y.to(device)
                logits = F(x)
                ce = ce_loss(logits, y)  # [B]

                # Move to CPU for indexing (faster than GPU indexing in loop)
                y_cpu = y.cpu().numpy()
                ce_cpu = ce.cpu().numpy()

                # Accumulate per class
                for label, ce_val in zip(y_cpu, ce_cpu):
                    src_ce_sum[label] += ce_val
                    src_count[label] += 1

        # Compute per-class mean CE on source (avoid div by zero)
        ce_src_per_class = np.divide(
            src_ce_sum,
            src_count,
            out=np.zeros_like(src_ce_sum),
            where=(src_count > 0)
        )  # shape: [num_classes]

        # ----------------------------
        # 2. Target unsup pool: forward pass
        # ----------------------------
        global_unsup_idxs = self.tgt_dset.train_idx[~self.idxs_lb]
        N_unsup = len(global_unsup_idxs)
        assert len(w_density_all) == N_unsup

        idxs = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs])
        data_loader = torch.utils.data.DataLoader(
            self.query_dset,
            sampler=train_sampler,
            num_workers=self.cfg.DATALOADER.NUM_WORKERS,
            batch_size=self.cfg.DATALOADER.BATCH_SIZE,
            drop_last=False
        )

        all_scores = []
        all_targets = []
        with torch.no_grad():
            for data, target, _ in data_loader:
                data, target = data.to(device), target.to(device)
                scores = self.model(data, with_emb=False)
                all_scores.append(scores)
                all_targets.append(target)

        all_scores = torch.cat(all_scores)  # [N_unsup, C]
        all_targets = torch.cat(all_targets)  # [N_unsup]
        w = w_density_all.cpu()  # [N_unsup]
        ce_tgt_per_sample = ce_loss(all_scores, all_targets).cpu()  # [N_unsup]

        # Convert to numpy for fast indexing
        targets_np = all_targets.cpu().numpy()  # [N_unsup]
        ce_np = ce_tgt_per_sample.numpy()  # [N_unsup]
        w_np = w.numpy()  # [N_unsup]

        # ----------------------------
        # 3. Target: per-class weighted CE
        # ----------------------------
        tgt_weighted_ce_sum = np.zeros(num_classes, dtype=np.float64)
        tgt_weight_sum = np.zeros(num_classes, dtype=np.float64)

        # Vectorized accumulation using advanced indexing
        np.add.at(tgt_weighted_ce_sum, targets_np, w_np * ce_np)
        np.add.at(tgt_weight_sum, targets_np, w_np)

        # Compute weighted average per class
        ce_tgt_per_class = np.divide(
            tgt_weighted_ce_sum,
            tgt_weight_sum,
            out=np.zeros_like(tgt_weighted_ce_sum),
            where=(tgt_weight_sum > 0)
        )  # shape: [num_classes]

        # ----------------------------
        # 4. Per-class CSS and macro average
        # ----------------------------
        css_per_class = ce_tgt_per_class - ce_src_per_class  # [num_classes]
        final_css = np.mean(css_per_class)  # macro-average

        # Optional: also return macro CE for logging
        ce_src_macro = np.mean(ce_src_per_class[src_count > 0]) if np.any(src_count > 0) else 0.0
        ce_tgt_macro = np.mean(ce_tgt_per_class[tgt_weight_sum > 0]) if np.any(tgt_weight_sum > 0) else 0.0

        return final_css, ce_src_macro, ce_tgt_macro


    def compute_real_weight(self, all_embs):
        # Get source dataloader
        src_loader = self.src_dset.get_loaders()[0]

        # Extract source embeddings
        self.model.eval()
        src_embs = []
        with torch.no_grad():
            for batch in src_loader:
                if len(batch) == 3:
                    data, target, _ = batch
                else:
                    data, target = batch[:2]
                data = data.to(self.device)
                _, emb = self.model(data, with_emb=True)
                src_embs.append(emb.cpu())
        src_embs = torch.cat(src_embs, dim=0).numpy()  # [N_src, D]

        # Combine source (+1) and target (+0)
        X_st = np.concatenate([src_embs, all_embs.numpy()], axis=0)  # [N_src + N_tgt, D]
        y_st = np.array([1] * len(src_embs) + [0] * len(all_embs))  # [N_src + N_tgt]

        # Train LR classifier: source vs target
        clf_st = LogisticRegression(
            penalty='l2',
            C=1.0,
            class_weight='balanced',
            max_iter=1000,
            solver='lbfgs'
        )
        clf_st.fit(X_st, y_st)

        # Predict on TARGET samples only
        prob_src_given_x = clf_st.predict_proba(all_embs.numpy())[:, 1]  # P(source | x) for each target x
        eps = 1e-8
        w_density_src_tgt = torch.tensor(
            (prob_src_given_x + eps) / (1 - prob_src_given_x + eps),
            dtype=torch.float32
        )
        # Stabilize and normalize
        w_density_src_tgt = torch.clamp(w_density_src_tgt, 0.01, 10.0)
        w_min, w_max = w_density_src_tgt.min(), w_density_src_tgt.max()
        if w_max > w_min:
            w_density_src_tgt = (w_density_src_tgt - w_min) / (w_max - w_min + 1e-8)
        else:
            w_density_src_tgt = torch.ones_like(w_density_src_tgt)

        return w_density_src_tgt


@register_strategy('random')
class RandomSampling(SamplingStrategy):
    """
    Uniform sampling
    """

    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(RandomSampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        return np.random.choice(np.where(self.idxs_lb == 0)[0], n, replace=False)



@register_strategy('entropy')
class EntropySampling(SamplingStrategy):
    """
    Implements entropy based sampling
    """

    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(EntropySampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        idxs_unlabeled, all_probs, all_log_probs, _ = self.pred()
        # Compute entropy
        entropy = -(all_probs * all_log_probs).sum(1)
        q_idxs = (entropy).sort(descending=True)[1][:n]
        q_idxs = q_idxs.cpu().numpy()
        return idxs_unlabeled[q_idxs]

@register_strategy('margin')
class MarginSampling(SamplingStrategy):
    """
    Implements margin based sampling
    """

    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(MarginSampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        idxs_unlabeled, all_probs, _, _ = self.pred()
        # Compute BvSB margin
        top2 = torch.topk(all_probs, 2).values
        BvSB_scores = 1-(top2[:,0] - top2[:,1]) # use minus for descending sorting
        q_idxs = (BvSB_scores).sort(descending=True)[1][:n]
        q_idxs = q_idxs.cpu().numpy()
        return idxs_unlabeled[q_idxs]


@register_strategy('leastConfidence')
class LeastConfidenceSampling(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(LeastConfidenceSampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        idxs_unlabeled, all_probs, _, _ = self.pred()
        confidences = -all_probs.max(1)[0] # use minus for descending sorting
        q_idxs = (confidences).sort(descending=True)[1][:n]
        q_idxs = q_idxs.cpu().numpy()
        return idxs_unlabeled[q_idxs]


@register_strategy('coreset')
class CoreSetSampling(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CoreSetSampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def furthest_first(self, X, X_lb, n):
        m = np.shape(X)[0]
        if np.shape(X_lb)[0] == 0:
            min_dist = np.tile(float("inf"), m)
        else:
            dist_ctr = pairwise_distances(X, X_lb)
            min_dist = np.amin(dist_ctr, axis=1)

        idxs = []

        for i in range(n):
            idx = min_dist.argmax()
            idxs.append(idx)
            dist_new_ctr = pairwise_distances(X, X[[idx], :])
            for j in range(m):
                min_dist[j] = min(min_dist[j], dist_new_ctr[j, 0])

        return idxs

    # def query(self, n, epoch):
    #     #     idxs = np.arange(len(self.tgt_dset.train_idx))
    #     #     idxs_unlabeled, _, _, _, all_embs = self.pred(idxs=idxs, with_emb=True)
    #     #     all_embs = all_embs.numpy()
    #     #     q_idxs = self.furthest_first(all_embs[~self.idxs_lb, :], all_embs[self.idxs_lb, :], n)
    #     #     return idxs_unlabeled[q_idxs]

    def query(self, n, epoch):
        # Only consider UNLABELED samples for selection
        unlabeled_mask = ~self.idxs_lb
        unlabeled_pool_idxs = np.where(unlabeled_mask)[0]  # e.g., [0,2,5,...]

        # Get embeddings for ALL samples (needed for furthest_first's X_lb)
        all_idxs = np.arange(len(self.tgt_dset.train_idx))
        _, _, _, _, all_embs = self.pred(idxs=all_idxs, with_emb=True)
        all_embs = all_embs.numpy()

        # Separate labeled and unlabeled embeddings
        X_unlabeled = all_embs[unlabeled_mask]  # [U, D]
        X_labeled = all_embs[~unlabeled_mask]  # [L, D]

        # Run coreset on unlabeled set, using labeled as initial centers
        selected_local_in_unlabeled = self.furthest_first(X_unlabeled, X_labeled, n)

        # Map back to pool indices
        selected_pool_idxs = unlabeled_pool_idxs[selected_local_in_unlabeled]
        return selected_pool_idxs


@register_strategy('AADA')
class AADASampling(SamplingStrategy):
    """
    Implements Active Adversarial Domain Adaptation (https://arxiv.org/abs/1904.07848)
    """

    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(AADASampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        """
        s(x) = frac{1-G*_d}{G_f(x))}{G*_d(G_f(x))} [Diversity] * H(G_y(G_f(x))) [Uncertainty]
        """
        self.model.eval()
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler, num_workers=4, batch_size=64,
                                                  drop_last=False)

        # Get diversity and entropy
        all_log_probs, all_scores = [], []
        with torch.no_grad():
            for batch_idx, (data, target, _) in enumerate(data_loader):
                data, target = data.to(self.device), target.to(self.device)
                scores = self.model(data)
                log_probs = nn.LogSoftmax(dim=1)(scores)
                all_scores.append(scores)
                all_log_probs.append(log_probs)

        all_scores = torch.cat(all_scores)
        all_log_probs = torch.cat(all_log_probs)

        all_probs = torch.exp(all_log_probs)
        disc_scores = nn.Softmax(dim=1)(self.discrim(all_scores))
        # Compute diversity
        self.D = torch.div(disc_scores[:, 0], disc_scores[:, 1])
        # Compute entropy
        self.E = -(all_probs * all_log_probs).sum(1)
        scores = (self.D * self.E).sort(descending=True)[1]
        # Sample from top-2 % instances, as recommended by authors
        top_N = max(int(len(scores) * 0.02), n)
        q_idxs = np.random.choice(scores[:top_N].cpu().numpy(), n, replace=False)

        return idxs_unlabeled[q_idxs]


@register_strategy('BADGE')
class BADGESampling(SamplingStrategy):
    """
    Implements BADGE: Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds (https://arxiv.org/abs/1906.03671)
    """

    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(BADGESampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler, num_workers=self.cfg.DATALOADER.NUM_WORKERS,
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        self.model.eval()

        if 'LeNet' in self.cfg.MODEL.BACKBONE.NAME:
            emb_dim = 500
        elif 'ResNet34' in self.cfg.MODEL.BACKBONE.NAME:
            emb_dim = 512
        elif 'ResNet50' in self.cfg.MODEL.BACKBONE.NAME:
            emb_dim = 256
        elif 'TabMLP' in self.cfg.MODEL.BACKBONE.NAME:
            emb_dim = 64

        tgt_emb = torch.zeros([len(data_loader.sampler), self.num_classes])
        tgt_pen_emb = torch.zeros([len(data_loader.sampler), emb_dim])
        tgt_lab = torch.zeros(len(data_loader.sampler))
        tgt_preds = torch.zeros(len(data_loader.sampler))
        batch_sz = self.cfg.DATALOADER.BATCH_SIZE

        with torch.no_grad():
            for batch_idx, (data, target, _) in enumerate(data_loader):
                data, target = data.to(self.device), target.to(self.device)
                e1, e2 = self.model(data, with_emb=True)
                tgt_pen_emb[batch_idx * batch_sz:batch_idx * batch_sz + min(batch_sz, e2.shape[0]), :] = e2.cpu()
                tgt_emb[batch_idx * batch_sz:batch_idx * batch_sz + min(batch_sz, e1.shape[0]), :] = e1.cpu()
                tgt_lab[batch_idx * batch_sz:batch_idx * batch_sz + min(batch_sz, e1.shape[0])] = target
                tgt_preds[batch_idx * batch_sz:batch_idx * batch_sz + min(batch_sz, e1.shape[0])] = e1.argmax(dim=1,
                                                         keepdim=True).squeeze()

        # Compute uncertainty gradient
        tgt_scores = nn.Softmax(dim=1)(tgt_emb)
        tgt_scores_delta = torch.zeros_like(tgt_scores)
        tgt_scores_delta[torch.arange(len(tgt_scores_delta)), tgt_preds.long()] = 1

        # Uncertainty embedding
        badge_uncertainty = (tgt_scores - tgt_scores_delta)

        # Seed with maximum uncertainty example
        max_norm = row_norms(badge_uncertainty.cpu().numpy()).argmax()

        _, q_idxs = kmeans_plus_plus_opt(badge_uncertainty.cpu().numpy(), tgt_pen_emb.cpu().numpy(), n,
                                               init=[max_norm])

        return idxs_unlabeled[q_idxs]


@register_strategy('kmeans')
class KmeansSampling(SamplingStrategy):
    """
    Implements CLUE: CLustering via Uncertainty-weighted Embeddings
    """

    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(KmeansSampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)

    def query(self, n, epoch):
        idxs_unlabeled, _, _, _, all_embs = self.pred(with_emb=True)
        all_embs = all_embs.numpy()

        # Run weighted K-means over embeddings
        km = KMeans(n_clusters=n)
        km.fit(all_embs)

        # use below code to match CLUE implementation
        # Find nearest neighbors to inferred centroids
        dists = euclidean_distances(km.cluster_centers_, all_embs)
        sort_idxs = dists.argsort(axis=1)
        q_idxs = []
        ax, rem = 0, n
        while rem > 0:
            q_idxs.extend(list(sort_idxs[:, ax][:rem]))
            q_idxs = list(set(q_idxs))
            rem = n - len(q_idxs)
            ax += 1

        return idxs_unlabeled[q_idxs]


@register_strategy('CLUE')
class CLUESampling(SamplingStrategy):
    """
    Implements CLUE: CLustering via Uncertainty-weighted Embeddings
    """

    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(CLUESampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)
        self.random_state = np.random.RandomState(1234)
        self.T = 0.1

    def query(self, n, epoch):
        idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]
        train_sampler = ActualSequentialSampler(self.tgt_dset.train_idx[idxs_unlabeled])
        data_loader = torch.utils.data.DataLoader(self.query_dset, sampler=train_sampler, num_workers=self.cfg.DATALOADER.NUM_WORKERS, \
                                                  batch_size=self.cfg.DATALOADER.BATCH_SIZE, drop_last=False)
        self.model.eval()

        if 'LeNet' in self.cfg.MODEL.BACKBONE.NAME:
            emb_dim = 500
        elif 'ResNet34' in self.cfg.MODEL.BACKBONE.NAME:
            emb_dim = 512
        elif 'ResNet50' in self.cfg.MODEL.BACKBONE.NAME:
            emb_dim = 256
        elif 'TabMLP' in self.cfg.MODEL.BACKBONE.NAME:
            emb_dim = 64

        # Get embedding of target instances
        tgt_emb, tgt_lab, tgt_preds, tgt_pen_emb = get_embedding(self.model, data_loader, self.device,
                                                                       self.num_classes, \
                                                                       self.cfg, with_emb=True, emb_dim=emb_dim)
        tgt_pen_emb = tgt_pen_emb.cpu().numpy()
        tgt_scores = torch.softmax(tgt_emb / self.T, dim=-1)
        tgt_scores += 1e-8
        sample_weights = -(tgt_scores * torch.log(tgt_scores)).sum(1).cpu().numpy()

        # Run weighted K-means over embeddings
        # km = KMeans(n)
        km = MiniBatchKMeans(
            n_clusters=n,
            batch_size=4096,  # 增大可提升稳定性
            random_state=42,
            reassignment_ratio=0.01  # 允许少量簇被重分配（防空簇）
        )
        km.fit(tgt_pen_emb, sample_weight=sample_weights)

        # Find nearest neighbors to inferred centroids
        dists = euclidean_distances(km.cluster_centers_, tgt_pen_emb)
        sort_idxs = dists.argsort(axis=1)
        q_idxs = []
        ax, rem = 0, n
        while rem > 0:
            q_idxs.extend(list(sort_idxs[:, ax][:rem]))
            q_idxs = list(set(q_idxs))
            rem = n - len(q_idxs)
            ax += 1

        return idxs_unlabeled[q_idxs]

