import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler
import numpy as np
from scipy.spatial.distance import cdist

from .solver import BaseSolver, register_solver


@register_solver('shot')
class SHOTSolver(BaseSolver):
    """
    Full SHOT implementation with:
      - Internal pseudo-label generation (on tgt_unsup_loader)
      - Generalized entropy (entropy + diversity)
      - Optional real labeled target supervision (from tgt_sup_loader)
    """

    def __init__(self, net, src_loader, tgt_loader, tgt_sup_loader, tgt_unsup_loader, joint_sup_loader, tgt_opt, ada_stage, device, cfg, **kwargs):
        super(SHOTSolver, self).__init__(
            net, src_loader, tgt_loader, tgt_sup_loader, tgt_unsup_loader,
            joint_sup_loader, tgt_opt, ada_stage, device, cfg, **kwargs
        )
        self.scaler = GradScaler()
        self.pseudo_labels = None  # Cache for pseudo labels
        self.last_epoch = -1

    @torch.no_grad()
    def _generate_pseudo_labels(self):
        """Generate pseudo labels for all samples in tgt_unsup_loader using current net."""
        print("Generate pseudo labels for all samples in tgt_unsup_loader using current net")
        self.net.eval()
        all_fea, all_output, all_idx = [], [], []

        for data, _, idx in self.tgt_unsup_loader:
            data = data.to(self.device)
            output, feature = self.net(data, with_emb=True)
            all_fea.append(feature.cpu())
            all_output.append(output.cpu())
            all_idx.append(idx)

        all_fea = torch.cat(all_fea, dim=0)  # [N, C]
        all_output = torch.cat(all_output, dim=0)  # [N, C]
        all_idx = torch.cat(all_idx, dim=0).tolist()

        # Get predictions
        prob = F.softmax(all_output, dim=1)  # [N, C]
        pred = prob.argmax(dim=1)  # [N]

        # --- SHOT-style clustering refinement ---
        all_fea = all_fea.numpy()
        prob_np = prob.numpy()

        # Normalize features
        all_fea = all_fea / (np.linalg.norm(all_fea, axis=1, keepdims=True) + 1e-8)

        K = prob_np.shape[1]
        initc = prob_np.T @ all_fea  # [C, D]
        initc = initc / (prob_np.sum(axis=0, keepdims=True).T + 1e-8)  # [C, D]

        dd = cdist(all_fea, initc, 'cosine')  # [N, C]
        pred_label = dd.argmin(axis=1)  # [N]

        # One refinement step
        for _ in range(1):
            aff = np.eye(K)[pred_label]  # [N, C]
            initc = aff.T @ all_fea
            initc = initc / (aff.sum(axis=0, keepdims=True).T + 1e-8)
            dd = cdist(all_fea, initc, 'cosine')
            pred_label = dd.argmin(axis=1)

        # Create mapping from original index to pseudo label
        idx_to_pseudo = {idx: label for idx, label in zip(all_idx, pred_label)}
        self.pseudo_labels = idx_to_pseudo
        self.net.train()

    def solve(self, epoch):
        # for p in self.net.classifier.parameters():
        #     p.requires_grad = False
        # for p in self.net.conv_params.parameters():
        #     p.requires_grad = True
        # for p in self.net.fc_params.parameters():
        #     p.requires_grad = True
        self.net.train()

        # Config
        if not self.ada_stage:
            cls_par = 0.0
            ent_par = 0.1
            use_gent = True
            update_pseudo = False
            use_pseudo = False
        else:
            # 半监督的标签部分损失占比
            cls_par = self.cfg.SHOT.CLS_PAR
            # 熵损失占比
            ent_par = self.cfg.SHOT.ENT_PAR
            # 是否要将diversity加入损失
            use_gent = self.cfg.SHOT.USE_GENT
            # 是否每轮更新伪标签
            update_pseudo = self.cfg.SHOT.UPDATE_PSEUDO
            # 是否使用伪标签进行自监督
            use_pseudo = self.cfg.SHOT.USE_PSEUDO

        # Generate pseudo labels if needed
        if use_pseudo and (self.pseudo_labels is None or (update_pseudo and epoch != self.last_epoch)):
            self._generate_pseudo_labels()
            self.last_epoch = epoch

        # Prepare iterators
        tgt_sup_iter = iter(self.tgt_sup_loader) if cls_par > 0 else None

        for batch_idx, (data_tu, true_label_tu, idx_tu) in enumerate(self.tgt_unsup_loader):
            data_tu = data_tu.to(self.device)
            idx_tu = idx_tu.to('cpu').tolist()

            # Get real labeled target (if any)
            data_ts, label_ts = None, None
            if cls_par > 0 and tgt_sup_iter is not None:
                try:
                    data_ts, label_ts, _ = next(tgt_sup_iter)
                    data_ts, label_ts = data_ts.to(self.device), label_ts.to(self.device)
                except StopIteration:
                    tgt_sup_iter = iter(self.tgt_sup_loader)
                    try:
                        data_ts, label_ts, _ = next(tgt_sup_iter)
                        data_ts, label_ts = data_ts.to(self.device), label_ts.to(self.device)
                    except StopIteration:
                        data_ts, label_ts = None, None

            self.tgt_opt.zero_grad()
            with torch.cuda.amp.autocast():
                total_loss = 0.0

                # 1. Real labeled target supervision (SSDA)
                if data_ts is not None:
                    score_ts = self.net(data_ts)
                    total_loss += cls_par * F.cross_entropy(score_ts, label_ts)

                # 2. Pseudo-labeled supervision on unsup target
                if use_pseudo and self.pseudo_labels is not None:
                    pseudo_labels_batch = torch.tensor(
                        [self.pseudo_labels[idx] for idx in idx_tu],
                        dtype=torch.long, device=self.device
                    )
                    score_tu = self.net(data_tu)
                    total_loss += cls_par * F.cross_entropy(score_tu, pseudo_labels_batch)
                else:
                    score_tu = self.net(data_tu)

                # 3. Generalized entropy loss
                prob_tu = F.softmax(score_tu, dim=1)
                ent_loss = -torch.mean(torch.sum(prob_tu * torch.log(prob_tu + 1e-5), dim=1))
                if use_gent:
                    mean_prob = prob_tu.mean(dim=0)
                    gent_loss = -torch.sum(mean_prob * torch.log(mean_prob + 1e-5))
                    im_loss = ent_loss - gent_loss
                else:
                    im_loss = ent_loss
                total_loss += ent_par * im_loss

            self.scaler.scale(total_loss).backward()
            self.scaler.step(self.tgt_opt)
            self.scaler.update()