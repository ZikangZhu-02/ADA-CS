# def query_cs(self, n, idxs, idxs_lb, epoch):
#     # Step 0: Get predictions and embeddings for ALL target samples
#     # idxs为None时将按顺序返回所有未标注样本的预测输出
#     all_idxs, all_probs, _, all_scores, all_embs = self.pred(idxs=None, with_emb=True)
#     all_embs = all_embs.cpu()  # [N_tgt, D]
#     all_logits = all_scores.cpu()  # [N_tgt, C]
#     all_probs = all_probs.cpu()
#     pseudo_labels = all_probs.argmax(dim=1)  # [N_tgt]
#
#     # 从完整train_idx中筛选出idxs样本
#     idxs_lb_tmp = np.zeros(len(self.tgt_dset.train_idx), dtype=bool)
#     idxs_lb_tmp[idxs] = True
#     global_idxs = self.tgt_dset.train_idx[idxs_lb_tmp]
#     # 构建映射关系
#     global_to_pool = {int(g): int(p) for g, p in zip(global_idxs, idxs)}
#
#     # 计算 entropy：越低表示越 confident
#     entropies = -(all_probs * torch.log(all_probs + 1e-8)).sum(dim=1)  # [N_tgt]
#
#     # Step 1: 估计 p_t(x),全体 target 特征的 isotropic 高斯
#     mu_t = all_embs.mean(dim=0)  # [D]
#     sq_distances_t = ((all_embs - mu_t) ** 2).sum(dim=1)  # [N_tgt], ||x - mu_t||^2
#     sigma2_t = sq_distances_t.mean().clamp(min=1e-6)  # scalar variance (MLE of isotropic Gaussian)
#     log_p_t = -0.5 * sq_distances_t / sigma2_t  # [N_tgt]
#
#     # Step 2: Estimate p_s(x) — class-conditional Gaussians from high-conf target samples
#     # Assume uniform source class prior
#     pi_s = torch.ones(self.num_classes) / self.num_classes
#
#     # Configuration
#     conf_ratio = self.cfg.ADA_CS.get('CONF_RATIO', 0.5)  # e.g., select bottom 50% entropy per class
#
#     log_p_s_components = []  # list of [N_tgt] tensors, one per valid class
#
#     for c in range(self.num_classes):
#         # Mask: samples pseudo-labeled as class c
#         class_mask = (pseudo_labels == c)
#         if class_mask.sum() == 0:
#             continue  # no sample assigned to this class → skip
#
#         # Select low-entropy samples within this class
#         class_entropies = entropies[class_mask]
#         num_in_class = class_mask.sum().item()
#         num_select = max(1, int(conf_ratio * num_in_class))
#
#         # Get indices of lowest-entropy samples in this class
#         _, topk_local_idx = torch.topk(class_entropies, num_select, largest=False)
#         global_indices = torch.where(class_mask)[0][topk_local_idx]  # [num_select]
#         selected_embs = all_embs[global_indices]  # [num_select, D]
#         # Fit isotropic Gaussian: mu_c and sigma2_c
#         mu_c = selected_embs.mean(dim=0)  # [D]
#         total_sq_error = ((selected_embs - mu_c) ** 2).sum()  # scalar
#         sigma2_c = (total_sq_error / (selected_embs.numel() + 1e-6)).clamp(min=1e-6)
#
#         # Compute log-density of ALL target samples under this component
#         sq_distances_c = ((all_embs - mu_c) ** 2).sum(dim=1)  # [N_tgt]
#         log_p_c = -0.5 * sq_distances_c / sigma2_c  # log N(x; mu_c, sigma2_c I)
#
#         # Add log(pi_c) for mixture weight (uniform prior)
#         log_p_c = log_p_c + torch.log(pi_s[c] + 1e-8)
#
#         log_p_s_components.append(log_p_c)
#
#     # Combine components into a full GMM using log-sum-exp
#     log_p_s_stack = torch.stack(log_p_s_components, dim=0)  # [K, N_tgt], K <= C
#     # Numerically stable log-sum-exp
#     max_log = log_p_s_stack.max(dim=0, keepdim=True).values  # [1, N_tgt]
#     log_p_s = (log_p_s_stack - max_log).exp().sum(dim=0).log() + max_log.squeeze(0)
#
#     log_w_all = log_p_s - log_p_t
#     log_w_all = log_w_all - log_w_all.max()
#     w_density_all = log_w_all.exp()  # [N_tgt_total]
#     view_static(w_density_all, "weight")
#     # 构建train_idxs与weight之间的映射关系
#     pool_to_weight = {int(p): float(w) for p, w in zip(all_idxs, w_density_all)}
#
#     G = self._finetune_temporary_G(global_to_pool, pool_to_weight, global_idxs, num_epochs=150)
#     self.update(idxs_lb)
#
#     # Compute KL(F || G) on ALL target samples using precomputed logits
#     F_model = self.model
#     F_model.eval()
#     G.eval()
#
#     # 用G进行一次前向传播，获取到G对所有样本的预测logits
#     idxs_unlabeled = np.arange(len(self.tgt_dset.train_idx))[~self.idxs_lb]  # [U]
#
#     # Build dataloader for unlabeled samples (exactly like pred does)
#     global_unlabeled_indices = self.tgt_dset.train_idx[idxs_unlabeled]
#     sampler = ActualSequentialSampler(global_unlabeled_indices)
#     unsup_loader = torch.utils.data.DataLoader(
#         self.query_dset,
#         sampler=sampler,
#         batch_size=self.cfg.DATALOADER.BATCH_SIZE,
#         num_workers=self.cfg.DATALOADER.NUM_WORKERS,
#         drop_last=False
#     )
#
#     # Forward G on unlabeled samples to get logits_G
#     G.eval()
#     logits_G_list = []
#     with torch.no_grad():
#         for data, target, _ in unsup_loader:  # note: pred uses (data, target, _), but your dataset may not return idx
#             data = data.to(self.device)
#             scores = G(data, with_emb=False)
#             logits_G_list.append(scores.cpu())
#     logits_G = torch.cat(logits_G_list, dim=0)  # [U, C]
#     prob_G = torch.softmax(logits_G, dim=1)  # [U, C]
#
#     self.model.eval()
#     logits_F_list = []
#     with torch.no_grad():
#         for data, target, _ in unsup_loader:
#             data = data.to(self.device)
#             scores = self.model(data, with_emb=False)
#             logits_F_list.append(scores.cpu())
#     logits_F = torch.cat(logits_F_list, dim=0)  # [U, C]
#     prob_F = torch.softmax(logits_F, dim=1)  # [U, C]
#
#     # Compute KL(F || G) on unlabeled samples
#     kl_divs = (prob_F * (torch.log(prob_F + 1e-9) - torch.log(prob_G + 1e-9))).sum(dim=1)  # [U]
#     # kl_divs = js_divergence(prob_F, prob_G)
#     view_static(kl_divs, "KL")
#     # Select top-n samples
#     if n >= len(kl_divs):
#         selected_local_indices = np.arange(len(kl_divs))
#     else:
#         topk_vals, topk_local_indices = torch.topk(kl_divs, n, largest=True)
#         selected_local_indices = topk_local_indices.cpu().numpy()
#
#     # Map local indices in idxs_unlabeled → pool indices
#     selected_pool_indices = idxs_unlabeled[selected_local_indices]
#
#     return selected_pool_indices
