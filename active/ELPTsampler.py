import torch
import numpy as np
import torch.nn.functional as F


from .sampler import register_strategy, SamplingStrategy


@register_strategy('elpt')
class ELPTSampling(SamplingStrategy):
    def __init__(self, src_dset, tgt_dset, model, device, num_classes, cfg):
        super(ELPTSampling, self).__init__(src_dset, tgt_dset, model, device, num_classes, cfg)
        # Use config or set defaults
        self.K = getattr(cfg.ELPT, 'K', 2)
        self.M = getattr(cfg.ELPT, 'M', 2)
        self.energy_q = getattr(cfg.ELPT, 'ENERGY_Q', 0.7)  # keep 70% low-energy
        self.candidate_ratio = getattr(cfg.ELPT, 'CANDIDATE_RATIO', 2.0)  # top 2*n candidates

    def _compute_similarity_weights(self, embs, K, M):
        """Compute W* as in Eq.(8)"""
        from sklearn.neighbors import NearestNeighbors
        import torch.nn.functional as F

        embs = F.normalize(embs, p=2, dim=1).cpu().numpy()
        n = embs.shape[0]

        # Find KNN and M-KNN
        nbrs = NearestNeighbors(n_neighbors=K + 1).fit(embs)
        _, knn_indices = nbrs.kneighbors(embs)  # [n, K+1], include self
        knn_indices = knn_indices[:, 1:]  # [n, K]

        # For each KNN, find its M neighbors
        m_knn_indices = []
        for i in range(n):
            for j in knn_indices[i]:
                # Get M neighbors of j (excluding j itself)
                _, m_idx = nbrs.kneighbors(embs[j:j + 1], n_neighbors=M + 1)
                m_knn_indices.append(m_idx[0, 1:M + 1])  # [M]
        m_knn_indices = np.array(m_knn_indices).reshape(n, K, M)  # [n, K, M]

        # Build sparse weight matrix (we only need for LPT, but for selection we use energy)
        # For active selection, we only need energy + isolation, so skip full W* here.
        return knn_indices, m_knn_indices

    def query(self, n, epoch):
        """
        ELPT active selection:
        1. Run LPT-like feature refinement (optional, we skip full LPT for efficiency)
        2. Compute energy
        3. Select high-energy & isolated samples
        """
        # Step 1: Get predictions and embeddings for ALL unlabeled samples
        idxs_unlabeled, all_probs, all_log_probs, all_logits, all_embs = self.pred(with_emb=True)
        U = len(idxs_unlabeled)

        # Step 2: Compute free energy
        energy = -torch.logsumexp(all_logits, dim=1)  # [U]

        # Step 3: Filter out OOD (keep low-energy 70%)
        energy_thres = torch.quantile(energy, self.energy_q)
        is_in_dist = (energy <= energy_thres)  # [U], bool

        # Step 4: Among in-distribution samples, find high-energy ones
        energy_in_dist = energy.clone()
        energy_in_dist[~is_in_dist] = -float('inf')  # mask OOD to -inf

        # Select candidate pool: top candidate_ratio * n by energy
        candidate_size = min(int(self.candidate_ratio * n), U)
        if candidate_size < n:
            # Not enough candidates, return random
            selected_local = np.random.choice(U, n, replace=False)
            return idxs_unlabeled[selected_local]

        topk_vals, topk_local_idxs = torch.topk(energy_in_dist, k=candidate_size, largest=True)
        topk_local_idxs = topk_local_idxs.cpu().numpy()  # [candidate_size]

        # Step 5: Among candidates, select most isolated (largest avg KNN distance)
        candidate_embs = all_embs[topk_local_idxs]
        candidate_embs = F.normalize(candidate_embs, p=2, dim=1).cpu().numpy()

        from sklearn.neighbors import NearestNeighbors
        nbrs = NearestNeighbors(n_neighbors=min(self.K + 1, len(candidate_embs))).fit(candidate_embs)
        distances, _ = nbrs.kneighbors(candidate_embs)  # [candidate_size, K+1]
        avg_knn_dist = distances[:, 1:].mean(axis=1)  # [candidate_size], exclude self

        # Select top-n most isolated
        isolated_rank = np.argsort(-avg_knn_dist)  # descending
        selected_in_candidate = isolated_rank[:n]
        selected_local_idxs = topk_local_idxs[selected_in_candidate]

        return idxs_unlabeled[selected_local_idxs]