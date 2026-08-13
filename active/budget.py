import numpy as np

class BudgetAllocator():
    def __init__(self, budget, cfg):
        self.budget = budget
        self.max_epochs = cfg.TRAINER.MAX_EPOCHS
        self.cfg = cfg
        self.ratio = getattr(self.cfg.ADA_CS, 'RATIO', 0.0)
        self.cs_min_ratio = 0.0
        self.cs_max_ratio = 0.7
        self.build_budgets()

    def build_budgets(self):
        self.budgets = np.zeros(self.cfg.TRAINER.MAX_EPOCHS, dtype=np.int32)
        rounds_cfg = self.cfg.ADA.ROUNDS

        if isinstance(rounds_cfg, (list, tuple)):
            # Case 1: explicit round indices, e.g., [10, 12, 14, 16, 18]
            rounds = sorted(set(int(r) for r in rounds_cfg))
            # Ensure all rounds are valid
            rounds = [r for r in rounds if 0 <= r < self.cfg.TRAINER.MAX_EPOCHS]
            if not rounds:
                raise ValueError("No valid rounds specified in ADA.ROUNDS")
        elif isinstance(rounds_cfg, int):
            # Case 2: number of selection rounds, e.g., 5
            n_rounds = rounds_cfg
            if n_rounds <= 0:
                raise ValueError("ADA.ROUNDS as int must be > 0")
            max_epoch = self.cfg.TRAINER.MAX_EPOCHS
            # Distribute rounds evenly across training, excluding epoch 0 if needed
            # We use linspace to get exactly n_rounds points in [0, max_epoch)
            rounds = np.linspace(0, max_epoch - 1, num=n_rounds, dtype=int).tolist()
            rounds = sorted(set(rounds))  # remove duplicates if max_epoch < n_rounds
        else:
            raise TypeError(f"Unsupported type for ADA.ROUNDS: {type(rounds_cfg)}")

        # 原始总 budget 分配（先均匀分，最后补余数）
        for r in rounds:
            self.budgets[r] = self.budget // len(rounds)
        self.budgets[rounds[-1]] += self.budget - self.budgets.sum()

        # 如果启用了 ADA-CS 模块，则拆分 budgets 为 ada 和 cs 两部分
        if self.ratio > 0:
            self.budgets_ada = np.zeros_like(self.budgets)
            self.budgets_cs = np.zeros_like(self.budgets)

            total_allocated_ada = 0
            total_allocated_cs = 0

            # 前 N-1 轮：按比例取整分配
            for r in rounds[:-1]:
                b = self.budgets[r]
                cs_b = int(b * self.ratio)  # 向下取整
                ada_b = b - cs_b  # 确保 ada + cs = b
                self.budgets_ada[r] = ada_b
                self.budgets_cs[r] = cs_b
                total_allocated_ada += ada_b
                total_allocated_cs += cs_b

            # 最后一轮：用尽剩余所有 budget
            last_round = rounds[-1]
            remaining_total = self.budget - (total_allocated_ada + total_allocated_cs)
            # 按原始比例分配剩余部分
            last_cs = int(remaining_total * self.ratio)
            last_ada = remaining_total - last_cs

            self.budgets_ada[last_round] = last_ada
            self.budgets_cs[last_round] = last_cs
        else:
            # 未启用 CS：全部视为 ADA 预算
            self.budgets_ada = self.budgets.copy()
            self.budgets_cs = np.zeros_like(self.budgets)

    def get_budget(self, epoch):
        curr_total = self.budgets[epoch]
        used_total = self.budgets[:epoch].sum()

        if self.ratio <= 0:
            return curr_total, 0, used_total
        else:
            return self.budgets_ada[epoch], self.budgets_cs[epoch], used_total

    def update_cs_ratio(self, epoch, dynamic_ratio):
        """
        Dynamically update the ADA/CS split for a specific epoch based on proxy CSS.

        Args:
            epoch (int): current epoch index
            dynamic_ratio (float): desired CS ratio (e.g., 0.4 for 40% CS)
                                   This is the fraction of total budget for this epoch to assign to CS.
        """
        if self.ratio <= 0:
            return  # CS not enabled

        if self.budgets[epoch] == 0:
            return  # no budget this epoch, skip

        # Clamp dynamic_ratio to allowed range
        clamped_ratio = np.clip(dynamic_ratio, self.cs_min_ratio, self.cs_max_ratio)

        total_b = self.budgets[epoch]
        new_cs_b = max(1, int(total_b * clamped_ratio))
        new_ada_b = total_b - new_cs_b

        # Update in-place
        self.budgets_cs[epoch] = new_cs_b
        self.budgets_ada[epoch] = new_ada_b
