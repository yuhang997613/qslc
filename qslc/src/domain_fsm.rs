//! E7: 五域耦合 FSM 与能量预算检查 (运行时侧)。
//!
//! 与 qis_formal/QIS_5Domain_Invariance.v 的 fsm_5d_step_12 对齐: 12 步转移顺序,
//! 无自耦合, M<->E 双向。能量以每域预算记账; 任一步超出该域预算 -> 拒绝 (返回 Err)。

pub const DOMAINS: [&str; 5] = ["P", "E", "M", "Q", "Th"];

/// 12 步耦合转移 (from, to) 按序执行: P->E, E->M, M->Q, Q->Th, Th->M, M->E, E->P, P->Q, Q->M, M->Th, Th->E, E->Q
pub const FSM_12: [(usize, usize); 12] = [
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 2), (2, 1),
    (1, 0), (0, 3), (3, 2), (2, 4), (4, 1), (1, 3),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DomainEnergy {
    pub energy: [u32; 5],
    pub budget: [u32; 5],
    pub log: Vec<(usize, usize, u32)>,   // (from, to, amount) 已接受的转移
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetViolation {
    pub domain: usize,
    pub requested: u32,
    pub remaining: u32,
}

impl DomainEnergy {
    pub fn new(budget: [u32; 5]) -> Self {
        Self { energy: [0; 5], budget, log: Vec::new() }
    }

    /// 从 from 域向 to 域转移 amount 的能量。任一侧超预算即拒绝, 且不改变状态。
    pub fn transfer(&mut self, from: usize, to: usize, amount: u32) -> Result<(), BudgetViolation> {
        if from == to {
            return Err(BudgetViolation { domain: from, requested: amount, remaining: 0 });
        }
        let src_remaining = self.budget[from].saturating_sub(self.energy[from]);
        let dst_remaining = self.budget[to].saturating_sub(self.energy[to]);
        if amount > src_remaining {
            return Err(BudgetViolation { domain: from, requested: amount, remaining: src_remaining });
        }
        if amount > dst_remaining {
            return Err(BudgetViolation { domain: to, requested: amount, remaining: dst_remaining });
        }
        self.energy[from] += amount;
        self.energy[to] += amount;
        self.log.push((from, to, amount));
        Ok(())
    }

    /// 按 12 步顺序执行一次耦合事件, 每步转移 amount。任一步被拒即整体失败 (已完成步保留在 log 中)。
    pub fn coupling_event(&mut self, amount: u32) -> Result<(), BudgetViolation> {
        for (from, to) in FSM_12.iter().copied() {
            self.transfer(from, to, amount)?;
        }
        Ok(())
    }

    pub fn total(&self) -> u32 { self.energy.iter().sum() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsm_has_twelve_steps() { assert_eq!(FSM_12.len(), 12); }

    #[test]
    fn fsm_has_no_self_coupling() {
        assert!(FSM_12.iter().all(|(a, b)| a != b));
    }

    #[test]
    fn fsm_me_is_bidirectional() {
        assert!(FSM_12.contains(&(2, 1)) && FSM_12.contains(&(1, 2)));
    }

    #[test]
    fn transfer_charges_and_logs() {
        let mut e = DomainEnergy::new([10, 10, 10, 10, 10]);
        assert!(e.transfer(0, 1, 3).is_ok());
        assert_eq!(e.energy[0], 3);
        assert_eq!(e.energy[1], 3);
        assert_eq!(e.log.len(), 1);
    }

    #[test]
    fn budget_violation_is_refused_without_state_change() {
        let mut e = DomainEnergy::new([5, 5, 5, 5, 5]);
        assert!(e.transfer(0, 1, 9).is_err());
        assert_eq!(e.energy, [0, 0, 0, 0, 0]);
        assert!(e.log.is_empty());
    }

    #[test]
    fn self_coupling_rejected() {
        let mut e = DomainEnergy::new([5, 5, 5, 5, 5]);
        assert!(e.transfer(2, 2, 1).is_err());
    }

    #[test]
    fn coupling_event_consumes_twelve_transfers() {
        let mut e = DomainEnergy::new([100, 100, 100, 100, 100]);
        assert!(e.coupling_event(1).is_ok());
        assert_eq!(e.log.len(), 12);
    }

    #[test]
    fn coupling_event_stops_when_budget_is_exhausted() {
        let mut e = DomainEnergy::new([3, 100, 100, 100, 100]);
        assert!(e.coupling_event(2).is_err());
        assert!(e.log.len() < 12);
    }
}
