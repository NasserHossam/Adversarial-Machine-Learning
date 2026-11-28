"""Ensemble of classifiers.

Members (diverse on purpose):
  baseline : BaselineCNN (the Step 1 model, the attack target)
  wide_cnn : WideCNN   - different architecture (5x5 kernels, batch norm)
  mlp      : MLP       - no convolutions at all
  noisy_cnn: BaselineCNN trained with random +-EPS noise added to the inputs (data diversity)

Strategies:
  soft  : average the members' class probabilities, predict the argmax
  hard  : majority vote of the members' predicted classes (ties -> highest summed probability)
  stack : logistic regression trained on the members' probabilities on the VALIDATION split

forward() returns log-probabilities, so softmax(forward(x)) gives the ensemble's class
distribution and the same QueryCounter / margin code works for single models and ensembles.
"""
import pickle
import torch
import torch.nn as nn
from config import MODEL_DIR
from models import BaselineCNN, WideCNN, MLP

MEMBERS = {"baseline": BaselineCNN, "wide_cnn": WideCNN, "mlp": MLP, "noisy_cnn": BaselineCNN}


def load_member(name):
    m = MEMBERS[name]()
    file = "baseline_cnn.pt" if name == "baseline" else f"{name}.pt"
    m.load_state_dict(torch.load(MODEL_DIR / file))
    return m.eval()


class Ensemble(nn.Module):
    def __init__(self, strategy="soft", names=tuple(MEMBERS)):
        super().__init__()
        self.strategy, self.names = strategy, list(names)
        self.members = nn.ModuleList(load_member(n) for n in self.names)
        if strategy == "stack":
            self.stacker = pickle.load(open(MODEL_DIR / "stacker.pkl", "rb"))

    def member_probs(self, x):
        return torch.stack([torch.softmax(m(x), 1) for m in self.members])  # [M, N, 10]

    def forward(self, x):
        P = self.member_probs(x)
        if self.strategy == "soft":
            p = P.mean(0)
        elif self.strategy == "hard":
            votes = nn.functional.one_hot(P.argmax(2), 10).float().sum(0)   # [N, 10]
            p = votes + 1e-3 * P.mean(0)  # tie-break with probabilities
            p = p / p.sum(1, keepdim=True)
        elif self.strategy == "stack":
            feats = P.permute(1, 0, 2).reshape(x.shape[0], -1).numpy()
            p = torch.from_numpy(self.stacker.predict_proba(feats)).float()
        return torch.log(p.clamp_min(1e-12))
