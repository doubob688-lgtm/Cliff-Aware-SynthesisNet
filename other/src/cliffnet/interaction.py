"""Chemistry-condition interaction head for pairwise reaction ranking."""

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ConditionInteractionRanker(nn.Module):
    def __init__(self, tree_width, condition_width, hidden_width=128, dropout=0.1):
        super().__init__()
        self.tree = nn.Linear(tree_width, hidden_width)
        self.condition = nn.Linear(condition_width, hidden_width)
        self.score = nn.Sequential(
            nn.Linear(3 * hidden_width, hidden_width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_width, 1),
        )

    def forward(self, tree, condition, tree_index=None):
        h_tree = torch.tanh(self.tree(tree))
        if tree_index is not None:
            h_tree = h_tree[tree_index]
        h_condition = torch.tanh(self.condition(condition))
        return self.score(torch.cat((h_tree, h_condition, h_tree * h_condition), dim=-1)).squeeze(-1)


def _pair_tensors(pairs, observation_index, device):
    return (
        torch.tensor([observation_index[p["tree_A"]] for p in pairs], dtype=torch.long, device=device),
        torch.tensor([observation_index[p["tree_B"]] for p in pairs], dtype=torch.long, device=device),
        torch.tensor([p["preference_label"] for p in pairs], dtype=torch.float32, device=device),
    )


def _binary_metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = probabilities >= 0.5
    positives, negatives = labels == 1, labels == 0
    comparisons = probabilities[positives, None] - probabilities[None, negatives]
    auc = float(((comparisons > 0).sum() + 0.5 * (comparisons == 0).sum()) / comparisons.size)
    return {"pairs": int(len(labels)), "accuracy": float((predictions == labels).mean()), "roc_auc": auc}


def train_interaction_ranker(tree_features, condition_features, observation_index, pair_splits,
                             epochs=200, hidden_width=128, dropout=0.1,
                             learning_rate=1e-3, weight_decay=1e-4, seed=0):
    """Fit on train pairs, select by benchmark loss, evaluate test once."""
    if any(not pair_splits[name] for name in ("train", "benchmark", "test")):
        raise ValueError("Train, benchmark, and test pairs must all be nonempty")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    tree = torch.as_tensor(tree_features, dtype=torch.float32, device=device)
    unique_tree, tree_index = torch.unique(tree, dim=0, return_inverse=True)
    condition = torch.as_tensor(condition_features, dtype=torch.float32, device=device)
    tensors = {name: _pair_tensors(rows, observation_index, device) for name, rows in pair_splits.items()}
    model = ConditionInteractionRanker(tree.shape[1], condition.shape[1], hidden_width, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    best_state, best_loss, best_epoch = None, float("inf"), None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        scores = model(unique_tree, condition, tree_index)
        a, b, labels = tensors["train"]
        loss = F.binary_cross_entropy_with_logits(scores[a] - scores[b], labels)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            scores = model(unique_tree, condition, tree_index)
            a, b, labels = tensors["benchmark"]
            benchmark_loss = float(F.binary_cross_entropy_with_logits(scores[a] - scores[b], labels))
        if benchmark_loss < best_loss:
            best_state, best_loss, best_epoch = copy.deepcopy(model.state_dict()), benchmark_loss, epoch

    model.load_state_dict(best_state)
    model.eval()
    metrics = {}
    with torch.no_grad():
        scores = model(unique_tree, condition, tree_index)
        for name, rows in pair_splits.items():
            a, b, labels = tensors[name]
            probabilities = torch.sigmoid(scores[a] - scores[b]).cpu().numpy()
            metrics[name] = _binary_metrics(labels.cpu().numpy(), probabilities)
    return model, {"best_epoch": best_epoch, "benchmark_logistic_loss": best_loss, "metrics": metrics}
