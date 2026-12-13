import numpy as np
from scipy import sparse
import torch
from torch.nn import functional as F


def normalized_adjacency(likes):
    adjacency = sparse.bmat([[None, likes], [likes.T, None]], format="csr")
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inv_sqrt = np.zeros_like(degree)
    active = degree > 0
    inv_sqrt[active] = 1 / np.sqrt(degree[active])
    scaling = sparse.diags(inv_sqrt, format="csr")
    normalized = (scaling @ adjacency @ scaling).tocsr()
    normalized.sort_indices()
    return torch.sparse_csr_tensor(
        torch.from_numpy(normalized.indptr), torch.from_numpy(normalized.indices),
        torch.from_numpy(normalized.data), size=normalized.shape,
    )


def propagate(adjacency, embeddings, layers):
    layer = combined = embeddings
    for _ in range(layers):
        layer = torch.sparse.mm(adjacency, layer)
        combined = combined + layer
    return combined / (layers + 1)


def fit_item_embeddings(likes, dislikes, *, factors, layers, epochs, batch_size, seed):
    """Train LightGCN with BPR triplets drawn from observed binary ratings."""
    user_count, item_count = likes.shape
    positive_users = np.repeat(np.arange(user_count), np.diff(likes.indptr))
    has_dislikes = np.diff(dislikes.indptr)[positive_users] > 0
    positive_items = likes.indices[has_dislikes] + user_count
    positive_users = positive_users[has_dislikes]
    if not len(positive_users):
        raise ValueError("LightGCN требует пользователей с лайком и оценкой 0 в истории.")

    graph = normalized_adjacency(likes)
    generator = torch.Generator().manual_seed(seed)
    initial = torch.randn((user_count + item_count, factors), generator=generator) * 0.1
    embeddings = torch.nn.Parameter(initial)
    optimizer = torch.optim.Adam([embeddings], lr=0.01)
    rng = np.random.default_rng(seed)
    losses = []

    for _ in range(epochs):
        order = rng.permutation(len(positive_users))
        epoch_loss = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            users = positive_users[indices]
            positives = positive_items[indices]
            negative_slots = rng.integers(dislikes.indptr[users], dislikes.indptr[users + 1])
            negatives = dislikes.indices[negative_slots] + user_count
            triplets = torch.from_numpy(np.stack([users, positives, negatives]))

            optimizer.zero_grad(set_to_none=True)
            propagated = propagate(graph, embeddings, layers)
            user_vectors, liked_vectors, disliked_vectors = propagated[triplets]
            margin = (user_vectors * (liked_vectors - disliked_vectors)).sum(dim=1)
            bpr = F.softplus(-margin).mean()
            penalty = embeddings[triplets].square().sum() / (2 * len(indices))
            loss = bpr + 1e-4 * penalty
            loss.backward()
            optimizer.step()
            epoch_loss += float(bpr.detach()) * len(indices)
        losses.append(epoch_loss / len(order))

    with torch.no_grad():
        items = propagate(graph, embeddings, layers)[user_count:]
        item_vectors = F.normalize(items, dim=1).numpy()
    return item_vectors, losses
