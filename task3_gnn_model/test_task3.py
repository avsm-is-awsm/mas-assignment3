"""Tests for GNN-DQN, IDQN, and GraphReplayBuffer."""


import numpy as np
import pytest
import torch

from contract.types import Action, StepObservation, compute_obs_dims, load_config
from .networks import GNNQNetwork, IDQNNetwork, SpatialEdgeGATLayer
from .replay_buffer import GraphReplayBuffer

OBS, INDEP, EDGE = compute_obs_dims(load_config())
ACTIONS = len(Action)


def example(n):
    rng = np.random.default_rng(n)
    return StepObservation(
        rng.standard_normal((n, OBS), dtype=np.float32),
        rng.standard_normal((n, INDEP), dtype=np.float32),
        np.abs(np.arange(n)[:, None] - np.arange(n)) <= 1,
        rng.standard_normal((n, n, EDGE), dtype=np.float32),
    )


def inputs(n):
    x = example(n)
    return tuple(torch.from_numpy(a)[None] for a in (x.obs, x.adj, x.edge_feats))


def test_gnn_q_network_permutation_equivariance():
    model = GNNQNetwork(OBS, EDGE, ACTIONS)
    x, adj, edges = inputs(4)
    q, attention = model(x, adj, edges)
    p = [2, 0, 3, 1]
    new_q, new_attention = model(x[:, p], adj[:, p][:, :, p], edges[:, p][:, :, p])
    torch.testing.assert_close(new_q, q[:, p])
    assert len(attention) == len(new_attention) == 2
    for old, new in zip(attention, new_attention):
        torch.testing.assert_close(new, old[:, :, p][:, :, :, p])
        assert old.shape == (1, 4, 4, 4)
        assert not old.masked_select(~adj[:, None]).any()
        torch.testing.assert_close(old.sum(-1), torch.ones_like(old[..., 0]))


def test_gnn_q_network_zero_shot_scale_invariance():
    model = GNNQNetwork(OBS, EDGE, ACTIONS)
    for n in (2, 4, 12):
        q, _ = model(*inputs(n))
        assert q.shape == (1, n, ACTIONS)
        assert q.isfinite().all()


def test_graph_replay_buffer_variable_n_padding():
    buffer = GraphReplayBuffer(2)
    for n in (3, 2, 4):
        x = example(n)
        future = example(n)
        future.obs += 1
        buffer.push(x, np.arange(n), np.ones(n), future, n == 4)
        x.obs.fill(99)
    assert len(buffer) == 2
    batch = buffer.sample(2, torch.device("cpu"))
    assert sorted(batch.agent_mask.sum(1).tolist()) == [2, 4]
    assert batch.actions.dtype == torch.long
    assert batch.done.dtype == batch.adj.dtype == torch.bool
    model = GNNQNetwork(OBS, EDGE, ACTIONS)
    q, attention = model(batch.obs, batch.adj, batch.edge_feats, batch.agent_mask)
    for i, mask in enumerate(batch.agent_mask):
        n = int(mask.sum())
        assert mask.tolist() == [True] * n + [False] * (4 - n)
        x, adj, edges = inputs(n)
        torch.testing.assert_close(batch.obs[i, :n], x[0])
        torch.testing.assert_close(batch.next_obs[i, :n], x[0] + 1)
        assert not batch.adj[i, n:].any() and not batch.adj[i, :, n:].any()
        assert not batch.next_edge_feats[i, :, n:].any()
        assert not batch.rewards[i, n:].any()
        assert batch.done[i].item() == (n == 4)
        torch.testing.assert_close(q[i, :n], model(x, adj, edges)[0][0])
        assert not q[i, n:].any()
        for weights in attention:
            assert not weights[i, :, n:].any() and not weights[i, :, :, n:].any()
    q.square().mean().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())


@pytest.mark.parametrize("dueling", [True, False])
def test_idqn_rows_are_independent(dueling):
    model = IDQNNetwork(INDEP, ACTIONS, dueling=dueling)
    x = torch.from_numpy(example(4).idqn_obs)[None]
    q = model(x)
    assert q.shape == (1, 4, ACTIONS)
    torch.testing.assert_close(model(x[:, :1]), q[:, :1])


def test_two_equal_neighbors_average_their_messages():
    layer = SpatialEdgeGATLayer(1, EDGE, num_heads=1)
    with torch.no_grad():
        for param in layer.parameters():
            param.zero_()
        layer.message.weight[0, 0] = 1
        layer.message.weight[0, -1] = 2
        layer.output.weight.fill_(1)
    h = torch.tensor([[[2.], [6.], [100.]]])
    adj = torch.ones(1, 3, 3, dtype=torch.bool)
    edges = torch.zeros(1, 3, 3, EDGE)
    edges[0, 0, 1, -1] = 1
    mask = torch.tensor([[True, True, False]])
    update, weights = layer(h, adj, edges, mask)
    torch.testing.assert_close(weights[0, 0, 0], torch.tensor([.5, .5, 0.]))
    torch.testing.assert_close(update[0, :, 0], torch.tensor([5., 4., 0.]))
