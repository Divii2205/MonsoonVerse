"""Causality by construction: one VAYU step can only move information `blocks` cells.
The gradient of one output cell w.r.t. every input cell further away than that must be exactly zero."""
import torch

from monsoonverse.net import VayuNet


def _random_net(blocks):
    torch.manual_seed(0)
    net = VayuNet(torch.randn(4, 32, 36), width=16, blocks=blocks)
    torch.nn.init.normal_(net.head.weight, std=0.1)          # the real head starts at zero; make it non-trivial
    for b in net.blocks:
        torch.nn.init.constant_(b.gamma, 1.0)
    return net


def _reach(net, cy=16, cx=18):
    a3 = torch.randn(1, 18, 32, 36, requires_grad=True)
    climn = torch.randn(1, 6, 32, 36)
    sc = torch.randn(1, 2)
    out, _ = net.step(a3, climn, sc)
    out[0, :, cy, cx].sum().backward()
    g = a3.grad[0].abs().sum(0)
    ys, xs = torch.nonzero(g, as_tuple=True)
    return int(torch.maximum((ys - cy).abs(), (xs - cx).abs()).max())


def test_one_step_reach_equals_block_count():
    for blocks in (2, 4):
        assert _reach(_random_net(blocks)) == blocks


def test_rollout_reach_grows_by_block_count_per_day():
    net = _random_net(4)
    a3 = torch.zeros(1, 18, 32, 36, requires_grad=True)
    climn = torch.randn(1, 3, 6, 32, 36); sc = torch.randn(1, 3, 2)
    out, _ = net.rollout(a3, climn, sc)
    out[0, 2, :, 16, 18].sum().backward()            # day 3
    g = a3.grad[0].abs().sum(0)
    ys, xs = torch.nonzero(g, as_tuple=True)
    assert int(torch.maximum((ys - 16).abs(), (xs - 18).abs()).max()) <= 12
