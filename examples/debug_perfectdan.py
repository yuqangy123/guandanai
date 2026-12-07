"""Minimal smoke test for the PerfectDan checkpoint loaded into
PPOGuandanAgent. Verifies weight loading is strict, then prints the
first action chosen in each episode so we can tell whether the policy
is alive (produces non-PASS actions) or effectively dead.

Run from your (rlcard) conda env:
    python examples/debug_perfectdan.py
"""

import os
import sys
import random

import numpy as np
import torch

# Make sure we import guandan_rlcard from THIS checkout
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

import guandan_rlcard
from guandan_rlcard.baselines.perfectdan.ppo_agent import PPOGuandanAgent


DEFAULT_MODEL = os.path.join(
    ROOT, 'weights', 'perfectdan',
    'final_checkpoint.pt.perfectdan_final_checkpoint.pt.pt')


def main():
    if not os.path.exists(DEFAULT_MODEL):
        raise SystemExit('checkpoint not found: %s' % DEFAULT_MODEL)

    print('Loading checkpoint: %s' % DEFAULT_MODEL)
    ckpt = torch.load(DEFAULT_MODEL, map_location='cpu', weights_only=False)
    print('Top-level keys:', sorted(ckpt.keys()))

    env = guandan_rlcard.make({'seed': 42})
    env.set_agents([
        PPOGuandanAgent(0, np.random.RandomState(1), device='cpu',
                        preserve_rnn_state=True, verbose=True),
        guandan_rlcard.baselines.get_agent_class('base7')(
            1, np.random.RandomState(2)),
        PPOGuandanAgent(2, np.random.RandomState(3), device='cpu',
                        preserve_rnn_state=True, verbose=True),
        guandan_rlcard.baselines.get_agent_class('base7')(
            3, np.random.RandomState(4)),
    ])

    for seat in (0, 2):
        agent = env.agents[seat]
        policy_key = 'policy_player%d' % seat
        value_key = 'value_player%d' % seat
        policy_sd = ckpt[policy_key]
        value_sd = ckpt[value_key]

        # Try strict load first to detect key mismatch
        policy_missing = policy_sd.keys() - agent.policy_network.state_dict().keys()
        policy_extra = agent.policy_network.state_dict().keys() - policy_sd.keys()
        value_missing = value_sd.keys() - agent.value_network.state_dict().keys()
        value_extra = agent.value_network.state_dict().keys() - value_sd.keys()
        print('\n=== Seat %d policy ===' % seat)
        print('  missing in ckpt :', sorted(policy_missing)[:10])
        print('  extra in ckpt   :', sorted(policy_extra)[:10])
        print('=== Seat %d value ===' % seat)
        print('  missing in ckpt :', sorted(value_missing)[:10])
        print('  extra in ckpt   :', sorted(value_extra)[:10])

        if not policy_missing and not policy_extra and not value_missing and not value_extra:
            agent.policy_network.load_state_dict(policy_sd, strict=True)
            agent.value_network.load_state_dict(value_sd, strict=True)
            print('  strict load OK.')
        else:
            print('  WARNING: key mismatch! Trying non-strict load...')
            agent.policy_network.load_state_dict(policy_sd, strict=False)
            agent.value_network.load_state_dict(value_sd, strict=False)

        agent.policy_network.eval()
        agent.value_network.eval()
        agent.train_mode = False

        # Sanity-check weight statistics
        w = next(agent.policy_network.parameters())
        print('  first-layer weight mean=%.4f std=%.4f absmax=%.4f numel=%d' % (
            w.mean().item(), w.std().item(), w.abs().max().item(), w.numel()))

    # Play one episode with instrumentation
    print('\n--- Starting episode 0 (traced) ---')
    trajectories, payoffs = env.run()
    print('winner_team =', env.game.winner_team)
    print('deals       =', env.game.gwin)
    print('payoffs     =', payoffs)

    # Summarise every PPO agent step (ignoring PASS)
    for seat in (0, 2):
        agent = env.agents[seat]
        if hasattr(agent, 'step_history') and agent.step_history:
            actions = [s['action'] for s in agent.step_history if s['action'] and s['action'][0] != 'PASS']
            print('\nSeat %d non-PASS actions (%d / %d total steps):' % (
                seat, len(actions), len(agent.step_history)))
            for s in agent.step_history[:5]:
                print('  step %d -> %s' % (s['step_index'], s['action']))
        else:
            print('Seat %d has no step_history!' % seat)


if __name__ == '__main__':
    main()
