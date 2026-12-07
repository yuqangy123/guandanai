"""Play the released PerfectDan checkpoint against a rule-based team.

``run_rule_match.py`` only constructs the agents; for learning agents that
means randomly initialised weights. This script loads the released
PerfectDan checkpoint so the match reflects the trained policy.

Seats 0/2 are PerfectDan, seats 1/3 are the chosen rule baseline.

Example:
    python examples/run_perfectdan_match.py --opponent base7 --episodes 1
"""

import argparse
import os
import time

import numpy as np

import guandan_rlcard
from guandan_rlcard.baselines import get_agent_class
from guandan_rlcard.baselines.perfectdan.ppo_agent import PPOGuandanAgent

DEFAULT_MODEL = os.path.join(
    'checkpoints', 'final_checkpoint.pt')


def load_checkpoint(path, device):
    import torch
    try:
        print(f'loading checkpoint from {path} with {device}')
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # torch < 2.0 has no weights_only argument
        return torch.load(path, map_location=device)


def build_perfectdan(seat, np_random, checkpoint, device):
    agent = PPOGuandanAgent(
        player_id=seat, np_random=np_random, device=device,
        preserve_rnn_state=True)
    if 'policy_network_state_dict' in checkpoint:
        agent.policy_network.load_state_dict(
            checkpoint['policy_network_state_dict'])
        agent.value_network.load_state_dict(
            checkpoint['value_network_state_dict'])
        print(f'loaded policy_network_state_dict and value_network_state_dict checkpoint')
    else:
        agent.policy_network.load_state_dict(
            checkpoint['policy_player%d' % seat])
        agent.value_network.load_state_dict(
            checkpoint['value_player%d' % seat])
        print(f'loaded policy_player{seat} and value_player{seat} checkpoint')
        
    agent.policy_network.eval()
    agent.value_network.eval()
    agent.train_mode = False
    return agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=DEFAULT_MODEL,
                        help='PerfectDan checkpoint file')
    parser.add_argument('--opponent', default='base7',
                        help='rule baseline: random or base1..base8')
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cpu', help="'cpu' or 'cuda'")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit('checkpoint not found: %s' % args.model)

    checkpoint = load_checkpoint(args.model, args.device)
    opponent_cls = get_agent_class(args.opponent)

    env = guandan_rlcard.make({'seed': args.seed})
    agents = [
        build_perfectdan(0, np.random.RandomState(args.seed),
                         checkpoint, args.device),
        opponent_cls(1, np.random.RandomState(args.seed + 1)),
        build_perfectdan(2, np.random.RandomState(args.seed + 2),
                         checkpoint, args.device),
        opponent_cls(3, np.random.RandomState(args.seed + 3)),
    ]
    env.set_agents(agents)

    wins = [0, 0]
    start = time.time()
    for episode in range(args.episodes):
        for agent in agents:
            agent.reset()
        _, payoffs = env.run()
        winner = env.game.winner_team
        wins[winner] += 1
        print('episode %d: winner team %d, deals %s, payoffs %s' % (
            episode, winner, env.game.gwin, payoffs))

    elapsed = time.time() - start
    print('\n%d episodes in %.1fs' % (args.episodes, elapsed))
    print('PerfectDan (seats 0/2) episode win rate: %.2f%%' % (
        100.0 * wins[0] / args.episodes))
    print('%s (seats 1/3) episode win rate: %.2f%%' % (
        args.opponent, 100.0 * wins[1] / args.episodes))



if __name__ == '__main__':
    main()
