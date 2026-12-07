"""Reward credit and recurrent boundaries for PerfectDan collection."""

import collections
import itertools
import logging

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from guandan_rlcard.baselines.perfectdan import ppo_agent, train


PASS = ['PASS', 'PASS', 'PASS']


def reward_agent(seat):
    """Use the production agent methods without allocating unused networks."""
    agent = ppo_agent.PPOGuandanAgent.__new__(ppo_agent.PPOGuandanAgent)
    ppo_agent.Player.__init__(agent, seat, np.random.RandomState(seat))
    agent.device = 'cpu'
    agent.state_dim = 3
    agent.abstract_action_dim = 4
    agent.verbose = False
    agent.train_mode = True
    agent.logger = logging.getLogger('perfectdan-reward-test')
    agent.reward_shaper = ppo_agent.RewardShaper()
    agent.memory = ppo_agent.PPOMemory(batch_size=8, max_size=32, gamma=1., gae_lambda=1.)
    agent.history_buffer = collections.deque(maxlen=40)
    agent.policy_hidden_state = None
    agent.value_hidden_state = None
    agent.current_state = None
    agent.current_action = None
    agent.has_finished = False
    agent.step_history = []
    return agent


def decision(seat, action, trace_index=0, valid=True, reward=0.):
    return {
        'player_id': seat, 'action': action,
        'state_tensor': torch.zeros((1, 3)),
        'history_tensor': torch.zeros((1, 1, 3)),
        'abstract_action_idx': (1 if action[0] == 'PASS' else 0) if valid else -1,
        'action_features': [torch.zeros(2)] if valid else [],
        'action_mask': torch.ones((1, 4)),
        'log_prob': 0., 'value': 0., 'reward': reward,
        'trace_index': trace_index,
    }


def test_terminal_loss_reaches_pass_decisions_and_ignores_finished_noops():
    agent = reward_agent(1)
    agent.step_history = [
        decision(1, ['Single', '3', ['S3']]),
        decision(1, PASS), decision(1, PASS),
        decision(1, PASS, valid=False),
    ]

    agent.on_episode_end({'finished_players': [0, 2, 1, 3]}, winner_team=0)
    agent.memory.compute_advantages_and_returns()

    assert len(agent.memory) == 3
    np.testing.assert_allclose(agent.memory.rewards[:3], [0., 0., -3.])
    np.testing.assert_array_equal(agent.memory.dones[:3], [0, 0, 1])
    np.testing.assert_allclose(agent.memory.returns, [-3., -3., -3.])


def test_terminal_payoff_is_added_to_existing_last_decision_reward():
    agent = reward_agent(0)
    agent.step_history = [
        decision(0, ['Single', '3', ['S3']], reward=0.4),
        decision(0, PASS, reward=0.1),
    ]

    agent.on_episode_end({'finished_players': [0, 2, 1, 3]}, winner_team=0)

    np.testing.assert_allclose(agent.memory.rewards[:2], [0.4, 3.1])


def test_terminal_reward_stays_on_last_play_when_later_queries_are_noops():
    agent = reward_agent(0)
    agent.step_history = [
        decision(0, ['Single', '3', ['S3']]),
        decision(0, PASS, valid=False),
    ]

    agent.on_episode_end({'finished_players': [0, 2, 1, 3]}, winner_team=0)

    assert len(agent.memory) == 1
    assert agent.memory.rewards[0] == 3.
    assert agent.memory.dones[0] == 1


def test_trick_reward_only_targets_current_trick_and_is_idempotent():
    agent = reward_agent(0)
    first_trick = [(0, ['Single', '2', ['S2']]), (1, PASS), (2, PASS), (3, PASS)]
    current_trick = [(0, ['Single', '3', ['S3']]), (1, ['Single', '4', ['S4']]),
                     (2, PASS), (3, PASS), (0, PASS)]
    agent.step_history = [
        decision(0, first_trick[0][1], trace_index=0),
        decision(0, current_trick[0][1], trace_index=4),
        decision(0, PASS, trace_index=8),
    ]
    state = {
        'trace': first_trick + current_trick, 'round_completed': True,
        'global_turn_count': 2, 'turn_winner': 1,
        'all_players_hands': {seat: ['S3'] * 26 for seat in range(4)},
    }

    agent.observe(state)
    agent.observe(state)

    np.testing.assert_allclose([step['reward'] for step in agent.step_history], [0., 0., -0.3])
    assert agent.reward_shaper.turn_count == 2


@pytest.mark.parametrize('finish_order', list(itertools.permutations(range(4))))
def test_terminal_reward_is_team_consistent_and_zero_sum_for_every_finish_order(finish_order):
    shaper = ppo_agent.RewardShaper()
    winner_team = finish_order[0] % 2
    teammate_rank = finish_order.index((finish_order[0] + 2) % 4)
    gain = {1: 3., 2: 2., 3: 1.}[teammate_rank]

    rewards = [shaper.calculate_final_reward(
        {'finished_players': list(finish_order)}, winner_team, seat) for seat in range(4)]

    assert rewards[0] == rewards[2]
    assert rewards[1] == rewards[3]
    assert sum(rewards) == 0.
    assert rewards == [gain if seat % 2 == winner_team else -gain for seat in range(4)]


def test_trick_outcome_reaches_last_pass_and_prior_actions_via_gae(monkeypatch):
    agent = reward_agent(0)
    play = ['Single', '3', ['S3']]
    agent.step_history = [decision(0, play, trace_index=0), decision(0, PASS, trace_index=4)]
    monkeypatch.setattr(agent.reward_shaper, 'calculate_final_reward', lambda *args: 0.)

    agent.observe({
        'trace': [(0, play), (1, ['Single', '4', ['S4']]), (2, PASS), (3, PASS), (0, PASS)],
        'round_completed': True, 'global_turn_count': 1, 'turn_winner': 1,
        'all_players_hands': {seat: ['S3'] * 26 for seat in range(4)},
    })
    agent.on_episode_end({'finished_players': [1, 3, 0, 2]}, winner_team=1)
    agent.memory.compute_advantages_and_returns()

    np.testing.assert_allclose(agent.memory.rewards[:2], [0., -0.3])
    np.testing.assert_allclose(agent.memory.returns, [-0.3, -0.3])


def test_older_steps_can_locate_their_trick_from_raw_trace_snapshot():
    agent = reward_agent(0)
    previous = [(0, ['Single', '2', ['S2']]), (1, PASS), (2, PASS), (3, PASS)]
    current = [(0, ['Single', '3', ['S3']]), (1, PASS), (2, PASS), (3, PASS)]
    old_step = decision(0, previous[0][1])
    current_step = decision(0, current[0][1])
    for step, prefix in ((old_step, []), (current_step, previous)):
        del step['trace_index']
        step['raw_state'] = {'trace': list(prefix)}
    agent.step_history = [old_step, current_step]

    agent.observe({
        'trace': previous + current, 'round_completed': True,
        'global_turn_count': 2, 'turn_winner': 0,
        'all_players_hands': {seat: ['S3'] * 26 for seat in range(4)},
    })

    np.testing.assert_allclose([step['reward'] for step in agent.step_history], [0., 0.4])


def test_noncompleted_observation_does_not_assign_or_repeat_trick_reward():
    agent = reward_agent(0)
    agent.step_history = [decision(0, ['Single', '3', ['S3']], reward=0.25)]
    agent.current_state = {'self': 0}
    agent.current_action = agent.step_history[0]['action']

    agent.observe({'trace': [(0, agent.current_action)], 'round_completed': False})

    assert agent.step_history[0]['reward'] == 0.25
    assert agent.reward_shaper.current_turn_states['previous_oracle'] is None
    assert agent.current_state is None
    assert agent.current_action is None


def test_reset_clears_recurrent_state_and_keeps_collected_memory():
    agent = reward_agent(0)
    agent.history_buffer.append(torch.ones(3))
    agent.policy_hidden_state = (torch.ones((2, 1, 3)), torch.ones((2, 1, 3)))
    agent.value_hidden_state = (torch.ones((2, 1, 3)), torch.ones((2, 1, 3)))
    agent.has_finished = True
    agent._last_rewarded_trick_end = 9
    agent.step_history = [decision(0, PASS)]
    agent.memory.store(state=torch.zeros((1, 3)), history_state=None, action=0,
                       log_prob=0., val=0., reward=1., done=True)

    agent.reset()

    assert not agent.history_buffer
    assert agent.policy_hidden_state is None
    assert agent.value_hidden_state is None
    assert agent.has_finished is False
    assert agent._last_rewarded_trick_end is None
    assert agent.step_history == []
    assert len(agent.memory) == 1
    torch.testing.assert_close(agent.get_history_tensor(), torch.zeros((1, 1, 3)))


def test_training_environment_broadcasts_completed_trick_to_all_four_agents():
    worker = train.StandaloneWorker.__new__(train.StandaloneWorker)
    worker.worker_id = 0
    worker.config = {'seed': 42}
    env = worker.create_environment()
    agents = [reward_agent(seat) for seat in range(4)]
    for seat, agent in enumerate(agents):
        def select_action(parsed, evaluation=False, current_seat=seat):
            action = next(action for action in parsed['actionList']
                          if action[0] == ('Single' if current_seat == 0 else 'PASS'))
            return action, {
                'state': torch.zeros((1, 3)), 'history_states': torch.zeros((1, 1, 3)),
                'perfect_info': None, 'action_idx': parsed['actionList'].index(action),
                'abstract_action_idx': 0, 'log_prob': 0., 'value': 0.,
                'action_mask': torch.ones((1, 4)), 'action_features': [torch.zeros(2)],
                'next_policy_hidden': None, 'next_value_hidden': None,
            }
        agent.select_action = select_action
    env.set_agents(agents)
    env.reset()
    env.game.round.current_player = 0
    state = env.game.get_state(0)

    for seat in range(4):
        action = agents[seat].step(state)
        state, next_seat = env.step(action)
        assert next_seat == (seat + 1) % 4

    assert state['round_completed'] is True
    assert [agent.step_history[0]['trace_index'] for agent in agents] == [0, 1, 2, 3]
    np.testing.assert_allclose([agent.step_history[0]['reward'] for agent in agents],
                               [0.4, -0.1, 0.1, -0.1])
    assert all(agent.reward_shaper.current_turn_states['previous_oracle'] == -1 for agent in agents)


def test_perfect_information_encodes_all_three_opponent_hands_and_step_counts():
    agent = reward_agent(1)
    agent.perfect_info_dim = 165
    agent.state_encoder = ppo_agent.OptimizedGuandanStateEncoder(device='cpu')
    state = {
        'all_players_hands': {
            0: ['S2', 'H3', 'SB'], 1: ['D7'],
            2: ['C4', 'C4', 'HR'], 3: ['DA', 'S5'],
        },
        'min_steps_estimation': {0: 2, 1: 99, 2: 3, 3: 4},
    }

    features = agent._extract_perfect_info_features(state)

    expected = torch.zeros((1, 165))
    expected[0, 0] = 1.  # Opponent 0: S2.
    expected[0, 14] = 1.  # H3, in suit-major layout.
    expected[0, 52] = 1.  # Small joker.
    expected[0, 54 + 28] = 2.  # Opponent 2: two C4 cards.
    expected[0, 54 + 53] = 1.  # Big joker.
    expected[0, 108 + 51] = 1.  # Opponent 3: DA.
    expected[0, 108 + 3] = 1.  # S5.
    expected[0, 162:] = torch.tensor([2., 3., 4.])
    torch.testing.assert_close(features, expected)
