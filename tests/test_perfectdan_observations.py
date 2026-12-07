"""Regressions for PerfectDan's public-state and history features."""

import collections

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from guandan_rlcard.baselines.perfectdan.models import OptimizedGuandanStateEncoder, PERFECTDAN_STATE_DIM_
from guandan_rlcard.baselines.perfectdan.ppo_agent import PPOGuandanAgent


@pytest.fixture
def encoder():
    return OptimizedGuandanStateEncoder(state_dim=PERFECTDAN_STATE_DIM_, device='cpu')


def test_history_encoding_is_repeatable_and_preserves_rng(encoder):
    history = [
        {'0': ['S3'], '1': ['H4', 'H4'], '2': [], '3': ['BJ']},
        {'0': [], '1': ['D5'], '2': ['C6'], '3': []},
    ]
    rng_before = torch.get_rng_state().clone()

    first = encoder._process_history_with_lstm(history)
    second = encoder._process_history_with_lstm(history)

    assert first.shape == (128,)
    assert torch.count_nonzero(first) > 0
    assert torch.equal(first, second)
    assert torch.equal(torch.get_rng_state(), rng_before)


def test_history_reuses_the_existing_lstm_with_sixty_input_features(encoder):
    original = encoder.history_lstm
    calls = []
    handle = original.register_forward_pre_hook(lambda module, args: calls.append(args[0].shape))
    try:
        result = encoder._process_history_with_lstm([
            {'0': ['S3'], '1': ['H4'], '2': [], '3': []},
            {'0': [], '1': ['C5'], '2': ['D6'], '3': []},
        ])
    finally:
        handle.remove()
    assert encoder.history_lstm is original
    assert calls == [torch.Size([1, 8, 60])]
    assert result.shape == (128,)


def test_history_encoding_is_shared_by_independently_created_encoders(encoder):
    other = OptimizedGuandanStateEncoder(state_dim=PERFECTDAN_STATE_DIM_, device='cpu')
    history = [{0: ['S3'], 1: ['H4'], 2: ['C5'], 3: ['D6']}]

    assert torch.equal(
        encoder._process_history_with_lstm(history),
        other._process_history_with_lstm(history),
    )


@pytest.mark.parametrize('player_id', [0, '0', np.int64(0)])
def test_raw_trick_actions_match_canonical_player_card_lists(encoder, player_id):
    raw_trick = [
        (player_id, ['Single', '3', ['S3']]),
        (1, ['PASS', 'PASS', 'PASS']),
        (2, ['Pair', '4', ['C4', 'H4']]),
    ]
    canonical = [{'0': ['S3'], '1': [], '2': ['C4', 'H4'], '3': []}]
    int_keys = [{0: ['S3'], 1: [], 2: ['C4', 'H4'], 3: []}]

    expected = encoder._process_history_with_lstm(canonical)

    assert torch.equal(encoder._process_history_with_lstm(raw_trick), expected)
    assert torch.equal(encoder._process_history_with_lstm([raw_trick]), expected)
    assert torch.equal(encoder._process_history_with_lstm(int_keys), expected)


def test_history_keeps_only_the_five_most_recent_tricks(encoder):
    history = [{0: [f'S{rank}']} for rank in range(2, 9)]

    assert torch.equal(
        encoder._process_history_with_lstm(history),
        encoder._process_history_with_lstm(history[-5:]),
    )
    assert torch.equal(encoder._process_history_with_lstm([]), torch.zeros(128))


def test_jokers_use_the_compressed_slots_in_hand_unknown_and_played_cards(encoder):
    assert encoder._parse_card('SB') == encoder._parse_card('BJ') == (0, 13)
    assert encoder._parse_card('HR') == encoder._parse_card('RJ') == (0, 14)
    assert [encoder._parse_card(card) for card in ['S3', 'H4', 'C5', 'D6']] == [
        (1, 1), (0, 2), (2, 3), (3, 4),
    ]
    hand = encoder._encode_hand_cards(['SB', 'BJ', 'HR', 'RJ'])
    assert hand[52:].tolist() == [2.0, 2.0]
    assert hand.sum().item() == 4.0

    state = {
        'handCards': ['SB', 'HR'],
        'played_cards': {0: [], 1: ['BJ'], 2: ['RJ'], 3: []},
    }
    unknown = encoder._encode_unknown_cards(state)
    played = encoder._encode_players_played_cards(state)

    assert unknown[52:].tolist() == [0.0, 0.0]
    assert played[1][52:].tolist() == [1.0, 0.0]
    assert played[2][52:].tolist() == [0.0, 1.0]


def test_parsed_table_state_populates_previously_missing_feature_blocks(encoder):
    single = ['Single', '3', ['S3']]
    pass_action = ['PASS', 'PASS', 'PASS']
    raw_state = {
        'self': 0,
        'current_hand': ['S6', 'H6', 'BJ'],
        'actions': [['Pair', '6', ['S6', 'H6']]],
        'rank_list': [0, 0],
        'play_team': 0,
        'num_cards_left': [24, 25, 27, 27],
        'played_cards': {0: ['S3', 'C4', 'H4'], 1: ['C5', 'D5'], 2: [], 3: []},
        'trace': [
            [0, single], [1, pass_action], [2, pass_action], [3, pass_action],
            [0, ['Pair', '4', ['C4', 'H4']]],
            [1, ['Pair', '5', ['C5', 'D5']]],
        ],
        'min_steps_estimation': {0: 2, 1: 4, 2: 5, 3: 6},
    }
    # parse() needs only the seat id, so this regression avoids allocating the
    # policy/value networks or requiring a checkpoint.
    agent = PPOGuandanAgent.__new__(PPOGuandanAgent)
    agent.player_id = 0
    parsed = agent.parse(raw_state)
    rng_before = torch.get_rng_state().clone()

    encoded = encoder.encode_state(parsed)

    assert encoded.shape == (1, PERFECTDAN_STATE_DIM_)
    assert torch.count_nonzero(encoded[0, 108:324]) > 0  # All players' played cards.
    assert torch.count_nonzero(encoded[0, 324:544]) > 0  # Actual most recent actions.
    assert torch.count_nonzero(encoded[0, 545:673]) > 0  # Completed trick history.
    assert parsed['num_cards_left'] == {0: 24, 1: 25, 2: 27, 3: 27}
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert torch.equal(encoder.encode_state(parsed), encoded)


def test_level_card_changes_encoding_without_changing_width_or_other_blocks(encoder):
    history = [{'0': ['S3'], '1': [], '2': ['C4'], '3': []}]
    common = {
        'curPos': 0, 'handCards': ['H3', 'S7'], 'played_cards': {},
        'last_trick_plays': history,
    }

    level_three = encoder.encode_state(dict(common, curRank='3'))
    level_seven = encoder.encode_state(dict(common, curRank='7'))

    assert level_three.shape == level_seven.shape == (1, PERFECTDAN_STATE_DIM_)
    torch.testing.assert_close(level_three[:, :545], level_seven[:, :545])
    expected_three = torch.zeros(13)
    expected_three[1] = 1.
    expected_seven = torch.zeros(13)
    expected_seven[5] = 1.
    torch.testing.assert_close(level_three[0, 545:558], expected_three)
    torch.testing.assert_close(level_seven[0, 545:558], expected_seven)
    torch.testing.assert_close(level_three[0, 558:], level_seven[0, 558:])
    torch.testing.assert_close(level_three[0, 558:], encoder._process_history_with_lstm(history)[:115])


def test_fixed_action_ids_cover_pass_patterns_ranks_and_bomb_lengths():
    agent = PPOGuandanAgent.__new__(PPOGuandanAgent)
    ranks = list('23456789TJQKA') + ['B', 'R']
    patterns = ['Single', 'Pair', 'Trips', 'ThreeWithTwo', 'ThreePair',
                'TwoTrips', 'Straight', 'StraightFlush']
    _, mapping = agent.abstract_action_space([['PASS', 'PASS', 'PASS']])
    assert mapping == {0: [0]}
    for pattern_index, pattern in enumerate(patterns):
        for rank_index, rank in enumerate(ranks):
            action = [pattern, rank, ['S3']]
            _, mapping = agent.abstract_action_space([action])
            assert mapping == {1 + pattern_index * 15 + rank_index: [0]}
    for length in range(4, 11):
        for rank_index, rank in enumerate(ranks):
            _, mapping = agent.abstract_action_space([['Bomb', rank, ['S3'] * length]])
            expected = 121 + 15 * (length - 4) + rank_index
            assert mapping == {expected: [0]}
            assert 0 <= expected < 336


class FixedPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('scores', torch.zeros((1, 336)))

    def forward(self, state, history, hidden):
        return self.scores, None


class ZeroValue(torch.nn.Module):
    def forward(self, state, history, perfect_info, hidden):
        return torch.zeros((1, 1)), None


def action_agent(encoder):
    agent = PPOGuandanAgent.__new__(PPOGuandanAgent)
    agent.player_id = 0
    agent.state_dim = PERFECTDAN_STATE_DIM_
    agent.abstract_action_dim = 336
    agent.device = 'cpu'
    agent.train_mode = False
    agent.preserve_rnn_state = True
    agent.policy_hidden_state = None
    agent.value_hidden_state = None
    agent.history_buffer = collections.deque(maxlen=40)
    agent.state_encoder = encoder
    agent.policy_network = FixedPolicy()
    agent.value_network = ZeroValue()
    return agent


def bomb_choice_state(actions):
    return {
        'current_hand': ['SA', 'SA', 'HA', 'CA', 'DA'],
        'actions': actions, 'num_cards_left': [5, 1, 1, 1],
        'rank_list': [0, 0], 'play_team': 0,
    }


def test_action_order_does_not_change_fixed_ids_probabilities_or_selected_action(encoder):
    agent = action_agent(encoder)
    bomb_four = ['Bomb', 'A', ['SA', 'HA', 'CA', 'DA']]
    bomb_five = ['Bomb', 'A', ['SA', 'SA', 'HA', 'CA', 'DA']]
    actions = [['PASS', 'PASS', 'PASS'], ['Single', 'A', ['SA']], bomb_four, bomb_five]
    reordered = [bomb_five, actions[1], actions[0], bomb_four]
    agent.policy_network.scores[0, 148] = 4.
    first_state = bomb_choice_state(actions)
    second_state = bomb_choice_state(reordered)
    _, first_mapping = agent.abstract_action_space(actions)
    _, second_mapping = agent.abstract_action_space(reordered)

    first_logits = agent._training_policy_logits(agent.policy_network.scores, first_state)
    second_logits = agent._training_policy_logits(agent.policy_network.scores, second_state)
    first_action, first_info = agent.select_action(agent.parse(first_state), evaluation=True)
    second_action, second_info = agent.select_action(agent.parse(second_state), evaluation=True)

    assert set(first_mapping) == set(second_mapping) == {0, 13, 133, 148}
    torch.testing.assert_close(torch.softmax(first_logits, 1), torch.softmax(second_logits, 1))
    assert first_action == second_action == bomb_five
    assert first_info['abstract_action_idx'] == second_info['abstract_action_idx'] == 148
    assert first_info['log_prob'] == pytest.approx(second_info['log_prob'])
    assert first_info['action_mask'][0, 133] == first_info['action_mask'][0, 148] == 1
    assert torch.count_nonzero(first_info['action_mask'][0, 226:]) == 0


@pytest.mark.parametrize('length,action_id', [(4, 133), (5, 148)])
def test_four_and_five_card_bombs_can_be_selected_independently(encoder, length, action_id):
    agent = action_agent(encoder)
    bomb_four = ['Bomb', 'A', ['SA', 'HA', 'CA', 'DA']]
    bomb_five = ['Bomb', 'A', ['SA', 'SA', 'HA', 'CA', 'DA']]
    agent.policy_network.scores[0, action_id] = 5.

    action, info = agent.select_action(agent.parse(bomb_choice_state([
        ['PASS', 'PASS', 'PASS'], bomb_four, bomb_five,
    ])), evaluation=True)

    assert action[0] == 'Bomb'
    assert len(action[2]) == length
    assert info['abstract_action_idx'] == action_id
