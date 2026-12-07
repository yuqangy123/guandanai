"""Regression tests for the PerfectDan actor/learner training pipeline."""

import argparse
import builtins
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from guandan_rlcard.baselines.perfectdan import arguments, ppo_agent, train
from guandan_rlcard.baselines.perfectdan.models import PERFECTDAN_STATE_DIM_
from guandan_rlcard.baselines.perfectdan.shared_experience import SharedExperiencePool


class TinyPolicy(torch.nn.Module):
    """Use the production recurrent call contract without its large networks."""

    def __init__(self, state_dim, abstract_action_dim, **kwargs):
        super().__init__()
        self.output = torch.nn.Linear(state_dim * 2, abstract_action_dim)

    def forward(self, state, history, hidden, action_features=None):
        assert history.ndim == 3
        return self.output(torch.cat((state, history[:, -1, :]), dim=1)), hidden


class TinyValue(torch.nn.Module):
    def __init__(self, state_dim, perfect_info_dim, **kwargs):
        super().__init__()
        self.perfect_info_dim = perfect_info_dim
        self.output = torch.nn.Linear(state_dim * 2 + perfect_info_dim, 1)

    def forward(self, state, history, perfect_info, hidden):
        assert history.ndim == 3
        if perfect_info is None:
            perfect_info = state.new_zeros((state.shape[0], self.perfect_info_dim))
        return self.output(torch.cat((state, history[:, -1, :], perfect_info), dim=1)), hidden


@pytest.fixture
def tiny_networks(monkeypatch):
    for module in (ppo_agent, train):
        monkeypatch.setattr(module, 'GuandanLSTMPolicyNetwork', TinyPolicy)
        monkeypatch.setattr(module, 'GuandanValueNetwork', TinyValue)


@pytest.fixture
def experience_pool_factory():
    pools = []

    def create(max_messages=4):
        pool = SharedExperiencePool(max_messages=max_messages, memory_bytes=1024 * 1024)
        pools.append(pool)
        return pool

    yield create
    for pool in reversed(pools):
        pool.close()
        pool.unlink()


def test_main_accepts_documented_training_arguments(monkeypatch, tmp_path):
    captured = {}

    class TrainingSystem:
        def __init__(self, config):
            captured.update(config)

        def run(self):
            captured['ran'] = True

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, 'SimpleTrainingSystem', TrainingSystem)
    monkeypatch.setattr(train.mp, 'set_start_method', lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, 'argv', [
        'train.py', '--training-device', 'cpu', '--num-actors', '2',
        '--batch-size', '512', '--total-steps', '10',
        '--save-interval', '1000', '--log-interval', '30', '--eval-games', '20',
    ])

    train.main()

    assert captured['ran'] is True
    assert captured['training_device'] == 'cpu'
    assert captured['num_actors'] == 2
    assert captured['batch_size'] == 512
    assert captured['total_steps'] == 10
    assert captured['eval_games'] == 20


def test_evaluation_games_defaults_to_five_and_rejects_zero():
    assert train.parse_args([]).eval_games == 5
    with pytest.raises(SystemExit) as error:
        train.parse_args(['--eval-games', '0'])
    assert error.value.code == 2


def test_training_system_bootstraps_shared_models_and_config(
        monkeypatch, tmp_path, tiny_networks):
    monkeypatch.chdir(tmp_path)
    system = train.SimpleTrainingSystem({
        'training_device': 'cpu', 'actor_device': 'cpu',
        'num_actors': 1, 'batch_size': 2, 'seed': 13,
    })

    shared = tmp_path / 'shared_data'
    assert (shared / 'experience').is_dir()
    config = json.loads((shared / 'config.json').read_text(encoding='utf-8'))
    assert config['batch_size'] == 2
    assert config['seed'] == 13
    assert (shared / 'models' / 'version.txt').read_text().strip() == '0'
    checkpoint = torch.load(shared / 'models' / 'models_v0.pt', weights_only=True)
    assert set(checkpoint) == {
        f'{kind}_player{seat}' for kind in ('policy', 'value') for seat in range(4)
    }
    assert system.learner_device_str == 'cpu'


def test_actors_can_share_the_learner_gpu(monkeypatch, tmp_path, tiny_networks):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train.torch.cuda, 'is_available', lambda: True)
    system = train.SimpleTrainingSystem({'training_device': '0', 'actor_device': '0'})

    assert system.learner_device_str == 'cuda:0'
    assert system.actor_gpu_ids == [0]


def test_agent_checkpoint_round_trip_restores_weights_and_optimizers(
        tmp_path, tiny_networks):
    kwargs = {
        'state_dim': 3, 'abstract_action_dim': 4, 'perfect_info_dim': 1,
        'device': 'cpu', 'use_lr_scheduler': False,
    }
    source = ppo_agent.PPOGuandanAgent(0, np.random.RandomState(1), lr=0.02, **kwargs)
    for network, optimizer in (
            (source.policy_network, source.policy_optimizer),
            (source.value_network, source.value_optimizer)):
        optimizer.zero_grad()
        sum(parameter.square().sum() for parameter in network.parameters()).backward()
        optimizer.step()
    path = tmp_path / 'agent.pt'
    source.save_model(path)
    checkpoint = torch.load(path, weights_only=True)
    assert set(checkpoint) == {
        'policy_network_state_dict', 'value_network_state_dict',
        'policy_optimizer_state_dict', 'value_optimizer_state_dict',
    }

    restored = ppo_agent.PPOGuandanAgent(0, np.random.RandomState(2), lr=0.1, **kwargs)
    restored.load_model(path)

    for kind in ('policy', 'value'):
        torch.testing.assert_close(
            getattr(restored, f'{kind}_network').state_dict(),
            checkpoint[f'{kind}_network_state_dict'])
        torch.testing.assert_close(
            getattr(restored, f'{kind}_optimizer').state_dict(),
            checkpoint[f'{kind}_optimizer_state_dict'])

    checkpoint['policy_network_state_dict']['output.weight'] = torch.zeros((5, 6))
    torch.save(checkpoint, path)
    with pytest.raises(RuntimeError, match='size mismatch'):
        restored.load_model(path)


@pytest.mark.parametrize('layout', ['single_agent', 'four_seat'])
def test_evaluation_loads_checkpoint_without_metadata(tmp_path, tiny_networks, layout):
    from guandan_rlcard.baselines.perfectdan import evaluate_guandan_ppo as evaluation

    checkpoint = {}
    for seat in range(4):
        for kind, network in (
                ('policy', TinyPolicy(PERFECTDAN_STATE_DIM_, 336)), ('value', TinyValue(PERFECTDAN_STATE_DIM_, 165))):
            state = network.state_dict()
            for tensor in state.values():
                tensor.fill_(seat + (1. if kind == 'policy' else 5.))
            checkpoint[f'{kind}_player{seat}'] = state
    if layout == 'single_agent':
        checkpoint = {
            f'{kind}_network_state_dict': checkpoint[f'{kind}_player0']
            for kind in ('policy', 'value')
        }
    path = tmp_path / 'evaluation.pt'
    torch.save(checkpoint, path)

    agents = evaluation.load_ppo_agents(str(path), 'cpu')

    assert len(agents) == 4
    for seat, agent in enumerate(agents):
        assert agent.train_mode is False
        for kind in ('policy', 'value'):
            network = getattr(agent, f'{kind}_network')
            assert network.training is False
            key = (f'{kind}_network_state_dict' if layout == 'single_agent'
                   else f'{kind}_player{seat}')
            torch.testing.assert_close(network.state_dict(), checkpoint[key])


def test_worker_memory_round_trip_preserves_recurrent_rollout(
        monkeypatch, tmp_path, experience_pool_factory):
    pool = experience_pool_factory()
    original = ppo_agent.PPOMemory(batch_size=2, max_size=8)
    for index in range(2):
        hidden = (torch.full((2, 1, 5), float(index)),
                  torch.full((2, 1, 5), float(index + 1)))
        original.store(
            state=torch.tensor([[index, index + 0.25, index + 0.5]]),
            history_state=torch.arange(6, dtype=torch.float32).reshape(1, 2, 3) + index,
            action=index, log_prob=-0.7, val=0.2, reward=index + 1,
            done=index == 1, action_mask=torch.tensor([[1., 1., 0., 0.]]),
            perfect_info=torch.tensor([[float(index)]]),
            action_features=[torch.tensor([1., 2.]), torch.tensor([3., 4.])],
            initial_policy_hidden=hidden, initial_value_hidden=hidden,
            raw_state={'sample': index},
        )

    worker = train.StandaloneWorker.__new__(train.StandaloneWorker)
    worker.worker_id = 7
    worker.experience_pool = pool
    worker.experience_batch_id = 0
    worker.config = {}
    worker.logger = logging.getLogger('test-perfectdan-worker')
    monkeypatch.setattr(torch, 'save', lambda *args, **kwargs: pytest.fail(
        'Experience transfer must not serialize to a file'))
    worker.save_experiences(2, original)
    assert pool.qsize() == 1

    restored = ppo_agent.PPOMemory(batch_size=2, max_size=8)
    learner = train.StandaloneLearner.__new__(train.StandaloneLearner)
    learner.experience_pool = pool
    learner.config = {}
    learner.device = 'cpu'
    learner.agents = {2: SimpleNamespace(memory=restored)}
    learner.stats = {'samples_processed': 0, 'updates': 0}
    learner.logger = logging.getLogger('test-perfectdan-learner')

    assert learner.collect_and_process_experiences() == 2
    assert learner.stats['samples_processed'] == 2
    assert pool.qsize() == 0
    assert not list(tmp_path.iterdir())
    assert len(restored) == 2
    np.testing.assert_allclose(restored.states[:2], original.states[:2])
    np.testing.assert_allclose(restored.action_masks[:2], original.action_masks[:2])
    np.testing.assert_allclose(restored.perfect_info[:2], original.perfect_info[:2])
    assert restored.raw_states[:2] == original.raw_states[:2]
    for index in range(2):
        np.testing.assert_allclose(restored.history_states_data[index],
                                   original.history_states_data[index])
        np.testing.assert_allclose(restored.initial_policy_hidden_data[index],
                                   original.initial_policy_hidden_data[index])
        np.testing.assert_allclose(restored.initial_value_hidden_data[index],
                                   original.initial_value_hidden_data[index])
        np.testing.assert_allclose(restored.action_features_data[index],
                                   original.action_features_data[index])


def test_learner_uses_its_agents_models_and_requested_cpu(
        monkeypatch, tmp_path, tiny_networks):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.chdir(tmp_path)
    config = {
        'training_device': 'cpu', 'batch_size': 2, 'ppo_epochs': 1,
        'use_lr_scheduler': False,
    }
    train.SimpleTrainingSystem(config)
    shared = tmp_path / 'shared_data'
    learner = train.StandaloneLearner(
        0, str(shared / 'models'), str(shared / 'experience'), config)

    assert learner.device == 'cpu'
    assert set(learner.agents) == set(range(4))
    for seat, agent in learner.agents.items():
        assert learner.policy_networks[seat] is agent.policy_network
        assert learner.value_networks[seat] is agent.value_network
        assert learner.memories[seat] is agent.memory
        assert agent.memory.batch_size == 2
        assert agent.steps_per_update == 2
        assert agent.n_epochs == 1


def test_learner_defaults_to_fixed_configured_learning_rate(
        monkeypatch, tmp_path, tiny_networks):
    monkeypatch.chdir(tmp_path)
    config = {
        'training_device': 'cpu', 'batch_size': 2, 'ppo_epochs': 1,
        'learning_rate': 3e-4,
    }
    train.SimpleTrainingSystem(config)
    shared = tmp_path / 'shared_data'
    learner = train.StandaloneLearner(
        0, str(shared / 'models'), str(shared / 'experience'), config)
    for agent in learner.agents.values():
        assert agent.use_lr_scheduler is False
        for optimizer in (agent.policy_optimizer, agent.value_optimizer):
            assert all(group['lr'] == pytest.approx(3e-4) for group in optimizer.param_groups)

    agent = learner.agents[0]
    for action, reward in ((0, 1.), (1, -1.)):
        state = torch.zeros((1, PERFECTDAN_STATE_DIM_))
        state[0, action] = 1.
        history = state.unsqueeze(1)
        mask = torch.zeros((1, 336))
        mask[0, :2] = 1.
        perfect_info = torch.zeros((1, 165))
        with torch.no_grad():
            logits, _ = agent.policy_network(state, history, None)
            distribution = torch.distributions.Categorical(logits=logits.masked_fill(mask == 0, -1e9))
            value, _ = agent.value_network(state, history, perfect_info, None)
        agent.memory.store(
            state=state, history_state=history, action=action,
            log_prob=distribution.log_prob(torch.tensor(action)).item(), val=value.item(),
            reward=reward, done=True, action_mask=mask, perfect_info=perfect_info,
        )

    result = agent.update_policy()

    assert result is not None
    assert all(np.isfinite(result[key]) for key in ('policy_loss', 'value_loss', 'entropy'))
    for optimizer in (agent.policy_optimizer, agent.value_optimizer):
        assert all(group['lr'] == pytest.approx(3e-4) for group in optimizer.param_groups)


def small_agent_with_rollout():
    torch.manual_seed(23)
    agent = ppo_agent.PPOGuandanAgent(
        0, np.random.RandomState(23), state_dim=3, action_dim=2,
        abstract_action_dim=4, perfect_info_dim=1, device='cpu',
        use_lr_scheduler=False,
    )
    agent.memory = ppo_agent.PPOMemory(batch_size=2, max_size=8)
    agent.n_epochs = 1
    # Removing entropy isolates policy gradients. A [B,1] versus [B]
    # broadcasting error cancels these normalized, opposite advantages.
    agent.entropy_coef = 0.0
    for index, reward in enumerate((1., -1.)):
        state = torch.tensor([[1. - index, float(index), 0.25]])
        history = state.unsqueeze(1).repeat(1, 2, 1)
        mask = torch.tensor([[1., 1., 0., 0.]])
        perfect_info = torch.zeros((1, 1))
        with torch.no_grad():
            logits, _ = agent.policy_network(state, history, None)
            distribution = torch.distributions.Categorical(
                logits=logits.masked_fill(mask == 0, -1e9))
            value, _ = agent.value_network(state, history, perfect_info, None)
        agent.memory.store(
            state=state, history_state=history, action=index,
            log_prob=distribution.log_prob(torch.tensor(index)).item(),
            val=value.item(), reward=reward, done=True,
            action_mask=mask, perfect_info=perfect_info,
        )
    return agent


def test_ppo_update_changes_policy_and_value_parameters(tiny_networks):
    agent = small_agent_with_rollout()

    policy_before = [parameter.detach().clone() for parameter in agent.policy_network.parameters()]
    value_before = [parameter.detach().clone() for parameter in agent.value_network.parameters()]
    result = agent.update_policy()

    assert result is not None
    assert all(np.isfinite(result[key]) for key in ('policy_loss', 'value_loss', 'entropy'))
    assert any(not torch.equal(before, after) for before, after in
               zip(policy_before, agent.policy_network.parameters()))
    assert any(not torch.equal(before, after) for before, after in
               zip(value_before, agent.value_network.parameters()))
    assert len(agent.memory) == 0


def test_ppo_stop_before_first_minibatch_leaves_weights_unchanged(tiny_networks):
    agent = small_agent_with_rollout()
    agent.n_epochs = 10
    agent.should_stop = lambda: True
    before = [parameter.detach().clone() for network in
              (agent.policy_network, agent.value_network) for parameter in network.parameters()]

    assert agent.update_policy() is None

    after = [parameter for network in (agent.policy_network, agent.value_network)
             for parameter in network.parameters()]
    assert all(torch.equal(old, new) for old, new in zip(before, after))
    assert len(agent.memory) == 0


def test_ppo_stop_after_first_minibatch_keeps_completed_gradients(tiny_networks):
    agent = small_agent_with_rollout()
    agent.n_epochs = 10
    checks = []

    def stop_after_one_minibatch():
        checks.append(True)
        return len(checks) > 1

    agent.should_stop = stop_after_one_minibatch
    before = [parameter.detach().clone() for parameter in agent.policy_network.parameters()]

    result = agent.update_policy()

    assert len(checks) == 2
    assert result is not None
    assert all(np.isfinite(result[key]) for key in ('policy_loss', 'value_loss', 'entropy'))
    assert any(not torch.equal(old, new) for old, new in
               zip(before, agent.policy_network.parameters()))
    assert len(agent.memory) == 0


def test_advantages_stop_at_each_terminal_transition():
    memory = ppo_agent.PPOMemory(batch_size=2, max_size=8, gamma=0.9, gae_lambda=0.95)
    for reward, terminal in ((1., True), (100., False), (2., True)):
        memory.store(state=torch.zeros((1, 3)), history_state=None, action=0,
                     log_prob=0., val=0., reward=reward, done=terminal)

    memory.compute_advantages_and_returns()

    np.testing.assert_allclose(memory.returns, [1., 101.71, 2.], rtol=1e-6)


def test_learner_only_counts_and_publishes_successful_policy_updates():
    learner = train.StandaloneLearner.__new__(train.StandaloneLearner)
    learner.config = {'total_steps': 1, 'save_interval': 1}
    learner.logger = logging.getLogger('test-perfectdan-updates')
    learner.stats = {
        'updates': 0, 'policy_losses': [], 'value_losses': [], 'entropies': [],
    }
    agent = SimpleNamespace(
        memory=[0], steps_per_update=2,
        set_training_phase=lambda *args: None,
        update_policy=lambda: None,
    )
    learner.agents = {0: agent}
    published_versions = []
    learner.save_models = lambda: published_versions.append(learner.stats['updates'])
    learner.publish_progress = lambda: None

    assert learner.update_all_policies() is False
    agent.memory.append(1)
    assert learner.update_all_policies() is False
    assert learner.stats['updates'] == 0
    assert published_versions == []

    agent.update_policy = lambda: {'policy_loss': 0.2, 'value_loss': 0.3, 'entropy': 0.4}
    assert learner.update_all_policies() is True
    assert learner.stats['updates'] == 1
    assert published_versions == [1]
    assert learner.update_all_policies() is False
    assert published_versions == [1]


def test_monitor_accepts_finished_learner_after_target_is_published(
        monkeypatch, tmp_path, tiny_networks):
    monkeypatch.chdir(tmp_path)
    system = train.SimpleTrainingSystem({'training_device': 'cpu', 'total_steps': 1})
    models = tmp_path / 'shared_data' / 'models'
    (models / 'version.txt').write_text('1')
    (models / 'models_v1.pt').write_bytes(b'finished-checkpoint')
    joined = []
    finished_process = SimpleNamespace(
        is_alive=lambda: False,
        join=lambda **kwargs: joined.append(True),
    )
    system.processes = [finished_process]
    monkeypatch.setattr(system, 'start_workers', lambda: None)
    monkeypatch.setattr(system, 'start_learner', lambda: None)

    system.run()

    assert system.stop_event.is_set()
    assert joined
    assert (tmp_path / 'checkpoints' / 'final_checkpoint.pt').read_bytes() == b'finished-checkpoint'


def test_stop_at_parses_an_explicit_timezone():
    # 08:00 China time is midnight UTC, regardless of the host's timezone.
    expected = 1796342400.0
    assert arguments.parse_stop_at('2026-12-04T08:00:00+08:00') == expected
    assert arguments.parse_stop_at('2026-12-04T00:00:00+00:00') == expected


@pytest.mark.parametrize('value', [
    '', 'tomorrow', '2026-12-04', '2026-12-04T08:00:00',
])
def test_stop_at_rejects_invalid_or_ambiguous_timestamps(value):
    with pytest.raises((ValueError, argparse.ArgumentTypeError)):
        arguments.parse_stop_at(value)


def test_main_passes_overnight_resource_and_deadline_options(monkeypatch, tmp_path):
    captured = {}

    class TrainingSystem:
        def __init__(self, config):
            captured.update(config)

        def run(self):
            captured['ran'] = True

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train.time, 'time', lambda: 1796256000.)
    monkeypatch.setattr(train, 'SimpleTrainingSystem', TrainingSystem)
    monkeypatch.setattr(train.mp, 'set_start_method', lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, 'argv', [
        'train.py', '--training-device', 'cpu', '--stop-at',
        '2026-12-04T08:00:00+08:00', '--max-experience-files', '16',
        '--learner-threads', '4', '--archive-experience',
        '--keep-model-versions', '5',
    ])

    train.main()

    assert captured['ran'] is True
    assert captured['stop_at'] == 1796342400.0
    assert captured['max_experience_files'] == 16
    assert captured['learner_threads'] == 4
    assert captured['archive_experience'] is True
    assert captured['keep_model_versions'] == 5


def test_deadline_waits_for_learner_publication_before_final_checkpoint(
        monkeypatch, tmp_path, tiny_networks):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train.time, 'time', lambda: 2000.)
    system = train.SimpleTrainingSystem({
        'training_device': 'cpu', 'total_steps': 1000, 'stop_at': 1999.,
    })
    models = tmp_path / 'shared_data' / 'models'
    state = {'alive': True, 'joined': False}

    def finish_update(**kwargs):
        assert system.stop_event.is_set()
        (models / 'models_v1.pt').write_bytes(b'last-in-flight-update')
        (models / 'version.txt').write_text('1')
        state.update(alive=False, joined=True)

    def unexpected_termination():
        pytest.fail('The learner must publish its in-flight update before termination')

    learner_process = SimpleNamespace(
        is_alive=lambda: state['alive'], join=finish_update,
        terminate=unexpected_termination,
    )
    system.processes = [learner_process]
    system.learner_process = learner_process
    monkeypatch.setattr(system, 'start_workers', lambda: None)
    monkeypatch.setattr(system, 'start_learner', lambda: None)
    monkeypatch.setattr(train.time, 'sleep', lambda _: pytest.fail('Deadline was ignored'))

    system.run()

    assert system.stop_event.is_set()
    assert state['joined']
    assert (tmp_path / 'checkpoints' / 'final_checkpoint.pt').read_bytes() == b'last-in-flight-update'


def test_stop_during_in_flight_update_still_publishes_finished_parameters():
    stop_event = threading.Event()
    learner = train.StandaloneLearner.__new__(train.StandaloneLearner)
    learner.config = {'total_steps': 1000, 'save_interval': 20}
    learner.current_version = 0
    learner.stop_event = stop_event
    learner.logger = logging.getLogger('test-perfectdan-graceful-update')
    learner.stats = {
        'updates': 0, 'policy_losses': [], 'value_losses': [], 'entropies': [],
    }
    calls = []

    def finish_current_update():
        calls.append('updated')
        stop_event.set()
        return {'policy_loss': 0.2, 'value_loss': 0.3, 'entropy': 0.4}

    learner.agents = {0: SimpleNamespace(
        memory=[0, 1], steps_per_update=2,
        set_training_phase=lambda *args: None,
        update_policy=finish_current_update,
    )}
    def save_finished_update():
        learner.current_version = learner.stats['updates']
        calls.append(('saved', learner.current_version))

    learner.save_models = save_finished_update
    learner.publish_progress = lambda: None
    learner.collect_and_process_experiences = lambda: pytest.fail(
        'A stopped learner must not collect another batch')

    assert learner.update_all_policies() is True
    learner.run()

    assert learner.stats['updates'] == 1
    assert calls == ['updated', ('saved', 1)]


def test_stop_during_collection_releases_taken_slot_and_keeps_other_batches(
        monkeypatch, experience_pool_factory):
    pool = experience_pool_factory()
    original = ppo_agent.PPOMemory(batch_size=2, max_size=8)
    for action in (0, 1):
        original.store(
            state=torch.zeros((1, 3)), history_state=torch.zeros((1, 1, 3)),
            action=action, log_prob=0., val=0., reward=1., done=True,
        )
    worker = train.StandaloneWorker.__new__(train.StandaloneWorker)
    worker.worker_id = 7
    worker.experience_pool = pool
    worker.experience_batch_id = 0
    worker.config = {}
    worker.logger = logging.getLogger('test-perfectdan-stop-collection')
    worker.save_experiences(0, original)
    worker.save_experiences(0, original)
    assert pool.qsize() == 2

    stop_event = threading.Event()
    memory = ppo_agent.PPOMemory(batch_size=2, max_size=8)
    original_store = memory.store

    def store_and_request_stop(**kwargs):
        original_store(**kwargs)
        stop_event.set()

    monkeypatch.setattr(memory, 'store', store_and_request_stop)
    learner = train.StandaloneLearner.__new__(train.StandaloneLearner)
    learner.experience_pool = pool
    learner.config = {}
    learner.device = 'cpu'
    learner.stop_event = stop_event
    learner.agents = {0: SimpleNamespace(memory=memory)}
    learner.stats = {'samples_processed': 0, 'updates': 0}
    learner.logger = logging.getLogger('test-perfectdan-stop-collection')

    assert learner.collect_and_process_experiences() <= 1

    assert pool.qsize() == 1
    np.testing.assert_array_equal(pool.get(timeout=1)['actions'], [0, 1])
    assert pool.qsize() == 0


@pytest.mark.parametrize('stop_while_waiting', [False, True])
def test_actor_queue_limit_waits_for_space_or_shared_stop(
        monkeypatch, experience_pool_factory, stop_while_waiting):
    pool = experience_pool_factory(max_messages=1)
    memory = ppo_agent.PPOMemory(batch_size=1, max_size=2)
    memory.store(state=torch.zeros((1, 3)), history_state=None, action=0,
                 log_prob=0., val=0., reward=1., done=True)
    backlog = {'pending': 'other-actor-experience'}
    assert pool.put(backlog, timeout=0.1)
    worker = train.StandaloneWorker.__new__(train.StandaloneWorker)
    worker.worker_id = 7
    worker.experience_pool = pool
    worker.experience_batch_id = 0
    worker.config = {'max_experience_files': 1}
    worker.stop_event = threading.Event()
    worker.logger = logging.getLogger('test-perfectdan-backpressure')
    started = threading.Event()
    original_put = pool.put

    def observed_put(*args, **kwargs):
        started.set()
        return original_put(*args, **kwargs)

    monkeypatch.setattr(pool, 'put', observed_put)
    published = []
    producer = threading.Thread(target=lambda: published.append(worker.save_experiences(0, memory)))
    try:
        producer.start()
        assert started.wait(timeout=2)
        assert producer.is_alive()
        if stop_while_waiting:
            worker.stop_event.set()
        else:
            assert pool.get(timeout=1) == backlog
        producer.join(timeout=2)
        assert not producer.is_alive()
        if stop_while_waiting:
            assert published == [False]
            assert pool.get(timeout=1) == backlog
        else:
            assert published == [True]
            assert pool.get(timeout=1)['player_id'] == 0
        assert pool.qsize() == 0
    finally:
        worker.stop_event.set()
        producer.join(timeout=2)


def test_resumed_learner_uses_absolute_update_target(monkeypatch, tmp_path, tiny_networks):
    monkeypatch.chdir(tmp_path)
    config = {
        'training_device': 'cpu', 'total_steps': 11, 'batch_size': 2,
        'ppo_epochs': 1, 'use_lr_scheduler': False, 'save_interval': 1,
    }
    train.SimpleTrainingSystem(config)
    shared = tmp_path / 'shared_data'
    models = shared / 'models'
    initial_model = (models / 'models_v0.pt').read_bytes()
    (models / 'models_v10.pt').write_bytes(initial_model)
    (models / 'version.txt').write_text('10')

    train.SimpleTrainingSystem(config)
    assert (models / 'version.txt').read_text() == '10'
    learner = train.StandaloneLearner(
        0, str(models), str(shared / 'experience'), config)
    assert learner.current_version == 10
    assert learner.stats['updates'] == 10
    learner.agents[0].memory = [0, 1]
    learner.agents[0].update_policy = lambda: {
        'policy_loss': 0.2, 'value_loss': 0.3, 'entropy': 0.4,
    }

    assert learner.update_all_policies() is True

    assert learner.stats['updates'] == 11
    assert (models / 'version.txt').read_text() == '11'
    assert (models / 'models_v11.pt').exists()
    assert learner.update_all_policies() is False


def test_archive_experience_clears_old_samples_and_preserves_model_version(
        monkeypatch, tmp_path, tiny_networks):
    monkeypatch.chdir(tmp_path)
    train.SimpleTrainingSystem({'training_device': 'cpu'})
    shared = tmp_path / 'shared_data'
    models = shared / 'models'
    initial_checkpoint = (models / 'models_v0.pt').read_bytes()
    (models / 'models_v10.pt').write_bytes(initial_checkpoint)
    (models / 'version.txt').write_text('10')
    experience_name = 'exp_0_1_1000_0.pt'
    (shared / 'experience' / experience_name).write_bytes(b'previous-run-experience')

    train.SimpleTrainingSystem({'training_device': 'cpu', 'archive_experience': True})

    assert (shared / 'experience').is_dir()
    assert not list((shared / 'experience').iterdir())
    assert not (shared / 'experience' / experience_name).exists()
    assert not list(shared.glob('experience_archive_*'))
    assert (models / 'models_v0.pt').read_bytes() == initial_checkpoint
    assert (models / 'models_v10.pt').read_bytes() == initial_checkpoint
    assert (models / 'version.txt').read_text() == '10'


@pytest.mark.parametrize('redirected_target', ['models', 'outside', 'shared_root'])
def test_experience_cleanup_refuses_redirected_paths_before_deletion(
        monkeypatch, tmp_path, redirected_target):
    monkeypatch.chdir(tmp_path)
    shared = tmp_path / 'shared_data'
    experience = shared / 'experience'
    models = shared / 'models'
    outside = tmp_path / 'outside_shared_data'
    for directory in (experience, models, outside):
        directory.mkdir(parents=True, exist_ok=True)
    sample = experience / 'exp_0_0_1000_0.pt'
    sample.write_bytes(b'old-experience')
    checkpoint = models / 'models_v10.pt'
    checkpoint.write_bytes(b'preserved-checkpoint')
    unrelated = outside / 'keep.txt'
    unrelated.write_bytes(b'unrelated-data')
    realpath = os.path.realpath
    expected_experience = os.path.normcase(realpath(experience))
    expected_shared = os.path.normcase(realpath(shared))

    def redirected_realpath(path, *args, **kwargs):
        resolved = realpath(path, *args, **kwargs)
        normalized = os.path.normcase(resolved)
        if redirected_target == 'shared_root' and normalized == expected_shared:
            return str(outside)
        if redirected_target != 'shared_root' and normalized == expected_experience:
            return str(models if redirected_target == 'models' else outside)
        return resolved

    deletions = []
    monkeypatch.setattr(train.os.path, 'realpath', redirected_realpath)
    monkeypatch.setattr(shutil, 'rmtree', lambda *args, **kwargs: deletions.append(args))

    with pytest.raises(ValueError):
        train.clear_experience_directory(str(experience))

    assert deletions == []
    assert sample.read_bytes() == b'old-experience'
    assert checkpoint.read_bytes() == b'preserved-checkpoint'
    assert unrelated.read_bytes() == b'unrelated-data'


def test_load_model_conflict_leaves_pending_experiences_and_config_untouched(
        monkeypatch, tmp_path, tiny_networks):
    monkeypatch.chdir(tmp_path)
    train.SimpleTrainingSystem({'training_device': 'cpu'})
    shared = tmp_path / 'shared_data'
    sample = shared / 'experience' / 'exp_0_1_1000_0.pt'
    sample.write_bytes(b'pending-experience')
    original_config = (shared / 'config.json').read_bytes()
    original_model = (shared / 'models' / 'models_v0.pt').read_bytes()

    with pytest.raises(ValueError):
        train.SimpleTrainingSystem({
            'training_device': 'cpu', 'archive_experience': True,
            'load_model': 'different-model.pt',
        })

    assert sample.read_bytes() == b'pending-experience'
    assert (shared / 'config.json').read_bytes() == original_config
    assert (shared / 'models' / 'models_v0.pt').read_bytes() == original_model


def test_checkpoint_without_metadata_restores_weights_and_resumes_training(
        monkeypatch, tmp_path, tiny_networks):
    monkeypatch.chdir(tmp_path)
    train.SimpleTrainingSystem({'training_device': 'cpu', 'seed': 13})
    shared = tmp_path / 'shared_data'
    model_path = shared / 'models' / 'models_v0.pt'
    checkpoint = torch.load(model_path, weights_only=True)
    for seat in range(4):
        for kind, offset in (('policy', 1.), ('value', 5.)):
            for tensor in checkpoint[f'{kind}_player{seat}'].values():
                tensor.fill_(seat + offset)
    torch.save(checkpoint, model_path)
    original_checkpoint = model_path.read_bytes()
    pending = shared / 'experience' / 'exp_0_0_1000_0.pt'
    pending.write_bytes(b'old-experience-kept')
    config = {
        'training_device': 'cpu', 'seed': 99, 'batch_size': 2,
        'total_steps': 1, 'save_interval': 1, 'use_lr_scheduler': False,
    }

    train.SimpleTrainingSystem(config)
    learner = train.StandaloneLearner(
        0, str(shared / 'models'), str(shared / 'experience'), config)

    assert model_path.read_bytes() == original_checkpoint
    assert pending.read_bytes() == b'old-experience-kept'
    for seat, agent in learner.agents.items():
        for kind, network in (('policy', agent.policy_network), ('value', agent.value_network)):
            for name, tensor in network.state_dict().items():
                torch.testing.assert_close(tensor, checkpoint[f'{kind}_player{seat}'][name])

    learner.agents[0].memory = [0, 1]
    learner.agents[0].update_policy = lambda: {
        'policy_loss': 0.2, 'value_loss': 0.3, 'entropy': 0.4,
    }
    assert learner.update_all_policies() is True
    assert learner.stats['updates'] == 1
    assert (shared / 'models' / 'version.txt').read_text() == '1'
    restored = torch.load(shared / 'models' / 'models_v1.pt', weights_only=True)
    assert set(restored) == set(checkpoint)
    for key, state in checkpoint.items():
        for name, tensor in state.items():
            torch.testing.assert_close(restored[key][name], tensor)


def test_model_retention_only_removes_versions_generated_in_current_run(
        monkeypatch, tmp_path, tiny_networks):
    monkeypatch.chdir(tmp_path)
    config = {'training_device': 'cpu', 'keep_model_versions': 2}
    train.SimpleTrainingSystem(config)
    shared = tmp_path / 'shared_data'
    models = shared / 'models'
    (models / 'models_v10.pt').write_bytes((models / 'models_v0.pt').read_bytes())
    (models / 'models_v9.pt').write_bytes(b'older-user-model')
    (models / 'version.txt').write_text('10')
    learner = train.StandaloneLearner(
        0, str(models), str(shared / 'experience'), config)

    for version in (11, 12, 13):
        learner.stats['updates'] = version
        learner.save_models()

    assert not (models / 'models_v11.pt').exists()
    assert (models / 'models_v12.pt').exists()
    assert (models / 'models_v13.pt').exists()
    assert (models / 'models_v0.pt').exists()
    assert (models / 'models_v9.pt').read_bytes() == b'older-user-model'
    assert (models / 'models_v10.pt').exists()
    assert (models / 'version.txt').read_text() == '13'


def test_collection_yields_for_update_after_first_complete_batch(experience_pool_factory):
    pool = experience_pool_factory()
    memory = ppo_agent.PPOMemory(batch_size=2, max_size=8)
    for action in (0, 1):
        memory.store(state=torch.zeros((1, 3)), history_state=None, action=action,
                     log_prob=0., val=0., reward=1., done=True)
    worker = train.StandaloneWorker.__new__(train.StandaloneWorker)
    worker.worker_id = 7
    worker.experience_pool = pool
    worker.experience_batch_id = 0
    worker.config = {}
    worker.logger = logging.getLogger('test-perfectdan-shared-batches')
    for _ in range(3):
        worker.save_experiences(0, memory)
    learner = train.StandaloneLearner.__new__(train.StandaloneLearner)
    learner.experience_pool = pool
    learner.config = {}
    learner.device = 'cpu'
    learner.agents = {0: SimpleNamespace(
        memory=ppo_agent.PPOMemory(batch_size=2, max_size=8), steps_per_update=2)}
    learner.stats = {'samples_processed': 0, 'updates': 0}
    learner.logger = logging.getLogger('test-perfectdan-shared-batches')

    assert learner.collect_and_process_experiences() == 2

    assert len(learner.agents[0].memory) == 2
    assert pool.qsize() == 2


def test_worker_logging_emits_each_message_once_in_subprocess(tmp_path):
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps({'seed': 42}), encoding='utf-8')
    repo_root = Path(train.__file__).resolve().parents[3]
    script = '\n'.join([
        'import logging, sys',
        f'sys.path.insert(0, {str(repo_root)!r})',
        'from guandan_rlcard.baselines.perfectdan import train',
        'class Worker:',
        '    def __init__(self, *args, **kwargs): pass',
        '    def run(self):',
        "        logging.getLogger('Worker-99').info('PERFECTDAN_SINGLE_LOG_LINE')",
        'train.StandaloneWorker = Worker',
        f'train.run_worker_standalone(99, "models", "experience", {str(config_path)!r})',
    ])

    result = subprocess.run(
        [sys.executable, '-c', script], cwd=tmp_path, capture_output=True,
        text=True, encoding='utf-8', errors='replace', timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert (result.stdout + result.stderr).count('PERFECTDAN_SINGLE_LOG_LINE') == 1
    assert (tmp_path / 'training.log').read_text(encoding='utf-8').count(
        'PERFECTDAN_SINGLE_LOG_LINE') == 1


def use_successful_fake_updates(learner):
    """Keep real checkpoint publication while avoiding expensive PPO batches."""
    learner.agents[0].memory = [0, 1]
    learner.agents[0].update_policy = lambda: {
        'policy_loss': 0.2, 'value_loss': 0.3, 'entropy': 0.4,
    }


@pytest.fixture
def interval_learner(monkeypatch, tmp_path, tiny_networks):
    monkeypatch.chdir(tmp_path)
    config = {
        'training_device': 'cpu', 'batch_size': 2, 'ppo_epochs': 1,
        'total_steps': 1000, 'save_interval': 20, 'use_lr_scheduler': False,
    }
    train.SimpleTrainingSystem(config)
    shared = tmp_path / 'shared_data'
    models = shared / 'models'
    (models / 'models_v37.pt').write_bytes((models / 'models_v0.pt').read_bytes())
    (models / 'version.txt').write_text('37')
    learner = train.StandaloneLearner(
        0, str(models), str(shared / 'experience'), config)
    use_successful_fake_updates(learner)
    return learner


def test_save_interval_publishes_progress_without_model_io_between_boundaries(
        monkeypatch, interval_learner):
    learner = interval_learner
    models = Path(learner.models_dir)
    model_saves = []
    version_writes = []
    original_save = train.atomic_torch_save
    original_write = train.atomic_write_text

    def save_model(data, path):
        model_saves.append(Path(path).name)
        original_save(data, path)

    def write_text(path, value):
        if Path(path).name == 'version.txt':
            version_writes.append(value)
        original_write(path, value)

    monkeypatch.setattr(train, 'atomic_torch_save', save_model)
    monkeypatch.setattr(train, 'atomic_write_text', write_text)

    for update in (38, 39):
        assert learner.update_all_policies() is True
        assert learner.stats['updates'] == update
        assert learner.current_version == 37
        assert (models / 'version.txt').read_text() == '37'
        progress = json.loads((models / 'progress.json').read_text(encoding='utf-8'))
        assert progress['updates'] == update
        assert progress['model_version'] == 37
    assert model_saves == []
    assert version_writes == []
    assert not (models / 'models_v38.pt').exists()
    assert not (models / 'models_v39.pt').exists()

    assert learner.update_all_policies() is True

    assert model_saves == ['models_v40.pt']
    assert version_writes == ['40']
    assert learner.current_version == 40
    assert (models / 'version.txt').read_text() == '40'
    assert json.loads((models / 'progress.json').read_text(encoding='utf-8'))['updates'] == 40


def test_stopping_between_save_intervals_saves_latest_update(interval_learner):
    learner = interval_learner
    assert learner.update_all_policies() is True  # 38
    assert learner.update_all_policies() is True  # 39
    assert learner.current_version == 37
    learner.stop_event = threading.Event()
    learner.stop_event.set()

    learner.run()

    models = Path(learner.models_dir)
    assert learner.current_version == 39
    assert (models / 'version.txt').read_text() == '39'
    assert (models / 'models_v39.pt').exists()
    assert json.loads((models / 'progress.json').read_text(encoding='utf-8')) == {
        'updates': 39, 'model_version': 39,
    }


def test_stopping_at_save_boundary_does_not_save_same_version_twice(
        monkeypatch, interval_learner):
    learner = interval_learner
    saved_versions = []
    original_save = train.atomic_torch_save

    def record_save(data, path):
        saved_versions.append(Path(path).name)
        original_save(data, path)

    monkeypatch.setattr(train, 'atomic_torch_save', record_save)
    for _ in range(3):
        assert learner.update_all_policies() is True
    assert learner.stats['updates'] == learner.current_version == 40
    learner.stop_event = threading.Event()
    learner.stop_event.set()

    learner.run()

    assert saved_versions == ['models_v40.pt']


def test_learner_failure_saves_completed_updates_before_reraising(
        monkeypatch, interval_learner):
    learner = interval_learner
    assert learner.update_all_policies() is True  # 38

    def fail_collection():
        raise RuntimeError('experience read failed')

    monkeypatch.setattr(learner, 'collect_and_process_experiences', fail_collection)

    with pytest.raises(RuntimeError, match='experience read failed'):
        learner.run()

    models = Path(learner.models_dir)
    assert learner.current_version == 38
    assert (models / 'version.txt').read_text() == '38'
    assert (models / 'models_v38.pt').exists()


def test_target_smaller_than_save_interval_completes_and_saves_final_model(
        monkeypatch, tmp_path, tiny_networks):
    monkeypatch.chdir(tmp_path)
    config = {
        'training_device': 'cpu', 'batch_size': 2, 'total_steps': 10,
        'save_interval': 20, 'use_lr_scheduler': False,
    }
    train.SimpleTrainingSystem(config)
    shared = tmp_path / 'shared_data'
    learner = train.StandaloneLearner(
        0, str(shared / 'models'), str(shared / 'experience'), config)
    use_successful_fake_updates(learner)
    learner.collect_and_process_experiences = lambda: 2
    saved_versions = []
    original_save = train.atomic_torch_save

    def record_save(data, path):
        saved_versions.append(Path(path).name)
        original_save(data, path)

    monkeypatch.setattr(train, 'atomic_torch_save', record_save)

    learner.run()

    assert learner.stats['updates'] == learner.current_version == 10
    assert saved_versions == ['models_v10.pt']
    assert (shared / 'models' / 'version.txt').read_text() == '10'
    assert (shared / 'models' / 'models_v10.pt').exists()
    assert json.loads((shared / 'models' / 'progress.json').read_text(encoding='utf-8')) == {
        'updates': 10, 'model_version': 10,
    }


def test_monitor_uses_actual_progress_and_waits_for_final_model_before_copy(
        monkeypatch, tmp_path, tiny_networks):
    monkeypatch.chdir(tmp_path)
    system = train.SimpleTrainingSystem({
        'training_device': 'cpu', 'total_steps': 10, 'save_interval': 20,
    })
    models = tmp_path / 'shared_data' / 'models'
    (models / 'progress.json').write_text(json.dumps({
        'updates': 10, 'model_version': 0,
    }), encoding='utf-8')
    state = {'alive': True}

    def publish_final_model(**kwargs):
        assert system.stop_event.is_set()
        (models / 'models_v10.pt').write_bytes(b'final-unsaved-updates')
        (models / 'version.txt').write_text('10')
        state['alive'] = False

    learner_process = SimpleNamespace(
        is_alive=lambda: state['alive'], join=publish_final_model,
        terminate=lambda: pytest.fail('A completed learner must stop gracefully'),
    )
    system.processes = [learner_process]
    system.learner_process = learner_process
    monkeypatch.setattr(system, 'start_workers', lambda: None)
    monkeypatch.setattr(system, 'start_learner', lambda: None)
    monkeypatch.setattr(train.time, 'sleep', lambda _: pytest.fail(
        'The monitor must use actual updates instead of waiting for model version 20'))

    system.run()

    assert (tmp_path / 'checkpoints' / 'final_checkpoint.pt').read_bytes() == b'final-unsaved-updates'


def test_atomic_metadata_write_retries_transient_replace_collision(monkeypatch, tmp_path):
    path = tmp_path / 'version.txt'
    path.write_text('37')
    original_replace = os.replace
    attempts = []
    waits = []

    def sharing_collision(source, destination):
        attempts.append((source, destination))
        if len(attempts) <= 2:
            assert path.read_text() == '37'
            raise PermissionError('Windows sharing violation')
        return original_replace(source, destination)

    monkeypatch.setattr(train.os, 'replace', sharing_collision)
    monkeypatch.setattr(train.time, 'sleep', lambda delay: waits.append(delay))

    train.atomic_write_text(str(path), '40')

    assert len(attempts) == 3
    assert len(waits) == 2
    assert path.read_text() == '40'
    assert not Path(str(path) + '.tmp').exists()


def test_atomic_model_write_serializes_once_while_retrying_replace(monkeypatch, tmp_path):
    path = tmp_path / 'models_v40.pt'
    path.write_bytes(b'old-model')
    original_replace = os.replace
    original_save = torch.save
    replacements = []
    serializations = []

    def sharing_collision(source, destination):
        replacements.append((source, destination))
        if len(replacements) <= 2:
            assert path.read_bytes() == b'old-model'
            raise PermissionError('Windows sharing violation')
        return original_replace(source, destination)

    def serialize(data, destination, *args, **kwargs):
        serializations.append(destination)
        return original_save(data, destination, *args, **kwargs)

    monkeypatch.setattr(train.os, 'replace', sharing_collision)
    monkeypatch.setattr(train.torch, 'save', serialize)
    monkeypatch.setattr(train.time, 'sleep', lambda _: None)

    train.atomic_torch_save({'weight': torch.tensor([1., 2.])}, str(path))

    assert len(serializations) == 1
    assert len(replacements) == 3
    torch.testing.assert_close(torch.load(path, weights_only=True)['weight'], torch.tensor([1., 2.]))
    assert not Path(str(path) + '.tmp').exists()


def test_progress_read_retries_transient_metadata_sharing_collision(monkeypatch, tmp_path):
    version_path = tmp_path / 'version.txt'
    progress_path = tmp_path / 'progress.json'
    version_path.write_text('37')
    progress_path.write_text(json.dumps({'updates': 39, 'model_version': 37}), encoding='utf-8')
    attempts = {str(version_path): 0, str(progress_path): 0}
    waits = []

    def sharing_collision(path, *args, **kwargs):
        key = os.fspath(path)
        if key in attempts:
            attempts[key] += 1
            if attempts[key] == 1:
                raise PermissionError('Metadata temporarily locked')
        return builtins.open(path, *args, **kwargs)

    monkeypatch.setattr(train, 'open', sharing_collision, raising=False)
    monkeypatch.setattr(train.time, 'sleep', lambda delay: waits.append(delay))

    assert train.read_training_progress(str(tmp_path)) == {
        'updates': 39, 'model_version': 37,
    }
    assert attempts == {str(version_path): 2, str(progress_path): 2}
    assert len(waits) == 2


@pytest.mark.parametrize(('exception', 'expected_attempts'), [
    (PermissionError('Still locked'), 20),
    (ValueError('Invalid operation'), 1),
])
def test_file_operation_retry_is_bounded_and_only_for_permission_errors(
        monkeypatch, exception, expected_attempts):
    attempts = []
    monkeypatch.setattr(train.time, 'sleep', lambda _: None)

    def fail():
        attempts.append(True)
        raise exception

    with pytest.raises(type(exception), match=str(exception)):
        train.retry_file_operation(fail)

    assert len(attempts) == expected_attempts
