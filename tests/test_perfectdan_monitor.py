"""Training throughput and evaluation scalars reach the parent monitor."""

import logging
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')

from guandan_rlcard.baselines.perfectdan import train
from guandan_rlcard.baselines.perfectdan import monitor as monitor_module
from guandan_rlcard.baselines.perfectdan.monitor import TrainingMonitor
from test_perfectdan_training import small_agent_with_rollout, tiny_networks


def publish_from_spawned_learner(monitor):
    assert getattr(monitor, 'writer', None) is None
    assert getattr(monitor, '_thread', None) is None
    assert getattr(monitor, 'get_status', None) is None
    monitor.record_worker_samples(17)
    monitor.record_worker_samples(13)
    monitor.record_update(1, {
        0: {'policy_loss': 0.2, 'value_loss': 0.4, 'entropy': 0.6,
            'advantage_stats': {'mean': -0.3, 'std': 0.5}, 'samples_trained': 32},
        2: {'policy_loss': 0.4, 'value_loss': 0.6, 'entropy': 0.8,
            'advantage_stats': {'mean': 0.7, 'std': 0.2}, 'samples_trained': 48},
    })


class ScalarWriter:
    def __init__(self):
        self.records = []

    def add_scalar(self, tag, value, step):
        self.records.append((tag, value, step))

    def flush(self):
        pass


def test_started_monitor_shares_metrics_without_pickling_parent_writer_or_callbacks(
        monkeypatch, tmp_path):
    pytest.importorskip('tensorboard')
    monkeypatch.chdir(tmp_path)
    context = train.mp.get_context('spawn')
    original_method = train.mp.get_start_method(allow_none=True)
    train.mp.set_start_method('spawn', force=True)
    try:
        monitor = TrainingMonitor()
        stopped = context.Event()
        monitor.start(60, stopped, lambda: {'model_version': 0, 'pending_experiences': 0},
                      logger=logging.getLogger('started-monitor-spawn-test'),
                      wandb=SimpleNamespace(log=lambda *args, **kwargs: None))
        assert monitor.writer is not None
        assert monitor._thread.is_alive()
        monitor.record_worker_samples(10)
        process = context.Process(target=publish_from_spawned_learner, args=(monitor,))
        process.start()
        try:
            process.join(timeout=30)
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

        result = monitor.get_metrics()

        assert 'worker_samples' not in result
        assert result['learner_samples'] == 80
        assert result['frame'] == 40
        assert result['metrics']['train/policy_loss'] == pytest.approx(0.3)
        assert result['metrics']['train/value_loss'] == pytest.approx(0.5)
        assert result['metrics']['train/entropy'] == pytest.approx(0.7)
        assert result['metrics']['advantage/player_0/mean'] == pytest.approx(-0.3)
        assert result['metrics']['advantage/player_2/mean'] == pytest.approx(0.7)
        assert result['updates'] == 1
        assert 'model_version' not in result
    finally:
        if 'monitor' in locals():
            stopped.set()
            monitor.stop()
            monitor.close()
        train.mp.set_start_method(original_method, force=True)


def test_monitor_reports_interval_deltas_to_tensorboard_and_wandb(monkeypatch):
    snapshot = {
        'learner_samples': 120, 'updates': 10, 'frame': 140,
        'metrics': {'train/policy_loss': 0.2, 'advantage/player_0/mean': -0.1,
                    'advantage/player_0/std': 0.5},
    }
    monitor = TrainingMonitor()
    monkeypatch.setattr(monitor, 'get_metrics', lambda: snapshot)
    monitor.get_status = lambda: {'model_version': 0, 'pending_experiences': 3}
    monitor.writer = ScalarWriter()
    monitor.logger = logging.getLogger('perfectdan-monitor-test')
    wandb_records = []
    monitor.wandb = SimpleNamespace(log=lambda values, **kwargs: wandb_records.append(values))
    monitor._last_monitor_time = 100.
    monitor._last_frame = 80
    monitor._last_learner_samples = 80
    monitor._last_updates = 6
    monkeypatch.setattr(monitor_module.time, 'monotonic', lambda: 104.)

    monitor.log_metrics()

    first = {tag: value for tag, value, step in monitor.writer.records if step == 140}
    assert first['worker/samples_per_second'] == pytest.approx(15.)
    assert not any(tag.startswith('worker_') for tag in first)
    assert first['learner/samples_per_second'] == pytest.approx(10.)
    assert first['learner/updates_per_second'] == pytest.approx(1.)
    assert first['system/pending_experiences'] == 3
    assert first['system/updates'] == 10
    assert first['system/frame'] == 140
    assert first['train/policy_loss'] == pytest.approx(0.2)
    assert first['advantage/player_0/mean'] == pytest.approx(-0.1)
    assert all(step == 140 for _, _, step in monitor.writer.records)
    assert all(wandb_records[-1][tag] == pytest.approx(value) for tag, value in first.items())

    snapshot['learner_samples'] = 160
    snapshot['updates'] = 12
    snapshot['frame'] = 220
    monkeypatch.setattr(monitor_module.time, 'monotonic', lambda: 108.)
    monitor.log_metrics()

    second = {tag: value for tag, value, step in monitor.writer.records if step == 220}
    assert second['worker/samples_per_second'] == pytest.approx(20.)
    assert not any(tag.startswith('worker_') for tag in second)
    assert second['learner/samples_per_second'] == pytest.approx(10.)
    assert second['learner/updates_per_second'] == pytest.approx(0.5)


def test_evaluation_logs_only_win_rate_and_payoff_at_sample_frame(
        monkeypatch, tmp_path):
    pytest.importorskip('tensorboard')
    from torch.utils.tensorboard import SummaryWriter
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    (tmp_path / 'version.txt').write_text('42')
    system = train.SimpleTrainingSystem.__new__(train.SimpleTrainingSystem)
    system.models_dir = str(tmp_path)
    system.config = {'eval_games': 3}
    system.shared_parameters = None
    log_dir = tmp_path / 'tensorboard'
    system.monitor = TrainingMonitor()
    system.monitor.writer = SummaryWriter(log_dir=str(log_dir))
    system.monitor.wandb = None
    monkeypatch.setattr(system.monitor, 'get_metrics', lambda: {'frame': 1234})
    system.logger = logging.getLogger('perfectdan-evaluation-test')
    system.use_wandb = False
    system.wandb = None
    system.stop_event = None
    checkpoint = {f'{kind}_player{seat}': {} for kind in ('policy', 'value') for seat in (0, 2)}
    loaded_paths = []

    def load_checkpoint(path, **kwargs):
        loaded_paths.append(str(path))
        return checkpoint

    class Agent:
        def __init__(self, player_id, *args, **kwargs):
            self.player_id = player_id
            self.policy_network = SimpleNamespace(load_state_dict=lambda _: None, eval=lambda: None)
            self.value_network = SimpleNamespace(load_state_dict=lambda _: None, eval=lambda: None)

        def reset(self):
            pass

    class Environment:
        def __init__(self, config):
            self.game = SimpleNamespace(winner_team=-1, gwin=[0, 0])
            self.completed = 0

        def set_agents(self, agents):
            self.agents = agents

        def run(self, is_training=False):
            assert is_training is False
            winner = (0, 1, 0)[self.completed]
            self.completed += 1
            self.game.winner_team = winner
            self.game.gwin = [3, 1] if winner == 0 else [1, 3]
            payoff = 1. if winner == 0 else -1.
            return [[], [], [], []], [payoff, -payoff, payoff, -payoff]

    monkeypatch.setattr(train.torch, 'load', load_checkpoint)
    monkeypatch.setattr(train, 'PPOGuandanAgent', Agent)
    monkeypatch.setattr(train, 'Base5Agent', Agent)
    monkeypatch.setattr(train, 'GuandanEnv', Environment)

    try:
        system.run_periodic_evaluation()
    finally:
        system.monitor.close()

    events = EventAccumulator(str(log_dir)).Reload()
    win_rate = events.Scalars('eval/win_rate_vs_Base5')
    mean_payoff = events.Scalars('eval/mean_payoff_vs_Base5')
    deal_win_rate = events.Scalars('eval/deal_win_rate_vs_Base5')
    assert len(win_rate) == len(mean_payoff) == 1
    assert win_rate[0].value == pytest.approx(2. / 3.)
    assert mean_payoff[0].value == pytest.approx(1. / 3.)
    assert deal_win_rate[0].value == pytest.approx(7. / 12.)
    assert win_rate[0].step == mean_payoff[0].step == deal_win_rate[0].step == 1234
    assert 'eval/model_version' not in events.Tags()['scalars']
    assert len(loaded_paths) == 1
    assert loaded_paths[0].endswith('models_v42.pt')


def test_evaluation_prefers_current_ram_policy_without_reading_checkpoint(
        monkeypatch, tmp_path, caplog):
    system = train.SimpleTrainingSystem.__new__(train.SimpleTrainingSystem)
    system.models_dir = str(tmp_path / 'unread-models')
    system.config = {'eval_games': 1}
    system.logger = logging.getLogger('perfectdan-ram-evaluation-test')
    system.monitor = TrainingMonitor()
    system.monitor.writer = ScalarWriter()
    monkeypatch.setattr(system.monitor, 'get_metrics', lambda: {'frame': 1234})
    ram_loads = []

    def load_from_ram(agents, current_version):
        ram_loads.append(([agent.player_id for agent in agents], current_version))
        for agent in agents:
            agent.policy_network.loaded_version = 55
            agent.value_network.loaded_version = 55
        return 55

    system.shared_parameters = SimpleNamespace(load_into=load_from_ram)

    class Agent:
        def __init__(self, player_id, *args, **kwargs):
            self.player_id = player_id
            self.policy_network = SimpleNamespace(eval=lambda: None)
            self.value_network = SimpleNamespace(eval=lambda: None)

        def reset(self):
            pass

    class Environment:
        def __init__(self, config):
            self.game = SimpleNamespace(winner_team=0, gwin=[3, 1])

        def set_agents(self, agents):
            self.agents = agents

        def run(self, is_training=False):
            assert is_training is False
            for seat in (0, 2):
                assert self.agents[seat].train_mode is False
                assert self.agents[seat].policy_network.loaded_version == 55
                assert self.agents[seat].value_network.loaded_version == 55
            return [[], [], [], []], [1., -1., 1., -1.]

    def forbid_disk_read(*args, **kwargs):
        pytest.fail('Current RAM weights must be evaluated without checkpoint I/O')

    monkeypatch.setattr(train, 'read_metadata_text', forbid_disk_read)
    monkeypatch.setattr(train.torch, 'load', forbid_disk_read)
    monkeypatch.setattr(train, 'PPOGuandanAgent', Agent)
    monkeypatch.setattr(train, 'Base5Agent', Agent)
    monkeypatch.setattr(train, 'GuandanEnv', Environment)

    with caplog.at_level(logging.INFO, logger=system.logger.name):
        system.run_periodic_evaluation()

    assert ram_loads == [([0, 2], -1)]
    assert '版本 55' in caplog.text
    assert '(1/1)' in caplog.text
    assert '(3/4)' in caplog.text
    records = {tag: value for tag, value, _ in system.monitor.writer.records}
    assert records == {
        'eval/win_rate_vs_Base5': 1., 'eval/mean_payoff_vs_Base5': 1.,
        'eval/deal_win_rate_vs_Base5': 0.75,
    }
    assert all(step == 1234 for _, _, step in system.monitor.writer.records)
    assert 'eval/model_version' not in records


def test_policy_update_returns_advantage_metrics_without_printing(tiny_networks, capsys):
    agent = small_agent_with_rollout()

    result = agent.update_policy()

    assert result is not None
    assert result['samples_trained'] == 2
    assert result['advantage_stats']['count'] == 2
    assert 'mean' in result['advantage_stats']
    assert 'ratio_abs_gt10' in result['advantage_stats']
    captured = capsys.readouterr()
    assert captured.out == ''
    assert captured.err == ''


def test_monitor_write_failure_still_saves_final_checkpoint_and_closes_writer(
        monkeypatch, tmp_path, tiny_networks):
    pytest.importorskip('tensorboard')
    monkeypatch.chdir(tmp_path)
    system = train.SimpleTrainingSystem({'training_device': 'cpu', 'total_steps': 1})
    monkeypatch.setattr(system, 'start_workers', lambda: None)
    monkeypatch.setattr(system, 'start_learner', lambda: None)
    monkeypatch.setattr(system, 'current_progress', lambda: {'updates': 1, 'model_version': 0})

    def fail_monitor_write():
        raise RuntimeError('TensorBoard write failed')

    monkeypatch.setattr(system.monitor, 'log_metrics', fail_monitor_write)

    with pytest.raises(RuntimeError, match='TensorBoard write failed'):
        system.run()

    assert system.stop_event.is_set()
    assert (tmp_path / 'checkpoints' / 'final_checkpoint.pt').read_bytes() == (
        tmp_path / 'shared_data' / 'models' / 'models_v0.pt').read_bytes()
    assert system.monitor.writer.all_writers is None
