"""Actor parameters must remain fresh even with infrequent disk checkpoints."""

import logging
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')

from guandan_rlcard.baselines.perfectdan import train
from guandan_rlcard.baselines.perfectdan.shared_experience import SharedExperiencePool


def make_agent(value):
    policy = torch.nn.Linear(2, 1)
    critic = torch.nn.Linear(2, 1)
    with torch.no_grad():
        for network in (policy, critic):
            for parameter in network.parameters():
                parameter.fill_(value)
    return SimpleNamespace(player_id=0, policy_network=policy, value_network=critic)


def _publish_from_spawned_process(shared):
    shared.publish({0: make_agent(7.)}, 5)


def test_actor_refresh_does_not_wait_for_a_checkpoint(monkeypatch):
    initial = make_agent(1.)
    shared = train.SharedModelParameters({
        'policy_player0': initial.policy_network.state_dict(),
        'value_player0': initial.value_network.state_dict(),
    }, 0)
    actor = make_agent(-1.)
    assert shared.load_into([actor], -1) == 0
    monkeypatch.setattr(torch, 'save', lambda *args, **kwargs: pytest.fail('Sync must not write a checkpoint'))
    shared.publish({0: make_agent(3.)}, 1)
    assert shared.load_into([actor], 0) == 1
    assert torch.all(actor.policy_network.weight == 3.)
    assert torch.all(actor.value_network.weight == 3.)
    assert torch.all(initial.policy_network.weight == 1.)


def test_learner_update_publishes_live_parameters_before_checkpoint_interval(monkeypatch, tmp_path):
    agent = make_agent(1.)
    checkpoint = {
        'policy_player0': agent.policy_network.state_dict(),
        'value_player0': agent.value_network.state_dict(),
    }
    shared = train.SharedModelParameters(checkpoint, 0)
    model_path = tmp_path / 'models_v0.pt'
    torch.save(checkpoint, model_path)
    initial_bytes = model_path.read_bytes()
    (tmp_path / 'version.txt').write_text('0')
    actor = make_agent(-1.)
    assert shared.load_into([actor], -1) == 0
    agent.memory = [0, 1]
    agent.steps_per_update = 2
    agent.set_training_phase = lambda *args: None

    def apply_update():
        with torch.no_grad():
            for network in (agent.policy_network, agent.value_network):
                for parameter in network.parameters():
                    parameter.fill_(3.)
        return {'policy_loss': 0.2, 'value_loss': 0.3, 'entropy': 0.4}

    agent.update_policy = apply_update
    learner = train.StandaloneLearner.__new__(train.StandaloneLearner)
    learner.models_dir = str(tmp_path)
    learner.config = {'total_steps': 1000, 'save_interval': 1000}
    learner.current_version = 0
    learner.logger = logging.getLogger('perfectdan-sync-test')
    learner.agents = {0: agent}
    learner.shared_parameters = shared
    learner.stats = {'updates': 0, 'policy_losses': [], 'value_losses': [], 'entropies': []}
    monkeypatch.setattr(torch, 'save', lambda *args, **kwargs: pytest.fail(
        'An ordinary update before save_interval must publish through RAM'))

    assert learner.update_all_policies() is True

    assert learner.stats['updates'] == 1
    assert shared.load_into([actor], 0) == 1
    assert torch.all(actor.policy_network.weight == 3.)
    assert torch.all(actor.value_network.weight == 3.)
    assert (tmp_path / 'version.txt').read_text() == '0'
    assert model_path.read_bytes() == initial_bytes
    assert not (tmp_path / 'models_v1.pt').exists()
    assert shared.get_progress() == {
        'updates': 1, 'model_version': 0,
    }
    assert not (tmp_path / 'progress.json').exists()


def test_shared_actor_parameters_survive_windows_spawn():
    context = train.mp.get_context('spawn')
    initial = make_agent(0.)
    # Match the training entrypoint's spawn context before creating its locks.
    original_method = train.mp.get_start_method(allow_none=True)
    train.mp.set_start_method('spawn', force=True)
    try:
        shared = train.SharedModelParameters({
            'policy_player0': initial.policy_network.state_dict(),
            'value_player0': initial.value_network.state_dict(),
        }, 0)
        process = context.Process(target=_publish_from_spawned_process, args=(shared,))
        process.start()
        try:
            process.join(timeout=30)
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        actor = make_agent(0.)
        assert shared.load_into([actor], 0) == 5
        assert torch.all(actor.policy_network.weight == 7.)
    finally:
        if original_method is not None:
            train.mp.set_start_method(original_method, force=True)


@pytest.mark.parametrize('schema,source_version', [(3, 0), (2, 10), (None, 10), (3, 11)])
def test_learner_discards_stale_or_legacy_experiences(schema, source_version):
    pool = SharedExperiencePool(max_messages=1, memory_bytes=32 * 1024)
    payload = {'player_id': 0, 'policy_version': source_version, 'observation_schema': schema}
    assert pool.put(payload, timeout=0.1)
    learner = train.StandaloneLearner.__new__(train.StandaloneLearner)
    learner.experience_pool = pool
    learner.config = {}
    learner.shared_parameters = object()
    learner.stats = {'updates': 10, 'samples_processed': 0}
    try:
        assert learner.collect_and_process_experiences() == 0
        assert pool.qsize() == 0
        assert learner.stats['stale_batches_dropped'] == 1
        assert pool.put({'slot': 'reused'}, timeout=0.1)
        assert pool.get(timeout=1) == {'slot': 'reused'}
    finally:
        pool.close()
        pool.unlink()
