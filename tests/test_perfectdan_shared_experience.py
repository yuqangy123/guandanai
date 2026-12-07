"""Bounded shared-memory experience transfer, including Windows spawn."""

import multiprocessing as mp
from multiprocessing import shared_memory
import pickle
import queue
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from guandan_rlcard.baselines.perfectdan import shared_experience
from guandan_rlcard.baselines.perfectdan.shared_experience import SharedExperiencePool


def trajectory(producer=0, sequence=0, blob_bytes=0):
    count = sequence % 3 + 1
    offset = producer * 100 + sequence
    return {
        'player_id': producer % 4, 'policy_version': offset,
        'observation_schema': 3, 'producer': producer, 'sequence': sequence,
        'states': np.arange(count * 6, dtype=np.float32).reshape(count, 6) + offset,
        'actions': np.arange(count, dtype=np.int64),
        'rewards': np.linspace(-1., 1., count, dtype=np.float32),
        'dones': np.array([False] * (count - 1) + [True]),
        'raw_states': [{'self': producer % 4, 'actions': [['Single', '3', ['S3']]],
                        'trace': [[0, ['Single', '2', ['S2']]]]} for _ in range(count)],
        'action_features': [[np.full((3,), i + j, dtype=np.float32)
                             for j in range(i + 1)] for i in range(count)],
        'history_states': [np.full((1, i + 1, 6), offset, dtype=np.float32)
                           for i in range(count)],
        'initial_policy_hidden': [(np.full((2, 1, 4), i, dtype=np.float32),
                                   np.full((2, 1, 4), i + 1, dtype=np.float32))
                                  for i in range(count)],
        'initial_value_hidden': [None if i == 0 else
                                 (np.ones((2, 1, 4), dtype=np.float32),
                                  np.zeros((2, 1, 4), dtype=np.float32))
                                 for i in range(count)],
        'blob': bytes([offset % 256]) * blob_bytes,
    }


def assert_payload_equal(actual, expected):
    if isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_payload_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for value, reference in zip(actual, expected):
            assert_payload_equal(value, reference)
    else:
        assert actual == expected


@pytest.fixture
def pool_factory():
    pools = []

    def create(**kwargs):
        pool = SharedExperiencePool(**kwargs)
        pools.append(pool)
        return pool

    yield create
    for pool in reversed(pools):
        pool.close()
        pool.unlink()


def _produce(pool, producer, count):
    try:
        for sequence in range(count):
            payload = trajectory(producer, sequence, 20_000 + sequence * 1000)
            if not pool.put(payload, timeout=10):
                raise AssertionError('Producer timed out while a consumer was active')
    finally:
        pool.close()


def _consume(pool, count, results):
    try:
        for _ in range(count):
            payload = pool.get(timeout=10)
            producer, sequence = payload['producer'], payload['sequence']
            assert_payload_equal(payload, trajectory(producer, sequence, 20_000 + sequence * 1000))
            results.put((producer, sequence))
    finally:
        pool.close()


def _blocked_producer(pool, stopped, ready, results):
    try:
        ready.set()
        results.put(pool.put({'blocked': True}, should_stop=stopped.is_set))
    finally:
        pool.close()


def _reader_until_stop(pool, stopped, ready, results):
    try:
        ready.set()
        while not stopped.is_set():
            try:
                pool.get(timeout=0.05)
            except queue.Empty:
                continue
        results.put('stopped')
    finally:
        pool.close()


def stop_children(processes):
    for process in processes:
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)


def test_spawned_producers_and_consumer_preserve_variable_recurrent_payloads(pool_factory):
    context = mp.get_context('spawn')
    pool = pool_factory(max_messages=3, memory_bytes=512 * 1024, context=context)
    results = context.Queue()
    consumer = context.Process(target=_consume, args=(pool, 8, results))
    producers = [context.Process(target=_produce, args=(pool, producer, 4))
                 for producer in (0, 1)]
    processes = [consumer] + producers
    try:
        for process in processes:
            process.start()
        received = [results.get(timeout=20) for _ in range(8)]
        for process in processes:
            process.join(timeout=10)
            assert process.exitcode == 0
        assert sorted(received) == [(producer, sequence) for producer in (0, 1) for sequence in range(4)]
        assert pool.qsize() == 0
    finally:
        stop_children(processes)
        results.close()
        results.join_thread()


def test_variable_payload_roundtrip_recycles_ring_capacity(pool_factory):
    pool = pool_factory(max_messages=2, memory_bytes=128 * 1024)
    for sequence in range(8):
        payload = trajectory(2, sequence, blob_bytes=40_000)
        assert pool.put(payload, timeout=0.1) is True
        assert pool.qsize() == 1
        assert_payload_equal(pool.get(timeout=1), payload)
        assert pool.qsize() == 0


@pytest.mark.parametrize('max_messages,memory_bytes,blob_bytes', [
    (1, 128 * 1024, 1),  # Message limit, although RAM remains free.
    (4, 32 * 1024, 20_000),  # RAM limit, although message slots remain free.
])
def test_queue_has_bounded_backpressure_and_releases_after_read(
        pool_factory, max_messages, memory_bytes, blob_bytes):
    pool = pool_factory(max_messages=max_messages, memory_bytes=memory_bytes)
    first = {'blob': b'x' * blob_bytes}
    second = {'blob': b'y' * blob_bytes}
    assert pool.put(first, timeout=0.1) is True
    assert pool.put(second, timeout=0.01) is False
    assert pool.qsize() == 1
    assert pool.get(timeout=1) == first
    assert pool.put(second, timeout=0.1) is True
    assert pool.get(timeout=1) == second
    assert pool.qsize() == 0


def test_shared_stop_unblocks_spawned_producer_waiting_for_capacity(pool_factory):
    context = mp.get_context('spawn')
    pool = pool_factory(max_messages=1, memory_bytes=32 * 1024, context=context)
    assert pool.put({'occupied': True}, timeout=0.1)
    stopped, ready = context.Event(), context.Event()
    results = context.Queue()
    process = context.Process(target=_blocked_producer, args=(pool, stopped, ready, results))
    try:
        process.start()
        assert ready.wait(timeout=10)
        assert process.is_alive()
        stopped.set()
        assert results.get(timeout=10) is False
        process.join(timeout=10)
        assert process.exitcode == 0
        assert pool.qsize() == 1
        assert pool.get(timeout=1) == {'occupied': True}
    finally:
        stopped.set()
        stop_children([process])
        results.close()
        results.join_thread()


def test_shared_stop_exits_spawned_reader_without_an_experience(pool_factory):
    context = mp.get_context('spawn')
    pool = pool_factory(max_messages=1, memory_bytes=32 * 1024, context=context)
    stopped, ready = context.Event(), context.Event()
    results = context.Queue()
    process = context.Process(target=_reader_until_stop, args=(pool, stopped, ready, results))
    try:
        process.start()
        assert ready.wait(timeout=10)
        stopped.set()
        assert results.get(timeout=10) == 'stopped'
        process.join(timeout=10)
        assert process.exitcode == 0
        assert pool.qsize() == 0
    finally:
        stopped.set()
        stop_children([process])
        results.close()
        results.join_thread()


def test_oversized_payload_fails_without_reserving_capacity(pool_factory):
    pool = pool_factory(max_messages=1, memory_bytes=4096)
    with pytest.raises(ValueError, match='exceeds.*shared-memory pool'):
        pool.put({'blob': b'x' * 4096}, timeout=0.1)
    assert pool.qsize() == 0
    assert pool.put({'fits': True}, timeout=0.1)
    assert pool.get(timeout=1) == {'fits': True}


def test_decode_failure_releases_ring_capacity(monkeypatch, pool_factory):
    pool = pool_factory(max_messages=1, memory_bytes=32 * 1024)
    assert pool.put({'blob': b'x' * 20_000}, timeout=0.1)

    def fail_decode(_):
        raise ValueError('Corrupt experience')

    with monkeypatch.context() as patch:
        patch.setattr(shared_experience.pickle, 'loads', fail_decode)
        with pytest.raises(ValueError, match='Corrupt experience'):
            pool.get(timeout=1)
    assert pool.qsize() == 0
    assert pool.put({'blob': b'y' * 20_000}, timeout=0.1)
    assert pool.get(timeout=1) == {'blob': b'y' * 20_000}


def test_parent_cleanup_removes_shared_memory_and_is_idempotent():
    pool = SharedExperiencePool(max_messages=1, memory_bytes=32 * 1024)
    name = pool.name
    try:
        attached = shared_memory.SharedMemory(name=name)
        attached.close()
    finally:
        pool.close()
        pool.unlink()
    pool.close()
    pool.unlink()
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=name)


def payload_with_frame_size(frame_size, byte):
    for count in range(frame_size):
        payload = {'blob': byte * count}
        if len(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)) + 8 == frame_size:
            return payload
    raise AssertionError('Could not construct a payload matching the ring frame size')


@pytest.mark.parametrize('end_space', [4, 24])
def test_fifo_wraps_message_header_and_body_without_corruption(pool_factory, end_space):
    pool = pool_factory(max_messages=4, memory_bytes=256)
    first = payload_with_frame_size(100, b'a')
    pending = payload_with_frame_size(256 - end_space - 100, b'b')
    wrapped = payload_with_frame_size(80, b'c')
    assert pool.put(first, timeout=0.1)
    assert pool.put(pending, timeout=0.1)
    assert pool.get(timeout=1) == first
    # A message remains pending: the producer must wrap at the physical end
    # rather than relying on resetting an empty ring to offset zero.
    assert pool.put(wrapped, timeout=0.1)

    assert pool.get(timeout=1) == pending
    assert pool.get(timeout=1) == wrapped
    assert pool.qsize() == 0


def test_worker_to_learner_uses_shared_memory_without_experience_files(monkeypatch, tmp_path, pool_factory):
    torch = pytest.importorskip('torch')
    from guandan_rlcard.baselines.perfectdan import train, ppo_agent
    pool = pool_factory(max_messages=2, memory_bytes=1024 * 1024)
    original = ppo_agent.PPOMemory(batch_size=2, max_size=4)
    original.store(
        state=torch.tensor([[1., 2., 3.]]), history_state=torch.ones((1, 2, 3)),
        action=1, log_prob=-0.7, val=0.3, reward=-2., done=True,
        action_mask=torch.tensor([[1., 1.]]), perfect_info=torch.tensor([[4.]]),
        raw_state={'actions': [['Single', '3', ['S3']]]},
        action_features=[torch.tensor([5., 6.])],
        initial_policy_hidden=(torch.ones((2, 1, 3)), torch.zeros((2, 1, 3))),
    )
    worker = train.StandaloneWorker.__new__(train.StandaloneWorker)
    worker.config = {}
    worker.current_version = 7
    worker.experience_pool = pool
    monkeypatch.setattr(torch, 'save', lambda *args, **kwargs: pytest.fail('Experience must not use disk'))
    monkeypatch.setattr(torch, 'load', lambda *args, **kwargs: pytest.fail('Experience must not use disk'))
    assert worker.save_experiences(2, original)
    # The actor is free to recycle its rollout buffer after publishing it.
    original.clear()
    original.states.fill(99.)
    restored = ppo_agent.PPOMemory(batch_size=2, max_size=4)
    learner = train.StandaloneLearner.__new__(train.StandaloneLearner)
    learner.config = {}
    learner.device = 'cpu'
    learner.experience_pool = pool
    learner.agents = {2: SimpleNamespace(memory=restored)}
    learner.stats = {'updates': 7, 'samples_processed': 0}
    learner.logger = logging.getLogger('shared-memory-round-trip')
    assert learner.collect_and_process_experiences() == 1
    np.testing.assert_array_equal(restored.states[0], [1., 2., 3.])
    np.testing.assert_array_equal(restored.history_states_data[0], np.ones((1, 2, 3)))
    np.testing.assert_array_equal(restored.action_features_data[0], [[5., 6.]])
    assert restored.actions[0] == 1
    assert restored.rewards[0] == -2.
    assert restored.raw_states[0]['actions'][0][0] == 'Single'
    assert pool.qsize() == 0
    assert not list(tmp_path.iterdir())


def test_supervisor_progress_reads_ram_without_polling_files(monkeypatch, tmp_path):
    torch = pytest.importorskip('torch')
    from guandan_rlcard.baselines.perfectdan import train
    model = torch.nn.Linear(2, 1)
    state = {'policy_player0': model.state_dict(), 'value_player0': model.state_dict()}
    shared = train.SharedModelParameters(state, 0)
    shared.version.value = 3
    system = train.SimpleTrainingSystem.__new__(train.SimpleTrainingSystem)
    system.shared_parameters = shared
    monkeypatch.setattr(train, 'read_training_progress', lambda *args: pytest.fail('Progress must use RAM'))
    assert system.current_progress() == {'updates': 3, 'model_version': 0}
    shared.mark_saved(3)
    assert system.current_progress() == {'updates': 3, 'model_version': 3}
