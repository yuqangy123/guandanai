"""A bounded FIFO for trajectories, backed by one shared-memory buffer."""

import io
import multiprocessing as mp
from multiprocessing import shared_memory
import pickle
from queue import Empty
import struct
import time


class _BoundedBuffer(io.BytesIO):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def write(self, data):
        if self.tell() + memoryview(data).nbytes > self.limit:
            raise ValueError('Serialized experience exceeds the shared-memory pool capacity')
        return super().write(data)


class SharedExperiencePool:
    """Store length-prefixed, serialized batches in a fixed-size shared ring."""
    def __init__(self, max_messages=128, memory_bytes=64 * 1024 ** 2, context=None):
        if max_messages <= 0 or memory_bytes <= 8:
            raise ValueError('Shared-memory capacity and message limit must be positive')
        self.max_messages = int(max_messages)
        self.memory_bytes = int(memory_bytes)
        context = context or mp.get_context('spawn')
        self._condition = context.Condition()
        self._read_position = context.Value('q', 0, lock=False)
        self._write_position = context.Value('q', 0, lock=False)
        self._used_bytes = context.Value('q', 0, lock=False)
        self._messages = context.Value('q', 0, lock=False)
        self._shm = shared_memory.SharedMemory(create=True, size=self.memory_bytes)
        self.name = self._shm.name
        self._owner = True
        self._closed = False
        self._unlinked = False

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_shm'] = None
        state['_owner'] = False
        return state

    def _memory(self):
        if self._closed:
            raise RuntimeError('Experience pool is closed')
        if self._shm is None:
            self._shm = shared_memory.SharedMemory(name=self.name)
        return self._shm

    def _write(self, position, data):
        first = min(len(data), self.memory_bytes - position)
        with memoryview(data) as view:
            self._memory().buf[position:position + first] = view[:first]
            if first < len(data):
                self._memory().buf[:len(data) - first] = view[first:]

    def _read(self, position, length):
        first = min(length, self.memory_bytes - position)
        data = bytes(self._memory().buf[position:position + first])
        if first < length:
            data += bytes(self._memory().buf[:length - first])
        return data

    def put(self, payload, timeout=None, should_stop=None):
        if not isinstance(payload, dict):
            raise TypeError('Experience payload must be a dictionary')
        if timeout is not None and timeout < 0:
            raise ValueError('timeout must be non-negative')
        self._memory()
        if should_stop is not None and should_stop():
            return False
        with _BoundedBuffer(self.memory_bytes - 8) as buffer:
            pickle.dump(payload, buffer, protocol=pickle.HIGHEST_PROTOCOL)
            data = buffer.getvalue()
        required = 8 + len(data)
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while True:
                if should_stop is not None and should_stop():
                    return False
                if self._messages.value < self.max_messages and self._used_bytes.value + required <= self.memory_bytes:
                    break
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._condition.wait(0.1 if remaining is None else min(0.1, remaining))
            position = self._write_position.value
            self._write(position, struct.pack('<Q', len(data)))
            self._write((position + 8) % self.memory_bytes, data)
            self._write_position.value = (position + required) % self.memory_bytes
            self._used_bytes.value += required
            self._messages.value += 1
            self._condition.notify_all()
        return True

    def get(self, timeout=None):
        if timeout is not None and timeout < 0:
            raise ValueError('timeout must be non-negative')
        self._memory()
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while not self._messages.value:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise Empty
                self._condition.wait(0.1 if remaining is None else min(0.1, remaining))
            position = self._read_position.value
            length, = struct.unpack('<Q', self._read(position, 8))
            data = self._read((position + 8) % self.memory_bytes, length)
            self._read_position.value = (position + 8 + length) % self.memory_bytes
            self._used_bytes.value -= 8 + length
            self._messages.value -= 1
            self._condition.notify_all()
        return pickle.loads(data)

    def get_nowait(self):
        return self.get(timeout=0)

    def qsize(self):
        with self._condition:
            return self._messages.value

    def close(self):
        if not self._closed:
            self._closed = True
            if self._shm is not None:
                self._shm.close()
                self._shm = None

    def unlink(self):
        if self._owner and not self._unlinked:
            try:
                memory = self._shm or shared_memory.SharedMemory(name=self.name)
            except FileNotFoundError:
                pass
            else:
                memory.unlink()
                if self._shm is None:
                    memory.close()
            self._unlinked = True
