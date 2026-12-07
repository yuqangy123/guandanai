"""Shared training counters and parent-process logging."""

import logging
import math
import multiprocessing as mp
import os
import threading
import time
from datetime import datetime


LOSS_METRICS = ('policy_loss', 'value_loss', 'entropy')
VALUE_METRICS = ('return_std', 'return_abs_mean', 'value_explained_variance')
ADVANTAGE_METRICS = ('count', 'mean', 'std', 'min', 'max', 'abs_mean', 'abs_max',
                     'p5', 'p25', 'p50', 'p75', 'p95', 'ratio_abs_gt5', 'ratio_abs_gt10')
TRAIN_METRICS = tuple(f'train/{name}' for name in LOSS_METRICS) + tuple(
    f'train/{name}' for name in VALUE_METRICS) + tuple(
    f'advantage/player_{seat}/{name}' for seat in range(4) for name in ADVANTAGE_METRICS)


class TrainingMonitor:
    """Children record counters; the parent reports rates and writes TensorBoard."""

    def __init__(self, version=0):
        context = mp.get_context('spawn')
        self.lock = context.Lock()
        self.version = context.Value('q', version, lock=False)
        self.worker_samples = context.Value('q', 0, lock=False)
        self.learner_samples = context.Value('q', 0, lock=False)
        self.metric_values = context.Array('d', [float('nan')] * len(TRAIN_METRICS), lock=False)
        self.writer = None
        self.wandb = None
        self._thread = None

    def __getstate__(self):
        # A spawned child needs counters, never the parent's writer or callbacks.
        return {name: getattr(self, name) for name in (
            'lock', 'version', 'worker_samples', 'learner_samples', 'metric_values')}

    def record_worker_samples(self, count):
        with self.lock:
            self.worker_samples.value += count

    def record_update(self, version, results):
        metrics = {f'train/{name}': sum(stats[name] for stats in results.values()) / len(results)
                   for name in LOSS_METRICS}
        metrics.update({f'advantage/player_{seat}/{name}': value
                        for seat, stats in results.items()
                        for name, value in stats.get('advantage_stats', {}).items()})
        return_stds = [stats['return_stats']['std'] for stats in results.values()
                       if stats.get('return_stats')]
        if return_stds:
            metrics['train/return_std'] = sum(return_stds) / len(return_stds)
            return_abs = [stats['return_stats']['abs_mean'] for stats in results.values()
                          if stats.get('return_stats')]
            metrics['train/return_abs_mean'] = sum(return_abs) / len(return_abs)
        explained = [stats['value_explained_variance'] for stats in results.values()
                     if stats.get('value_explained_variance') is not None
                     and not math.isnan(stats['value_explained_variance'])]
        if explained:
            metrics['train/value_explained_variance'] = sum(explained) / len(explained)
        samples = sum(stats.get('samples_trained', 0) for stats in results.values())
        with self.lock:
            self.version.value = version
            self.learner_samples.value += samples
            for index, name in enumerate(TRAIN_METRICS):
                if name in metrics:
                    self.metric_values[index] = metrics[name]

    def get_metrics(self):
        with self.lock:
            return {
                'frame': self.worker_samples.value,
                'learner_samples': self.learner_samples.value,
                'updates': self.version.value,
                'metrics': {name: value for name, value in zip(TRAIN_METRICS, self.metric_values)
                            if not math.isnan(value)},
            }

    def start(self, interval, stop_event, get_status, logger=None, wandb=None, log_dir=None):
        from torch.utils.tensorboard import SummaryWriter

        self.logger = logger or logging.getLogger('TrainingMonitor')
        self.wandb = wandb
        self.get_status = get_status
        self.stop_event = stop_event
        self._thread_stop = threading.Event()
        self.writer = SummaryWriter(log_dir or os.path.join(
            'logs', 'perfectdan'))
        self.logger.info('TensorBoard 日志目录: %s', self.writer.log_dir)
        snapshot = self.get_metrics()
        self._last_monitor_time = time.monotonic()
        self._last_frame = snapshot['frame']
        self._last_learner_samples = snapshot['learner_samples']
        self._last_updates = snapshot['updates']
        self._thread = threading.Thread(target=self._run, args=(interval,), daemon=True)
        self._thread.start()

    def _run(self, interval):
        try:
            while not self._thread_stop.wait(interval):
                if self.stop_event.is_set():
                    break
                self.log_metrics()
        except Exception:
            self.logger.exception('写入监控指标失败，停止训练。')
            self.stop_event.set()

    def log_metrics(self):
        """Use interval deltas for rates and cumulative sampled frames for the x axis."""
        now = time.monotonic()
        elapsed = max(now - self._last_monitor_time, 1e-6)
        status = self.get_status()
        snapshot = self.get_metrics()
        worker_rate = (snapshot['frame'] - self._last_frame) / elapsed
        learner_rate = (snapshot['learner_samples'] - self._last_learner_samples) / elapsed
        update_rate = (snapshot['updates'] - self._last_updates) / elapsed
        metrics = dict(snapshot['metrics'])
        metrics.update({'worker/samples_per_second': worker_rate,
                        'learner/samples_per_second': learner_rate,
                        'learner/updates_per_second': update_rate,
                        'system/pending_experiences': status['pending_experiences'],
                        'system/frame': snapshot['frame'],
                        'system/updates': snapshot['updates']})
                        #'system/model_version': status['model_version']})
        self.write_metrics(metrics, snapshot['frame'])
        details = ' | '.join(f'{name}={metrics[f"train/{name}"]:.4f}'
                             for name in LOSS_METRICS if f'train/{name}' in metrics)
        if 'train/return_std' in metrics:
            details += (f' | RET(std={metrics["train/return_std"]:.2f}, '
                        f'|r|={metrics["train/return_abs_mean"]:.2f}) '
                        f'EV={metrics.get("train/value_explained_variance", float("nan")):.3f}')
        advantages = ', '.join(
            f'P{seat}={metrics[f"advantage/player_{seat}/mean"]:.2f}'
            f'±{metrics[f"advantage/player_{seat}/std"]:.2f}'
            for seat in range(4) if f'advantage/player_{seat}/mean' in metrics)
        self.logger.info(
            '监控 | frame=%s | Workers samples/s: %.1f | Learner: %.1f samples/s, '
            '%.3f updates/s | updates=%s saved=%s pending=%s | %s | Advantage(mean±std): %s',
            snapshot['frame'], worker_rate, learner_rate, update_rate,
            snapshot['updates'], status['model_version'], status['pending_experiences'],
            details or '-', advantages or '-')
        self._last_monitor_time = now
        self._last_frame = snapshot['frame']
        self._last_learner_samples = snapshot['learner_samples']
        self._last_updates = snapshot['updates']

    def write_metrics(self, metrics, frame):
        if self.writer is not None:
            for name, value in metrics.items():
                self.writer.add_scalar(name, value, frame)
            self.writer.flush()
        if self.wandb is not None:
            self.wandb.log(dict(metrics, frame=frame))

    def stop(self):
        if self._thread is not None:
            self._thread_stop.set()
            self._thread.join()

    def close(self):
        self.stop()
        if self.writer is not None:
            self.writer.close()
