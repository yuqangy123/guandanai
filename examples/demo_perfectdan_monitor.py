"""生成模拟训练/评估日志，展示 TrainingMonitor 的输出，不进行真实训练。"""

import logging
from pathlib import Path
import sys
import threading
import time
from datetime import datetime

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from guandan_rlcard.baselines.perfectdan.monitor import TrainingMonitor


def sample_stats(update, seat):
    advantages = np.linspace(-3, 3, 512) / (1 + update * 0.1) + seat * 0.05
    absolute = np.abs(advantages)
    stats = {
        'count': len(advantages), 'mean': advantages.mean(), 'std': advantages.std(),
        'min': advantages.min(), 'max': advantages.max(),
        'abs_mean': absolute.mean(), 'abs_max': absolute.max(),
        'ratio_abs_gt5': (absolute > 5).mean(), 'ratio_abs_gt10': (absolute > 10).mean(),
    }
    stats.update({f'p{percentile}': np.percentile(advantages, percentile)
                  for percentile in (5, 25, 50, 75, 95)})
    return {
        'policy_loss': -0.025 / (1 + update * 0.1) + seat * 0.0005,
        'value_loss': 12 / (1 + update * 0.15) + seat * 0.1,
        'entropy': 1.2 - update * 0.02 + seat * 0.01,
        'samples_trained': 512 * 2,
        'advantage_stats': stats,
    }


def main():
    log_dir = PROJECT_ROOT / 'runs' / 'perfectdan_demo' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    log_dir.mkdir(parents=True)
    logger = logging.getLogger('PerfectDanDemo')
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    for handler in (logging.StreamHandler(), logging.FileHandler(log_dir / 'demo.log', encoding='utf-8')):
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    status = {'model_version': 0, 'pending_experiences': 0}
    monitor = TrainingMonitor()
    monitor.start(60, threading.Event(), lambda: status, logger=logger, log_dir=str(log_dir))
    logger.info('以下为确定性模拟数据，仅展示日志，不代表真实训练效果。')
    monitor.writer.add_text('demo/info', '模拟数据，非真实训练结果。', 0)
    try:
        for update in range(1, 21):
            monitor.record_worker_samples(1024 + update * 8)
            monitor.record_worker_samples(1024 + update * 4)
            monitor.record_update(update, {seat: sample_stats(update, seat) for seat in range(4)})
            status.update(model_version=update // 5 * 5, pending_experiences=update % 5)
            time.sleep(0.15)
            # 快速生成 20 个曲线点；真实训练由 monitor_interval 定时触发。
            monitor.log_metrics()
            if update % 5 == 0:
                frame = monitor.get_metrics()['frame']
                win_rate = 0.1 + update * 0.03
                monitor.write_metrics({
                    'eval/win_rate_vs_Base5': win_rate,
                    'eval/mean_payoff_vs_Base5': 2 * win_rate - 1,
                }, frame)
                logger.info('模拟评估 | frame=%s | win_rate=%.2f | mean_payoff=%.2f',
                            frame, win_rate, 2 * win_rate - 1)
    finally:
        monitor.close()
    print(f'示例日志：{log_dir}')
    print(f'tensorboard --logdir "{log_dir}"')


if __name__ == '__main__':
    main()
