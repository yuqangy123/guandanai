"""PerfectDan 训练参数定义、解析和校验。"""

import argparse
import time
from datetime import datetime


def parse_stop_at(value):
    """Parse an explicit time zone so overnight deadlines are unambiguous."""
    try:
        deadline = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if deadline.tzinfo is None or deadline.utcoffset() is None:
            raise ValueError('必须包含时区，例如 +08:00')
        return deadline.timestamp()
    except ValueError as error:
        raise argparse.ArgumentTypeError(f'无效的停止时间: {value} ({error})') from error


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='掼蛋PPO分布式训练',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 系统与设备配置
    parser.add_argument('--gpu-devices', type=str, default='0',
                        help='可用于训练的所有GPU设备ID，逗号分隔 (例如: "0,1,2,3")')
    parser.add_argument('--num-actor-devices', type=int, default=1,
                        help='用于运行Actor的GPU数量。如果为0或无可用GPU，则Actor使用CPU')
    parser.add_argument('--training-device', type=str, default='0',
                        help='用于训练(Learner)的设备ID (例如: "0" 或 "cpu")')
    parser.add_argument('--num-actors', type=int, default=20,
                        help='启动的Actor(worker)进程总数，将被均匀分配到Actor设备上')
    parser.add_argument('--actor-device', type=str, default='0',
                            help='用于自博弈(Actor)的设备ID (例如: "0" 或 "cpu")')
    parser.add_argument('--learner-threads', type=int, default=10,
                        help='Learner 使用的 PyTorch CPU 线程数；Actor 固定使用 1 线程')
    parser.add_argument('--max-experience-files', type=int, default=128,
                        help='共享内存中待处理经验批次上限，达到后 Actor 等待 Learner 消费')

    # 训练超参数
    parser.add_argument('--total-steps', type=int, default=10000000,
                        help='训练总步数 (以Learner更新次数为准)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--stop-at', type=parse_stop_at, default=None,
                        help='自动停止时间，必须包含时区，例如 2099-12-04T08:00:00+08:00')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Learner的训练批次大小')
    parser.add_argument('--ppo-epochs', type=int, default=2,
                        help='每批数据在Learner上重复训练的轮数')
    parser.add_argument('--learning-rate', type=float, default=1e-4,
                        help='学习率')

    # 模型与保存
    parser.add_argument('--load-model', type=str, default=None,
                        help='预训练模型路径 (用于初始化 version 0 模型)')
    parser.add_argument('--save-interval', type=int, default=1000,
                        help='每 N 次学习更新发布共享模型并保存检查点；停止时另存最新权重')
    parser.add_argument('--archive-experience', action='store_true',
                        help='直接删除 shared_data/experience 中的旧经验后重新采样，不归档')
    parser.add_argument('--keep-model-versions', type=int, default=20,
                        help='保留本次运行产生的最近 N 个共享模型；之前的模型和定期检查点保留')

    # 日志与监控
    parser.add_argument('--monitor-interval', '--log-interval', dest='monitor_interval',
                        type=float, default=600,
                        help='统一输出速率、PPO 统计并保存 TensorBoard 的间隔 (秒)')
    parser.add_argument('--eval-interval', type=int, default=1800,
                        help='进行实时评估的时间间隔 (秒)')
    parser.add_argument('--eval-games', type=int, default=50,
                        help='每次评估的完整对局数')
    parser.add_argument('--eval-opponent', type=str, default='base5',
                        choices=['random'] + [f'base{i}' for i in range(1, 9)],
                        help='周期性评估使用的规则对手（random 或 base1~base8）')
    parser.add_argument('--use-wandb', action='store_true',
                        help='使用Weights & Biases记录训练')
    parser.add_argument('--wandb-project', type=str, default='guandan-ppo',
                        help='Wandb项目名称')
    parser.add_argument('--wandb-name', type=str, default=None,
                        help='Wandb运行名称 (默认为时间戳)')
    parser.add_argument('--wandb-tags', type=str, default=None,
                        help='Wandb标签，逗号分隔')

    args = parser.parse_args(argv)
    for name in ('num_actors', 'batch_size', 'ppo_epochs', 'total_steps', 'save_interval',
                 'learner_threads', 'max_experience_files', 'keep_model_versions', 'monitor_interval',
                 'eval_games'):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    if args.stop_at is not None and args.stop_at <= time.time():
        parser.error('--stop-at 必须是未来时间')
    return args
