"""
掼蛋PPO训练 - 共享内存版
模型参数和经验数据通过有界共享内存在进程间传递。
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import torch.multiprocessing as mp
import time
import logging
import shutil
from datetime import datetime
import json
import platform
from queue import Empty

# 导入必要组件
#获取当前文件的绝对路径
current_file = os.path.abspath(__file__)
#获取父目录的父目录(上两级目录)
grandparent_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file))))
if grandparent_dir not in sys.path:
    sys.path.insert(0, grandparent_dir)
from guandan_rlcard.envs.guandan_env import GuandanEnv
from guandan_rlcard.baselines.perfectdan.ppo_agent import PPOGuandanAgent, RewardShaper, PPOMemory
from guandan_rlcard.baselines.perfectdan.models import GuandanLSTMPolicyNetwork, GuandanValueNetwork, OptimizedGuandanStateEncoder, PERFECTDAN_STATE_DIM_
from guandan_rlcard.baselines.perfectdan.shared_experience import SharedExperiencePool
from guandan_rlcard.baselines.perfectdan.monitor import TrainingMonitor
from guandan_rlcard.baselines.perfectdan.arguments import parse_args

# 导入规则对手模型用于评估
from guandan_rlcard.baselines.random_agent import RandomAgent
from guandan_rlcard.baselines.rule_based.base1.base1_agent import Base1Agent
from guandan_rlcard.baselines import get_agent_class

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("training.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
# Keep training metrics visible without logging every play, deal, or tribute.
logging.getLogger('guandan').setLevel(logging.WARNING)
logger = logging.getLogger("PPOTrainer")

# 全局停止信号
STOP_SIGNAL = False


class TrainingStopped(Exception):
    """Leave a rollout promptly when the training deadline is reached."""


def stop_requested(config, stop_event=None):
    deadline = config.get('stop_at')
    return (STOP_SIGNAL or (stop_event is not None and stop_event.is_set())
            or (deadline is not None and time.time() >= deadline))


def clear_experience_directory(experience_dir):
    """Delete only the active experience directory inside this workspace."""
    project_root = os.path.realpath(os.curdir)
    expected_shared_root = os.path.join(project_root, 'shared_data')
    shared_root = os.path.realpath('shared_data')
    source = os.path.realpath(experience_dir)
    expected_source = os.path.join(expected_shared_root, 'experience')
    if (os.path.normcase(shared_root) != os.path.normcase(expected_shared_root)
            or os.path.normcase(source) != os.path.normcase(expected_source)
            or os.path.islink(experience_dir)):
        raise ValueError('经验清理路径必须为当前项目的 shared_data/experience，不能指向其他目录')
    shutil.rmtree(source)


def retry_file_operation(operation):
    """Windows can briefly deny replacing or opening a file held by a reader."""
    for attempt in range(20):
        try:
            return operation()
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(min(0.002 * (attempt + 1), 0.05))


def read_metadata_text(path):
    def read():
        with open(path, encoding='utf-8') as stream:
            return stream.read()
    return retry_file_operation(read)


def atomic_torch_save(data, path):
    """Publish complete files so another process never reads a partial write."""
    temporary_path = path + '.tmp'
    torch.save(data, temporary_path)
    retry_file_operation(lambda: os.replace(temporary_path, path))


def atomic_write_text(path, content):
    temporary_path = path + '.tmp'
    with open(temporary_path, 'w', encoding='utf-8') as stream:
        stream.write(content)
    retry_file_operation(lambda: os.replace(temporary_path, path))


def read_training_progress(models_dir):
    version = int(read_metadata_text(os.path.join(models_dir, 'version.txt')).strip())
    progress_path = os.path.join(models_dir, 'progress.json')
    updates = version
    if os.path.exists(progress_path):
        updates = max(version, int(json.loads(read_metadata_text(progress_path))['updates']))
    return {'updates': updates, 'model_version': version}


def training_logger(name):
    """Use the root console/file handlers once per record."""
    child_logger = logging.getLogger(name)
    child_logger.setLevel(logging.INFO)
    return child_logger


class SharedModelParameters:
    """Synchronize actor weights in RAM, independently of checkpoint writes."""
    def __init__(self, state_dict, version):
        self.lock = mp.Lock()
        self.version = mp.Value('q', version, lock=False)
        self.saved_version = mp.Value('q', version, lock=False)
        self.parameters = {
            key: {name: tensor.detach().cpu().clone().share_memory_()
                  for name, tensor in values.items()}
            for key, values in state_dict.items()
            if key.startswith(('policy_player', 'value_player'))}

    def publish(self, agents, version):
        with self.lock, torch.no_grad():
            for seat, agent in agents.items():
                for kind, network in (('policy', agent.policy_network), ('value', agent.value_network)):
                    for name, tensor in network.state_dict().items():
                        self.parameters[f'{kind}_player{seat}'][name].copy_(tensor.detach().cpu())
            self.version.value = version

    def load_into(self, agents, current_version):
        with self.lock:
            version = self.version.value
            if version <= current_version:
                return current_version
            for agent in agents:
                seat = agent.player_id
                agent.policy_network.load_state_dict(self.parameters[f'policy_player{seat}'])
                agent.value_network.load_state_dict(self.parameters[f'value_player{seat}'])
            return version

    def mark_saved(self, version):
        with self.lock:
            self.saved_version.value = version

    def get_progress(self):
        with self.lock:
            return {'updates': self.version.value, 'model_version': self.saved_version.value}

# 独立进程函数 - 工作进程
def run_worker_standalone(worker_id, models_dir, experience_dir, config_path,
                          device='cpu', stop_event=None, shared_parameters=None, experience_pool=None,
                          monitor=None):
    """完全独立的工作进程函数"""
    # 配置日志
    logger = training_logger(f"Worker-{worker_id}")
    
    # 加载配置
    with open(config_path, 'r') as f:
        config = json.load(f)
    config['actor_device'] = device
    torch.set_num_threads(1)
    
    # 设置种子
    seed = config.get('seed', 42) + worker_id
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # 创建独立的工作进程实例
    worker = StandaloneWorker(
        worker_id=worker_id,
        models_dir=models_dir,
        experience_dir=experience_dir,
        config=config,
        logger=logger
    )
    worker.stop_event = stop_event
    worker.shared_parameters = shared_parameters
    worker.experience_pool = experience_pool
    worker.monitor = monitor
    
    # 运行工作循环
    try:
        worker.run()
    except Exception as e:
        logger.error(f"工作进程错误: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise
    finally:
        if experience_pool is not None:
            experience_pool.close()

# 独立进程函数 - 学习进程
def run_learner_standalone(learner_id, models_dir, experience_dir, config_path,
                           stop_event=None, shared_parameters=None, experience_pool=None,
                           monitor=None):
    """完全独立的学习者进程函数"""
    # 配置日志
    logger = training_logger(f"Learner-{learner_id}")
    
    # 加载配置
    with open(config_path, 'r') as f:
        config = json.load(f)
    torch.set_num_threads(config.get('learner_threads', 1))
    
    # 设置种子
    seed = config.get('seed', 42) + 500 + learner_id
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # 创建独立的学习者实例
    learner = StandaloneLearner(
        learner_id=learner_id,
        models_dir=models_dir,
        experience_dir=experience_dir,
        config=config,
        logger=logger
    )
    learner.stop_event = stop_event
    learner.shared_parameters = shared_parameters
    learner.experience_pool = experience_pool
    learner.monitor = monitor
    
    # 运行学习循环
    try:
        learner.run()
    except Exception as e:
        logger.error(f"学习进程错误: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise
    finally:
        if experience_pool is not None:
            experience_pool.close()

class StandaloneWorker:
    def should_stop(self):
        return stop_requested(getattr(self, 'config', {}), getattr(self, 'stop_event', None))

    def __init__(self, worker_id, models_dir, experience_dir, config, logger=None):
        self.worker_id = worker_id
        self.models_dir = models_dir
        self.experience_dir = experience_dir
        self.config = config
        self.verbose = (worker_id == 0)
        
        if logger:
            self.logger = logger
        else:
            self.logger = training_logger(f"Worker-{worker_id}")
        
        self.logger.info(f"工作进程初始化中...")
        
        seed = config.get('seed', 42) + worker_id
        self.set_seed(seed)
        
        # 设置设备 - 直接使用分配到的设备
        self.device = self.config.get('actor_device', 'cpu')
        self.logger.info(f"工作进程使用设备: {self.device}")
        
        self.env = self.create_environment()
        self.agents = self.create_agents()
        self.env.set_agents(self.agents)
        
        self.current_version = -1
        self.stats = {"episodes": 0, "steps": 0, "wins_team0": 0, "wins_team1": 0}
        self.experience_batch_id = 0

    def set_seed(self, seed):
        """设置随机种子"""
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    
    def create_environment(self):
        """创建掼蛋环境，添加observe方法支持"""
        env = GuandanEnv({
            'seed': self.config.get('seed', 42) + self.worker_id,
            'allow_step_back': True
        })
        
        # 修改环境的step方法，支持observe调用
        original_step = env.step
        
        def step_with_observe(self, action, use_raw=False):
            """Modified step method that supports observe call"""
            if worker.should_stop():
                raise TrainingStopped()
            try:
                # Get current player
                player_id = self.game.get_player_id()
                agent = worker.agents[player_id]
                
                # Execute action
                result = original_step(action, use_raw)
                
                # Handle the result based on the expected format
                if isinstance(result, tuple) and len(result) == 2:
                    next_state, next_player_id = result
                else:
                    worker.logger.error(f"Unexpected result format from step: {result}")
                    return result
                
                # Trick rewards belong to every participant, including the
                # player who led before the three closing passes.
                observers = worker.agents if next_state.get('round_completed') else [agent]
                for observer in observers:
                    if hasattr(observer, 'observe'):
                        observer.observe(next_state)
                
                return result
            except TrainingStopped:
                raise
            except Exception as e:
                worker.logger.error(f"Error in step_with_observe: {e}")
                raise
        
        # 替换环境的step方法
        import types
        worker = self
        env.step = types.MethodType(step_with_observe, env)
        
        return env
    
    def create_agents(self):
        """创建智能体"""
        agents = []
        
        for player_id in range(4):
            agent = PPOGuandanAgent(
                player_id=player_id,
                np_random=np.random.RandomState(self.config.get('seed', 42) + self.worker_id + player_id),
                state_dim=PERFECTDAN_STATE_DIM_,
                action_dim=143,
                abstract_action_dim=336,
                perfect_info_dim=165,
                device=self.device,
                verbose=False
            )
            
            # 设置训练模式
            agent.train_mode = True
            
            # 设置奖励整形器
            agent.reward_shaper = RewardShaper(
                play_diff_factor=self.config.get('play_diff_factor', 0.1),
                win_reward=self.config.get('win_reward', 2.0),
                lose_reward=self.config.get('lose_reward', -2.0),
                fine_tuning=self.config.get('fine_tune', False),
                verbose=False
            )

            # A match contains many deals. Publish each completed trajectory
            # before the actor's bounded memory can wrap around.
            original_on_end = agent.on_episode_end
            def publish_deal(final_state, winner_team, current_agent=agent,
                             on_end=original_on_end):
                on_end(final_state, winner_team)
                count = len(current_agent.memory)
                if self.save_experiences(current_agent.player_id, current_agent.memory):
                    self.stats['steps'] += count
                    current_agent.memory.clear()
                if current_agent.player_id == 3:
                    self.update_agent_parameters()
            agent.on_episode_end = publish_deal
            
            agents.append(agent)
        
        # 输出调试信息
        if self.worker_id == 0:  # 只在worker 0上输出调试信息
            self.logger.debug(f"Worker {self.worker_id} 创建了 {len(agents)} 个智能体")
            self.logger.debug(f"Player 0 verbose: {agents[0].verbose}")
            self.logger.debug(f"Player 0 train_mode: {agents[0].train_mode}")
            self.logger.debug(f"Player 0 reward_shaper.verbose: {agents[0].reward_shaper.verbose}")
        
        return agents
    
    def update_agent_parameters(self):
        """更新智能体参数，优先从共享内存加载"""
        shared_parameters = getattr(self, 'shared_parameters', None)
        if shared_parameters is not None:
            version = shared_parameters.load_into(self.agents, self.current_version)
            changed = version > self.current_version
            self.current_version = version
            return changed
        # 检查版本文件
        version_file = os.path.join(self.models_dir, "version.txt")
        if not os.path.exists(version_file):
            return False
        
        # 读取当前版本
        latest_version = int(read_metadata_text(version_file).strip())
        
        if latest_version > self.current_version:
            self.logger.debug(f"更新参数版本: {self.current_version} -> {latest_version}")
            
            # 加载模型
            models_path = os.path.join(self.models_dir, f"models_v{latest_version}.pt")
            if os.path.exists(models_path):
                try:
                    state_dict = torch.load(models_path, map_location=self.device, weights_only=False)
                    
                    # 更新每个智能体
                    for agent in self.agents:
                        if f'policy_player{agent.player_id}' in state_dict:
                            agent.policy_network.load_state_dict(state_dict[f'policy_player{agent.player_id}'])
                        
                        if f'value_player{agent.player_id}' in state_dict:
                            agent.value_network.load_state_dict(state_dict[f'value_player{agent.player_id}'])
                    
                    self.current_version = latest_version
                    return True
                except Exception as e:
                    self.logger.error(f"加载模型时发生错误: {e}")
            
        return False
    
    def save_experiences(self, player_id, memory):
        """Publish one completed trajectory through the shared-memory pool."""
        if len(memory) == 0 or self.should_stop():
            return False
        data = {
            'player_id': player_id,
            'states': memory.states[:memory.size],
            'perfect_info': memory.perfect_info[:memory.size] if memory.perfect_info is not None else None,
            'actions': memory.actions[:memory.size],
            'log_probs': memory.log_probs[:memory.size],
            'vals': memory.vals[:memory.size],
            'rewards': memory.rewards[:memory.size],
            'dones': memory.dones[:memory.size],
            'raw_states': memory.raw_states[:memory.size],
            'action_features': [memory.action_features_data.get(i, []) for i in range(memory.size)],
            'history_states': [memory.history_states_data.get(i) for i in range(memory.size)],
            'action_masks': memory.action_masks[:memory.size] if memory.action_masks is not None else None,
            'initial_policy_hidden': [memory.initial_policy_hidden_data.get(i) for i in range(memory.size)],
            'initial_value_hidden': [memory.initial_value_hidden_data.get(i) for i in range(memory.size)],
            'policy_version': getattr(self, 'current_version', 0),
            'observation_schema': 3,
        }
        published = self.experience_pool.put(data, should_stop=self.should_stop)
        monitor = getattr(self, 'monitor', None)
        if published and monitor is not None:
            monitor.record_worker_samples(len(memory))
        return published

    def run(self, num_episodes=None):
        """Collect experiences; the engine calls on_episode_end once per deal."""
        episode_count = 0
        while not self.should_stop():
            if num_episodes is not None and episode_count >= num_episodes:
                break
            self.update_agent_parameters()
            for agent in self.agents:
                agent.set_training_phase(self.current_version, self.config.get('total_steps', 1000000))
                agent.reset()
                agent.train_mode = True
            try:
                self.env.run(is_training=True)
            except TrainingStopped:
                break
            winner_team = self.env.game.winner_team
            experience_count = 0
            for agent in self.agents:
                experience_count += len(agent.memory)
                self.save_experiences(agent.player_id, agent.memory)
                agent.memory.clear()
            self.stats['episodes'] += 1
            self.stats['steps'] += experience_count
            if winner_team is not None:
                self.stats[f'wins_team{winner_team}'] += 1
            self.logger.debug(
                'Worker %s | Episodes: %s | Samples: %s',
                self.worker_id, self.stats['episodes'], self.stats['steps'])
            episode_count += 1
        return self.stats

class StandaloneLearner:
    """Train the same PPO agents used for collection, without duplicate networks."""
    def should_stop(self):
        return stop_requested(self.config, getattr(self, 'stop_event', None))

    def __init__(self, learner_id, models_dir, experience_dir, config, logger=None):
        self.learner_id = learner_id
        self.models_dir = models_dir
        self.experience_dir = experience_dir
        self.config = config
        self.logger = logger or logging.getLogger(f'Learner-{learner_id}')
        requested_device = str(config.get('training_device', 'cpu'))
        self.device = 'cpu' if requested_device == 'cpu' or not torch.cuda.is_available() else f'cuda:{requested_device}'
        self.logger.info('Learner 使用设备: %s', self.device)
        batch_size = config.get('batch_size', 1024)
        self.agents = {}
        # PPO surrogate losses are not comparable across batches; keep the configured LR by default.
        for player_id in range(4):
            agent = PPOGuandanAgent(
                player_id, np.random.RandomState(config.get('seed', 42) + player_id),
                device=self.device, lr=config.get('learning_rate', 3e-4),
                use_lr_scheduler=config.get('use_lr_scheduler', False))
            agent.memory = PPOMemory(
                batch_size=batch_size, max_size=max(4000, batch_size),
                gamma=config.get('gamma', 0.99), gae_lambda=config.get('gae_lambda', 0.95),
                device=self.device)
            agent.steps_per_update = batch_size
            agent.n_epochs = config.get('ppo_epochs', 4)
            agent.should_stop = self.should_stop
            self.agents[player_id] = agent
        self.policy_networks = {i: a.policy_network for i, a in self.agents.items()}
        self.value_networks = {i: a.value_network for i, a in self.agents.items()}
        self.memories = {i: a.memory for i, a in self.agents.items()}
        self.stats = {'updates': 0, 'samples_processed': 0}
        self.current_version = 0
        self.load_initial_models()
        self.start_version = self.current_version
        self.published_models = []
        self.publish_progress()

    def load_initial_models(self):
        version_file = os.path.join(self.models_dir, 'version.txt')
        self.current_version = int(read_metadata_text(version_file).strip())
        models_path = os.path.join(self.models_dir, f'models_v{self.current_version}.pt')
        state_dict = torch.load(models_path, map_location=self.device, weights_only=False)
        for player_id, agent in self.agents.items():
            agent.policy_network.load_state_dict(state_dict[f'policy_player{player_id}'])
            agent.value_network.load_state_dict(state_dict[f'value_player{player_id}'])
        self.stats['updates'] = self.current_version
        self.logger.info('加载模型: %s', models_path)

    def save_models(self):
        state_dict = {}
        for player_id, agent in self.agents.items():
            state_dict[f'policy_player{player_id}'] = agent.policy_network.state_dict()
            state_dict[f'value_player{player_id}'] = agent.value_network.state_dict()
        version = self.stats['updates']
        models_path = os.path.join(self.models_dir, f'models_v{version}.pt')
        atomic_torch_save(state_dict, models_path)
        atomic_write_text(os.path.join(self.models_dir, 'version.txt'), str(version))
        self.current_version = version
        shared_parameters = getattr(self, 'shared_parameters', None)
        if shared_parameters is not None:
            shared_parameters.mark_saved(version)
        self.published_models.append(models_path)
        keep = self.config.get('keep_model_versions', 20)
        while keep > 0 and len(self.published_models) > keep:
            # Only remove temporary model versions produced in this run.
            obsolete = self.published_models.pop(0)
            models_root = os.path.realpath(self.models_dir)
            if os.path.dirname(os.path.realpath(obsolete)) != models_root:
                raise ValueError('模型清理路径超出 models 目录')
            os.remove(obsolete)
        self.logger.info('模型已保存，版本: %s', self.current_version)
        return self.current_version

    def publish_progress(self):
        if getattr(self, 'shared_parameters', None) is not None and self.stats['updates'] != self.current_version:
            return
        progress = {'updates': self.stats['updates'], 'model_version': self.current_version}
        atomic_write_text(os.path.join(self.models_dir, 'progress.json'), json.dumps(progress))

    def experience_batches(self):
        for index in range(32):
            if self.should_stop():
                return
            try:
                yield self.experience_pool.get(timeout=0.1 if index == 0 else 0)
            except Empty:
                return

    def collect_and_process_experiences(self):
        total_processed = 0
        for data in self.experience_batches():
            player_id = data['player_id']
            if getattr(self, 'shared_parameters', None) is not None:
                source_version = data.get('policy_version')
                if (data.get('observation_schema') != 3 or source_version is None
                        or source_version > self.stats['updates']
                        or self.stats['updates'] - source_version > 8):
                    self.stats['stale_batches_dropped'] = self.stats.get('stale_batches_dropped', 0) + 1
                    continue
            memory = self.agents[player_id].memory
            completed = True
            for i in range(len(data['actions'])):
                if self.should_stop() or self.stats['updates'] >= self.config.get('total_steps', 1000000):
                    completed = False
                    break
                if len(memory) == memory.max_size:
                    self.update_all_policies()
                    if self.should_stop():
                        completed = False
                        break
                def tensor(value):
                    return None if value is None else torch.as_tensor(value, device=self.device)
                def hidden(values):
                    return None if values is None else tuple(tensor(value) for value in values)
                memory.store(
                    state=tensor(data['states'][i]).unsqueeze(0),
                    history_state=tensor(data['history_states'][i]),
                    action=data['actions'][i], log_prob=data['log_probs'][i],
                    val=data['vals'][i], reward=data['rewards'][i], done=data['dones'][i],
                    raw_state=data['raw_states'][i],
                    perfect_info=tensor(data['perfect_info'][i]).unsqueeze(0) if data['perfect_info'] is not None else None,
                    action_mask=tensor(data['action_masks'][i]).unsqueeze(0) if data.get('action_masks') is not None else None,
                    action_features=[tensor(value) for value in data['action_features'][i]],
                    initial_policy_hidden=hidden(data['initial_policy_hidden'][i]),
                    initial_value_hidden=hidden(data['initial_value_hidden'][i]))
                total_processed += 1
            if not completed:
                break
            if any(len(agent.memory) >= getattr(agent, 'steps_per_update', getattr(agent.memory, 'batch_size', 1024))
                   for agent in self.agents.values()):
                break
        self.stats['samples_processed'] += total_processed
        return total_processed

    def update_all_policies(self):
        if self.should_stop() or self.stats['updates'] >= self.config.get('total_steps', 1000000):
            return False
        results = {}
        for player_id, agent in self.agents.items():
            if self.should_stop():
                break
            if len(agent.memory) >= agent.steps_per_update:
                agent.set_training_phase(self.stats['updates'], self.config.get('total_steps', 1000000))
                stats = agent.update_policy()
                if stats is not None:
                    results[player_id] = stats
        if not results:
            return False
        self.stats['updates'] += 1
        shared_parameters = getattr(self, 'shared_parameters', None)
        if shared_parameters is not None:
            shared_parameters.publish(self.agents, self.stats['updates'])
        monitor = getattr(self, 'monitor', None)
        if monitor is not None:
            monitor.record_update(self.stats['updates'], results)
        if self.stats['updates'] % self.config.get('save_interval', 20) == 0:
            self.save_models()
        self.publish_progress()
        return True

    def run(self):
        try:
            while not self.should_stop() and self.stats['updates'] < self.config.get('total_steps', 1000000):
                processed = self.collect_and_process_experiences()
                if processed:
                    self.update_all_policies()
        finally:
            if self.stats['updates'] > self.current_version:
                self.save_models()
                self.publish_progress()

class SimpleTrainingSystem:
    """训练系统实现 - 使用共享内存通信"""
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger("TrainingSystem")
        self.set_seed(config.get('seed', 42))
        self.processes = []
        self.stop_event = mp.Event()
        
        # --- 解析设备分配 ---
        self.actor_gpu_ids = []
        self.learner_device_str = 'cpu'

        # 1. 解析 Learner 设备
        training_device_arg = str(self.config.get('training_device', 'cpu')).lower()
        if training_device_arg != 'cpu' and torch.cuda.is_available():
            self.learner_device_str = f"cuda:{training_device_arg}"
        else:
            self.learner_device_str = 'cpu'
        self.logger.info(f"Learner 将使用设备: {self.learner_device_str}")

        # 2. 解析 Actor 设备
        num_actor_devices = self.config.get('num_actor_devices', 0)
        if num_actor_devices > 0 and torch.cuda.is_available():
            all_gpu_devices_str = self.config.get('gpu_devices', '0').split(',')
            all_gpu_ids = [int(gid.strip()) for gid in all_gpu_devices_str]
            
            learner_gpu_id = -1
            if 'cuda' in self.learner_device_str:
                learner_gpu_id = int(self.learner_device_str.split(':')[-1])
            
            available_for_actors = [gid for gid in all_gpu_ids if gid != learner_gpu_id]
            
            if len(available_for_actors) < num_actor_devices:
                raise ValueError(
                    f"请求了 {num_actor_devices} 个 Actor GPU，但排除了 Learner GPU ({learner_gpu_id}) 后只剩下 "
                    f"{len(available_for_actors)} 个可用: {available_for_actors}。"
                )
            
            self.actor_gpu_ids = available_for_actors[:num_actor_devices]
            self.logger.info(f"Actors 将使用 {len(self.actor_gpu_ids)} 个 GPU: {self.actor_gpu_ids}")
        else:
            self.logger.info("Actors 将使用 CPU。")

        self.models_dir = os.path.join('shared_data', 'models')
        self.experience_dir = os.path.join('shared_data', 'experience')
        self.config_path = os.path.join('shared_data', 'config.json')
        os.makedirs(self.models_dir, exist_ok=True)
        if self.config.get('load_model') and os.path.exists(os.path.join(self.models_dir, 'version.txt')):
            raise ValueError('shared_data 已有模型。请在新的工作目录中使用 --load-model 初始化训练。')
        if self.config.get('archive_experience') and os.path.isdir(self.experience_dir):
            clear_experience_directory(self.experience_dir)
            self.logger.info('旧经验已删除：%s；将采集新的训练样本。', self.experience_dir)
        os.makedirs(self.experience_dir, exist_ok=True)
        with open(self.config_path, 'w', encoding='utf-8') as stream:
            json.dump(self.config, stream, ensure_ascii=False, indent=2)
        if not os.path.exists(os.path.join(self.models_dir, 'version.txt')):
            self.save_initial_model(self.models_dir)
        version = int(read_metadata_text(os.path.join(self.models_dir, 'version.txt')).strip())
        self.monitor = TrainingMonitor(version=version)
        atomic_write_text(os.path.join(self.models_dir, 'progress.json'),
                          json.dumps({'updates': version, 'model_version': version}))
        self.setup_wandb()
        self.logger.info("训练系统初始化完成")
    
    def set_seed(self, seed):
        """设置随机种子"""
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    
    def setup_wandb(self):
        """设置wandb"""
        self.use_wandb = self.config.get('use_wandb', False)
        
        if self.use_wandb:
            # 尝试导入wandb
            try:
                import wandb
                
                # 准备wandb配置
                wandb_config = {
                    'project': self.config.get('wandb_project', 'guandan-ppo'),
                    'name': self.config.get('wandb_name', f"train-{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
                    'tags': self.config.get('wandb_tags', '').split(',') if self.config.get('wandb_tags') else [],
                    'config': self.config
                }
                
                # 初始化wandb
                wandb.init(**wandb_config)
                self.logger.info(f"Wandb已初始化: {wandb_config['name']}")
                
                self.wandb = wandb
            except ImportError:
                self.logger.warning("Wandb不可用，将仅保存到本地文件")
                self.use_wandb = False
                self.wandb = None
        else:
            self.wandb = None

    def run_periodic_evaluation(self):
        """Evaluate current learner weights against the configured rule opponent."""
        evaluation_frame = self.monitor.get_metrics()['frame']
        opponent_name = self.config.get('eval_opponent', 'base5')
        opponent_cls = get_agent_class(opponent_name)
        self.logger.info('开始周期性评估 (对手: %s)...', opponent_name)
        agents = []
        for seat in range(4):
            random_state = np.random.RandomState(999 + seat)
            if seat % 2:
                agent = opponent_cls(seat, random_state)
            else:
                agent = PPOGuandanAgent(seat, random_state, device='cpu')
                agent.train_mode = False
                agent.policy_network.eval()
                agent.value_network.eval()
            agents.append(agent)
        policy_agents = [agents[0], agents[2]]
        shared_parameters = getattr(self, 'shared_parameters', None)
        if shared_parameters is not None:
            version = shared_parameters.load_into(policy_agents, -1)
        else:
            version = int(read_metadata_text(os.path.join(self.models_dir, 'version.txt')).strip())
            checkpoint = torch.load(os.path.join(self.models_dir, f'models_v{version}.pt'),
                                    map_location='cpu', weights_only=False)
            for agent in policy_agents:
                agent.policy_network.load_state_dict(checkpoint[f'policy_player{agent.player_id}'])
                agent.value_network.load_state_dict(checkpoint[f'value_player{agent.player_id}'])
        env = GuandanEnv({'seed': 999})
        env.set_agents(agents)

        # —— 动作分布统计：评估时记录 PPO agent 实际选择的动作类型 ——
        action_stats = {}
        for agent in policy_agents:
            original_step = agent.step
            def make_step_wrapper(orig_step, stats_dict, seat_id):
                def wrapped_step(state):
                    action = orig_step(state)
                    if isinstance(action, list) and len(action) > 0:
                        action_type = action[0]
                        key = f'P{seat_id}_{action_type}'
                        stats_dict[key] = stats_dict.get(key, 0) + 1
                    return action
                return wrapped_step
            agent.step = make_step_wrapper(original_step, action_stats, agent.player_id)

        games = self.config.get('eval_games', 5)
        wins = 0
        deal_wins = total_deals = 0
        payoffs = []
        for _ in range(games):
            for agent in agents:
                agent.reset()
            _, game_payoffs = env.run(is_training=False)
            payoffs.append(float(np.mean([game_payoffs[0], game_payoffs[2]])))
            wins += env.game.winner_team == 0
            deal_wins += env.game.gwin[0]
            total_deals += sum(env.game.gwin)

        # 打印动作分布
        if action_stats:
            total_actions = sum(action_stats.values())
            dist_str = ', '.join(f'{k}={v}({v/total_actions*100:.1f}%)'
                                 for k, v in sorted(action_stats.items(), key=lambda x: -x[1]))
            self.logger.info('评估动作分布: %s', dist_str)

        win_rate = wins / games
        deal_win_rate = deal_wins / total_deals if total_deals else 0.0
        self.logger.info(
            '评估完成 (版本 %s): 对抗 %s 整场胜率 = %.4f (%s/%s), 小局胜率 = %.4f (%s/%s)',
            version, opponent_name, win_rate, wins, games, deal_win_rate, deal_wins, total_deals)
        self.monitor.write_metrics({f'eval/win_rate_vs_{opponent_name}': win_rate,
                                    f'eval/mean_payoff_vs_{opponent_name}': float(np.mean(payoffs)),
                                    f'eval/deal_win_rate_vs_{opponent_name}': deal_win_rate}, evaluation_frame)

    def save_initial_model(self, models_dir):
        """保存初始模型到共享目录"""
        # 获取参数
        params = {}
        for player_id in range(4):
            # 策略网络
            # FIX: 提供所有必需的参数，与 Learner 和 Agent 中的定义保持一致
            policy_net = GuandanLSTMPolicyNetwork(
                state_dim=PERFECTDAN_STATE_DIM_,
                action_feature_dim=143,
                abstract_action_dim=336,
                lstm_hidden_dim=256,
                ff_hidden_dim=512,
                num_lstm_layers=2,
                device='cpu'  # 初始模型总是在CPU上创建
            )
            
            # 价值网络
            # FIX: 提供所有必需的参数
            value_net = GuandanValueNetwork(
                state_dim=PERFECTDAN_STATE_DIM_,
                perfect_info_dim=165,
                lstm_hidden_dim=256,
                ff_hidden_dim=512,
                num_lstm_layers=2,
                device='cpu'  # 初始模型总是在CPU上创建
            )
            
            params[f'policy_player{player_id}'] = policy_net.state_dict()
            params[f'value_player{player_id}'] = value_net.state_dict()
        
        # Accept both single-agent and four-seat training checkpoints.
        model_path = self.config.get('load_model')
        if model_path:
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            if 'policy_network_state_dict' in checkpoint and 'value_network_state_dict' in checkpoint:
                for player_id in range(4):
                    params[f'policy_player{player_id}'] = checkpoint['policy_network_state_dict']
                    params[f'value_player{player_id}'] = checkpoint['value_network_state_dict']
            elif all(f'{kind}_player{i}' in checkpoint for kind in ('policy', 'value') for i in range(4)):
                params = {key: checkpoint[key] for key in params}
            else:
                raise ValueError(f'不支持的模型检查点格式: {model_path}')
        atomic_torch_save(params, os.path.join(models_dir, 'models_v0.pt'))
        atomic_write_text(os.path.join(models_dir, 'version.txt'), '0')
        self.logger.info('模型参数已初始化')

    def start_workers(self):
        num_actors = self.config.get('num_actors', 2)
        self.logger.info('启动 %s 个 Actor 进程...', num_actors)
        shared_parameters = self.get_shared_parameters()
        experience_pool = self.get_experience_pool()
        for actor_id in range(num_actors):
            device = f'cuda:{self.actor_gpu_ids[actor_id % len(self.actor_gpu_ids)]}' if self.actor_gpu_ids else 'cpu'
            process = mp.Process(
                target=run_worker_standalone,
                args=(actor_id, self.models_dir, self.experience_dir, self.config_path, device,
                      self.stop_event, shared_parameters, experience_pool, self.monitor),
                daemon=True)
            process.start()
            self.processes.append(process)

    def start_learner(self):
        self.logger.info('启动 Learner 进程...')
        process = mp.Process(
            target=run_learner_standalone,
            args=(0, self.models_dir, self.experience_dir, self.config_path, self.stop_event,
                  self.get_shared_parameters(), self.get_experience_pool(), self.monitor),
            daemon=True)
        process.start()
        self.learner_process = process
        self.processes.append(process)

    def get_shared_parameters(self):
        if not hasattr(self, 'shared_parameters'):
            version = int(read_metadata_text(os.path.join(self.models_dir, 'version.txt')).strip())
            checkpoint = torch.load(os.path.join(self.models_dir, f'models_v{version}.pt'),
                                    map_location='cpu', weights_only=False)
            self.shared_parameters = SharedModelParameters(checkpoint, version)
        return self.shared_parameters

    def get_experience_pool(self):
        if not hasattr(self, 'experience_pool'):
            self.experience_pool = SharedExperiencePool(
                max_messages=self.config.get('max_experience_files', 128),
                context=mp.get_context('spawn'))
        return self.experience_pool

    def current_progress(self):
        shared_parameters = getattr(self, 'shared_parameters', None)
        return (shared_parameters.get_progress() if shared_parameters is not None
                else read_training_progress(self.models_dir))

    def get_monitor_status(self):
        pool = getattr(self, 'experience_pool', None)
        return {'model_version': self.current_progress()['model_version'],
                'pending_experiences': pool.qsize() if pool is not None else 0}
    
    def save_checkpoint(self, custom_path=None):
        """保存当前模型检查点到指定路径"""
        # 获取当前模型路径
        models_dir = os.path.join("shared_data", "models")
        version_file = os.path.join(models_dir, "version.txt")
        
        if os.path.exists(version_file):
            version = int(read_metadata_text(version_file).strip())
            
            models_src = os.path.join(models_dir, f"models_v{version}.pt")
            
            if os.path.exists(models_src):
                # 确定保存路径
                if custom_path is None:
                    checkpoint_dir = "checkpoints"
                    os.makedirs(checkpoint_dir, exist_ok=True)
                    custom_path = os.path.join(checkpoint_dir, f"checkpoint_v{version}.pt")
                else:
                    # 确保自定义路径的目录存在
                    checkpoint_dir = os.path.dirname(custom_path)
                    if checkpoint_dir:  # 如果路径包含目录部分
                        os.makedirs(checkpoint_dir, exist_ok=True)
                
                # 复制模型文件
                import shutil
                shutil.copy2(models_src, custom_path)
                
                self.logger.info(f"检查点已保存到 {custom_path}")
                
                # 如果启用，保存到wandb
                if self.use_wandb and self.wandb:
                    self.wandb.save(custom_path)
                
                return custom_path
        
        self.logger.warning("无法保存检查点，找不到当前模型")
        return None
    
    def run(self):
        """Monitor actual learner updates and always stop child processes."""
        start_time = time.time()
        eval_interval = self.config.get('eval_interval', 0)
        save_interval = self.config.get('save_interval', 20)
        monitor_interval = self.config.get('monitor_interval', self.config.get('log_interval', 60))
        target = self.config.get('total_steps', 1000000)
        last_checkpoint = read_training_progress(self.models_dir)['model_version']
        last_eval = start_time
        self.monitor.start(monitor_interval, self.stop_event, self.get_monitor_status,
                           logger=self.logger, wandb=self.wandb if self.use_wandb else None)
        try:
            self.start_workers()
            self.start_learner()
            self.logger.info('开始训练，目标学习更新次数: %s', target)
            while True:
                if stop_requested(self.config, self.stop_event):
                    self.logger.info('收到停止信号或已到停止时间，正在保存并停止训练。')
                    break
                progress = self.current_progress()
                version = progress['model_version']
                if version > last_checkpoint and version % save_interval == 0:
                    self.save_checkpoint()
                    last_checkpoint = version
                if progress['updates'] >= target:
                    self.logger.info('已达到 %s 次学习更新，训练完成。', progress['updates'])
                    break
                if not all(process.is_alive() for process in self.processes):
                    raise RuntimeError('一个或多个训练子进程意外终止，请查看上方的错误日志。')
                now = time.time()
                if eval_interval > 0 and now - last_eval >= eval_interval:
                    self.run_periodic_evaluation()
                    last_eval = now
                time.sleep(0.5)
        except KeyboardInterrupt:
            self.logger.info('训练被用户手动中断。')
        finally:
            self.stop_event.set()
            self.monitor.stop()
            learner = getattr(self, 'learner_process', None)
            ordered_processes = ([learner] if learner is not None else []) + [
                process for process in self.processes if process is not learner]
            forced_shutdown = False
            for process in ordered_processes:
                process.join(timeout=30 if process is learner else 2)
                if process.is_alive():
                    self.logger.warning('子进程未及时停止，保存最近一次已发布的模型。')
                    forced_shutdown = True
                    process.terminate()
                    process.join(timeout=5)
            try:
                try:
                    if not forced_shutdown:
                        self.monitor.log_metrics()
                finally:
                    self.save_checkpoint(os.path.join('checkpoints', 'final_checkpoint.pt'))
            finally:
                try:
                    self.monitor.close()
                finally:
                    pool = getattr(self, 'experience_pool', None)
                    if pool is not None:
                        pool.close()
                        pool.unlink()
            self.logger.info('训练结束，总用时: %.1f 秒', time.time() - start_time)
            if self.use_wandb and self.wandb:
                self.wandb.finish()


def set_seed(seed=42):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def main():
    """主函数，负责解析参数和启动训练系统"""
    args = parse_args()
    config = vars(args)
    
    set_seed(args.seed)
    print(f'开始训练，学习设备: {args.training_device}, Actor 进程数: {args.num_actors}')

    try:
        # 确保共享数据目录存在
        os.makedirs("shared_data", exist_ok=True)
        
        
        # 创建并运行训练系统
        training_system = SimpleTrainingSystem(config)
        training_system.run()

    except KeyboardInterrupt:
        print("训练被用户中断")
        global STOP_SIGNAL
        STOP_SIGNAL = True
    except Exception as e:
        print(f"训练出错: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    # Windows多进程特殊处理
    if os.name == 'nt':  # Windows系统
        mp.freeze_support()
    else:
        # 主进程会初始化 CUDA；子进程必须使用 spawn，不能继承父进程的 CUDA 状态。
            mp.set_start_method('spawn', force=True)
    
    main()
