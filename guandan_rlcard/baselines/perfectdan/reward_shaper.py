import logging


class RewardShaper:
    """
    辅助 PPOAgent 管理奖励计算相关的状态和逻辑。
    主要负责存储轮次信息（如动作历史、手牌）、局末奖励计算的框架，以及训练阶段的标记。
    具体的轮次奖励组件（首出、出牌差、完美）的计算逻辑在Agent类中。
    """
    def __init__(self, config=None, **kwargs):
        """
        初始化RewardShaper。
        参数:
            config (dict, optional): 包含基础奖励值（如胜利/失败奖励）的配置字典。
            verbose (bool): 是否输出RewardShaper自身的详细日志。
            fine_tuning (bool): 是否处于微调模式。
        """
        self.config = config or {}
        for key, value in kwargs.items(): self.config[key] = value
        
        # 从配置中读取基础奖励值
        self.win_reward = self.config.get('win_reward', 2.0)
        self.lose_reward = self.config.get('lose_reward', -2.0)
        # 头游的队友（二游）接风时，给头游叠加的额外小奖励。
        # 用途：头游提前出完牌后不再产生轮次奖励，末步终局奖励偏低；
        # 这里补一点，抬高头游的整体回报。
        self.jiefeng_bonus = self.config.get('jiefeng_bonus', 0.2)

        self.team_rank_rewards = {
            # key是0索引的排名元组, value是奖励值
            (0, 1): self.config.get('team_rank_12_reward', 3.0),  # 团队包揽冠亚军
            (0, 2): self.config.get('team_rank_13_reward', 2.0),  # 团队获得第1、3名
            (0, 3): self.config.get('team_rank_14_reward', 1.0),  # 团队获得第1、4名
            (1, 2): self.config.get('team_rank_23_reward', -1.0), # 团队获得第2、3名
            (1, 3): self.config.get('team_rank_24_reward', -2.0), # 团队获得第2、4名
            (2, 3): self.config.get('team_rank_34_reward', -3.0)  # 团队包揽三四名
        }

        #self.quick_win_bonus = self.config.get('quick_win_bonus', 1.0) # 快速胜利的额外奖励
        
        self.verbose = self.config.get('verbose', False) 
        self.fine_tuning = self.config.get('fine_tuning', False)
        
        self.logger = logging.getLogger('reward_shaper_global') 
        if self.verbose and not self.logger.handlers: 
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - RewardShaper - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
        
        self.action_history = [] # 由Agent的observe方法填充，用于追踪一轮内的动作
        self.turn_count = 0      # 全局轮次计数，由Agent同步
        self.total_rewards = {0:0.0, 1:0.0, 2:0.0, 3:0.0} # 每个Agent实例追踪自己视角的各玩家累计奖励

        # 存储当前轮次的状态信息，由Agent的observe方法填充，Agent的calculate_turn_rewards方法读取
        self.current_turn_states = {
            'last_non_pass_player': -1,   # 本轮最后一个出非PASS牌的玩家
            'turn_actions': [],           # 本轮的动作序列 (元素是字典)
            'all_players_hands': {},      # 本轮结束后各玩家的手牌
            'previous_oracle': None       # 上一轮结束时的Oracle值 (即本轮开始前的Oracle值)
        }

    def set_training_phase(self, fine_tuning):
        """设置当前是否为微调阶段。"""
        self.fine_tuning = fine_tuning
        if self.verbose: self.logger.info(f"RewardShaper 训练阶段设置为: {'微调' if fine_tuning else '标准训练'}")

    def reset(self):
        """在一小局游戏结束时，由Agent调用，重置RewardShaper的状态。"""
        self.turn_count = 0
        self.total_rewards = {0:0.0, 1:0.0, 2:0.0, 3:0.0} # 重置累计奖励
        self.action_history = []
        self.current_turn_states = { # 重置轮次特定状态
            'last_non_pass_player': -1, 'turn_actions': [],
            'all_players_hands': {}, 'previous_oracle': None
        }
        if self.verbose: self.logger.info("RewardShaper 已为新小局重置。")

    def calculate_final_reward(self, state, winner_team, player_id):
        """按团队完成名次给同队相同、两队零和的小局终局奖励。"""
        finish_order = state.get('finished_players', [])
        if not finish_order and 'num_cards_left' in state:
            cards_left = state.get('num_cards_left', {})
            if isinstance(cards_left, dict):
                finish_order = sorted(range(4), key=lambda p: cards_left.get(p, 999))
        if not finish_order:
            finish_order = [p for p in range(4) if p % 2 == winner_team]
            finish_order += [p for p in range(4) if p not in finish_order]
        teammate_id = (player_id + 2) % 4
        team_ranks = tuple(sorted(finish_order.index(p) for p in (player_id, teammate_id)
                                  if p in finish_order))
        reward = self.team_rank_rewards.get(team_ranks, 0.0)
        reward += self._jiefeng_bonus_for(state, player_id)
        return reward

    def _jiefeng_bonus_for(self, state, player_id):
        """二游接风了同队头游时，给头游叠加的接风奖励。

        接风只发生在同队之间：头游（第 1 名）出完牌后，其队友（第 2 名）
        接风拿到自由出牌权。此时给头游补一点终局奖励，抬高其整体回报。
        仅当调用者是头游、且二游与自己同队（同奇偶）时生效。
        """
        finish_order = state.get('finished_players', [])
        if not isinstance(finish_order, (list, tuple)) or len(finish_order) < 2:
            return 0.0
        try:
            first, second = int(finish_order[0]), int(finish_order[1])
        except (TypeError, ValueError):
            return 0.0
        if player_id == first and first % 2 == second % 2:
            return self.jiefeng_bonus
        return 0.0
