"""
MiniChessPPOAgentShaped.py

PPO agent trained with self-play + shaped reward for MiniChess.

-  : 'PPO_Agent.pth'
-   match_runner.load_agent:
    agent = load_agent("MiniChessPPOAgentShaped.py")
    winner, reason = play_game(agent1, agent2, verbose=False)

:
    class Agent:
        def __init__(...)
        def get_action(self, board, player) -> int
"""

import os
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from minichess_env import MiniChessEnv


# ===================== Network Stucture ===================== #

class ActorCriticNet(nn.Module):
    def __init__(self, num_channels: int = 13, num_actions: int = 625):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(num_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 256),
            nn.ReLU(),
        )
        self.actor_head = nn.Linear(256, num_actions)
        self.critic_head = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor):
       
        z = self.conv(x)
        z = self.fc(z)
        logits = self.actor_head(z)
        value = self.critic_head(z)
        return logits, value


# =====================Board Coding ===================== #

def board_to_tensor(board: np.ndarray, device: torch.device) -> torch.Tensor:
   
   
    h, w = board.shape
    num_channels = 13
    x = np.zeros((num_channels, h, w), dtype=np.float32)
    for r in range(h):
        for c in range(w):
            v = int(board[r, c])
            if 0 <= v < num_channels:
                x[v, r, c] = 1.0
    return torch.from_numpy(x).to(device)


# ===================== Agent ===================== #

class Agent:
    """
    PPO Shaped-Reward Agent，for match_runner to call。

    
        - __init__(model_path="PPO_Agent.pth", stochastic=False)
        - get_action(board, player) -> int
    """

    def __init__(self, model_path: str = "Wu_Agent.pth",
                 stochastic: bool = False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.stochastic = stochastic

        self.net = ActorCriticNet().to(self.device)

        if os.path.exists(self.model_path):
            state_dict = torch.load(self.model_path, map_location=self.device)
            self.net.load_state_dict(state_dict)
            print(f"[PPO Shaped Agent] Loaded model from {self.model_path}")
        else:
            print(f"[PPO Shaped Agent] WARNING: model file {self.model_path} not found, "
                  f"using randomly initialized network.")

        self.net.eval()

    # optionally switch between stochastic and greedy action selection
    def set_stochastic(self, stochastic: bool = True):
        
        self.stochastic = stochastic

    # use orginal env method to get legal moves
    def get_legal_moves(self, board: np.ndarray, player: int) -> List[int]:
        
        env = MiniChessEnv()
        env.board = board.copy()
        env.current_player = player
        legal_moves = env.get_legal_moves()
        return legal_moves

    def get_action(self, board: np.ndarray, player: int) -> int:
        
        legal_moves = self.get_legal_moves(board, player)
        if not legal_moves:
            
            raise ValueError("No legal moves available for PPO shaped agent.")

        state_tensor = board_to_tensor(board, self.device).unsqueeze(0)  # (1,13,5,5)

        with torch.no_grad():
            logits, _ = self.net(state_tensor)  # logits: (1,625)
            logits = logits.squeeze(0)          # (625,)

            
            mask = torch.zeros(625, dtype=torch.bool, device=self.device)
            mask[legal_moves] = True
            masked_logits = logits.clone()
            masked_logits[~mask] = -1e9

            if self.stochastic:
                
                dist = Categorical(logits=masked_logits)
                action_t = dist.sample()
            else:
                
                action_t = torch.argmax(masked_logits)

        action = int(action_t.item())

        
        if action not in legal_moves:
            action = int(np.random.choice(legal_moves))

        return action
