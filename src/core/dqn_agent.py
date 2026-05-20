"""DQN Agent for multi-game platformer training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from collections import deque
from typing import Dict, List, Tuple, Optional
import math
import os


class DQNCnn(nn.Module):
    
    def __init__(self, input_channels: int = 4, output_size: int = 512):
        super(DQNCnn, self).__init__()
        
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc1 = nn.Linear(64 * 7 * 7, output_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return x


class DQNNetwork(nn.Module):
    """DQN Network with game-specific heads."""
    
    def __init__(self, input_channels: int = 4, 
                 action_spaces: Dict[str, int] = None,
                 feature_dim: int = 512):
        super(DQNNetwork, self).__init__()
        
        self.cnn = DQNCnn(input_channels, feature_dim)
        
        self.action_heads = nn.ModuleDict()
        if action_spaces:
            for game_name, n_actions in action_spaces.items():
                self.action_heads[game_name] = nn.Linear(feature_dim, n_actions)
    
    def forward(self, x: torch.Tensor, game_name: str = None) -> torch.Tensor:
        features = self.cnn(x)
        
        if game_name and game_name in self.action_heads:
            q_values = self.action_heads[game_name](features)
        else:
            q_values = features
        
        return q_values


class DQNAgent:
        
    def __init__(self, 
                 input_shape: Tuple[int, int, int] = (4, 84, 84),
                 action_spaces: Dict[str, int] = None,
                 device: torch.device = None,
                 buffer_size: int = 100000,
                 batch_size: int = 32,
                 gamma: float = 0.99,
                 lr: float = 0.0001,
                 tau: float = 1e-3,
                 update_every: int = 100,
                 eps_start: float = 0.99,
                 eps_end: float = 0.01,
                 eps_decay: float = 100):
        
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau
        self.update_every = update_every
        
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        
        action_spaces = action_spaces or {"default": 8}
        self.action_spaces = action_spaces
        
        # Networks
        self.qnetwork_local = DQNNetwork(input_shape[0], action_spaces).to(self.device)
        self.qnetwork_target = DQNNetwork(input_shape[0], action_spaces).to(self.device)
        self.qnetwork_target.load_state_dict(self.qnetwork_local.state_dict())
        
        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=lr)
        
        # Replay buffer
        self.memory = deque(maxlen=buffer_size)
        
        # Training step counter
        self.t_step = 0
        self.current_game = None
        
        # Loss tracking
        self.last_loss = None
    
    def step(self, state, action, reward, next_state, done) -> Optional[float]:
        """Store experience and learn if ready."""
        self.memory.append({
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done
        })
        
        self.t_step = (self.t_step + 1) % self.update_every
        if self.t_step == 0:
            if len(self.memory) > self.batch_size:
                experiences = self._sample()
                loss = self._learn(experiences)
                self.last_loss = loss
                return loss
        
        return self.last_loss
    
    def act(self, state: np.ndarray, game_name: str, eps: float = 0.0) -> int:
        """Select action using epsilon-greedy policy with game-specific bias."""
        self.current_game = game_name
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        self.qnetwork_local.eval()
        with torch.no_grad():
            q_values = self.qnetwork_local(state_tensor, game_name)
        self.qnetwork_local.train()
        
        # Epsilon-greedy action selection
        if random.random() > eps:
            return np.argmax(q_values.cpu().data.numpy())
        else:
            # Random exploration with bias towards useful actions
            n_actions = self.action_spaces.get(game_name, 8)
                        
            if 'Sonic' in game_name:
                rand = random.random()
                if rand < 0.693:           
                    return random.choice([2])            # RIGHT only
                elif rand < 0.816:        
                    return random.choice([6])            # DOWN
                elif rand < 0.916:         
                    return random.choice([8])            # A+DOWN (carga, sin dirección)
                elif rand < 0.976:         
                    return random.choice([5, 12])           # RIGHT_JUMP (A+RIGHT or B+RIGHT)
                else:          
                    return random.choice([0, 1, 3, 4, 7, 9, 10, 11])         # Everything else
                    
            elif 'Mario' in game_name:
                rand = random.random()
                if rand < 0.55:
                    return random.choice([10])            # 55% RIGHT+X (CORRER)
                elif rand < 0.75:
                    return random.choice([12])          # 20% RIGHT+A+X o RIGHT+A (saltar)
                elif rand < 0.88:
                    return random.choice([2, 5])          # 13% RIGHT o RIGHT+JUMP
                elif rand < 0.95:
                    return random.choice([3])          # 7% JUMP o X
                else:
                    return random.choice([0, 1, 4, 6, 7, 8, 9, 11])    # 5% otros (casi nunca)
            
            elif 'MegaMan' in game_name or 'Mega Man' in game_name:
                rand = random.random()
                if rand < 0.30:
                    return random.choice([5, 12])   # 40% RIGHT_JUMP or RIGHT_JUMP_ATTACK
                elif rand < 0.55:
                    return random.choice([4, 11])   # 15% LEFT_JUMP or LEFT_JUMP_ATTACK
                elif rand < 0.70:
                    return random.choice([2, 10])   # 15% RIGHT or RIGHT_ATTACK          
                elif rand < 0.85:
                    return random.choice([1, 9])    # 15% LEFT or LEFT_ATTACK
                elif rand < 0.95:
                    return random.choice([3, 8])    # 15% ATTACK or JUMP
                else:
                    return random.choice([0, 6, 7]) # 5% NOOP, DOWN, UP      
            elif 'Castlevania' in game_name:
                rand = random.random()
                if rand < 0.693:           
                    return random.choice([2])            # RIGHT only
                elif rand < 0.816:        
                    return random.choice([5])            # RIGHT_JUMP
                elif rand < 0.976:         
                    return random.choice([10,12])            # RIGHT_JUMP_ATTACK or RIGHT_ATTACK
                else:          
                    return random.choice([0, 1, 3, 4, 6, 7, 8, 9, 10, 11])         # Everything else
            else:
                return random.choice(np.arange(n_actions))
    
    def _sample(self):
        """Sample random batch from memory."""
        experiences = random.sample(self.memory, min(self.batch_size, len(self.memory)))
        
        states = torch.FloatTensor(np.array([e['state'] for e in experiences])).to(self.device)
        actions = torch.LongTensor(np.array([e['action'] for e in experiences])).to(self.device)
        rewards = torch.FloatTensor(np.array([e['reward'] for e in experiences])).to(self.device)
        next_states = torch.FloatTensor(np.array([e['next_state'] for e in experiences])).to(self.device)
        dones = torch.FloatTensor(np.array([e['done'] for e in experiences]).astype(np.uint8)).to(self.device)
        
        return (states, actions, rewards, next_states, dones)
    
    def _learn(self, experiences) -> float:
        """Update Q-network using batch of experiences."""
        states, actions, rewards, next_states, dones = experiences
        game_name = self.current_game
        
        # Get Q values for next states from target network
        q_targets_next = self.qnetwork_target(next_states, game_name).detach().max(1)[0].unsqueeze(1)
        
        # Compute Q targets (asegurar misma forma que q_expected)
        q_targets = (rewards.unsqueeze(1) + self.gamma * q_targets_next * (1 - dones.unsqueeze(1)))
        
        # Get expected Q values from local network
        q_expected = self.qnetwork_local(states, game_name).gather(1, actions.unsqueeze(1))
        
        # Compute loss
        loss = F.mse_loss(q_expected, q_targets)
        
        # Minimize loss
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.qnetwork_local.parameters(), 1.0)
        self.optimizer.step()
        
        # Soft update target network
        self._soft_update()
        
        return loss.item()
    
    def _soft_update(self):
        """Soft update of target network parameters."""
        for target_param, local_param in zip(self.qnetwork_target.parameters(), 
                                            self.qnetwork_local.parameters()):
            target_param.data.copy_(self.tau * local_param.data + 
                                   (1.0 - self.tau) * target_param.data)
    
    def epsilon_by_episode(self, episode: int) -> float:
        """Calculate epsilon for exploration."""
        return self.eps_end + (self.eps_start - self.eps_end) * \
               math.exp(-1. * episode / self.eps_decay)
    
    def state_dict(self) -> Dict:
        return {
            'qnetwork_local': self.qnetwork_local.state_dict(),
            'qnetwork_target': self.qnetwork_target.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }
    
    def load_state_dict(self, state_dict: Dict):
        self.qnetwork_local.load_state_dict(state_dict['qnetwork_local'])
        self.qnetwork_target.load_state_dict(state_dict['qnetwork_target'])
        if 'optimizer' in state_dict:
            self.optimizer.load_state_dict(state_dict['optimizer'])
    
    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save(self.state_dict(), path)
        print(f"💾 Model saved: {path}")
    
    def load(self, path: str):
        if not os.path.exists(path):
            print(f"❌ Model not found: {path}")
            return False
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.load_state_dict(checkpoint)
        print(f"✅ Model loaded: {path}")
        return True
    
    def parameters(self):
        return self.qnetwork_local.parameters()
    
    def train(self):
        self.qnetwork_local.train()
        self.qnetwork_target.train()
    
    def eval(self):
        self.qnetwork_local.eval()
        self.qnetwork_target.eval()
    
    def to(self, device):
        self.device = device
        self.qnetwork_local = self.qnetwork_local.to(device)
        self.qnetwork_target = self.qnetwork_target.to(device)