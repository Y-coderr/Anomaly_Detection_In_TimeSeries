"""
Custom implementations of LSTM and GRU cells.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class LSTMCell(nn.Module):
    """
    Custom implementation of LSTM Cell.
    """
    
    def __init__(self, input_size: int, hidden_size: int):
        """
        Initialize LSTM cell.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Input gate
        self.W_ii = nn.Parameter(torch.randn(hidden_size, input_size))
        self.W_hi = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_i = nn.Parameter(torch.zeros(hidden_size))
        
        # Forget gate
        self.W_if = nn.Parameter(torch.randn(hidden_size, input_size))
        self.W_hf = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_f = nn.Parameter(torch.zeros(hidden_size))
        
        # Cell gate
        self.W_ig = nn.Parameter(torch.randn(hidden_size, input_size))
        self.W_hg = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_g = nn.Parameter(torch.zeros(hidden_size))
        
        # Output gate
        self.W_io = nn.Parameter(torch.randn(hidden_size, input_size))
        self.W_ho = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_o = nn.Parameter(torch.zeros(hidden_size))
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights using Xavier initialization."""
        for param in self.parameters():
            if len(param.shape) >= 2:
                nn.init.xavier_uniform_(param)
    
    def forward(
        self,
        x: torch.Tensor,
        h_prev: torch.Tensor,
        c_prev: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of LSTM cell.
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
            h_prev: Previous hidden state (batch_size, hidden_size)
            c_prev: Previous cell state (batch_size, hidden_size)
            
        Returns:
            h_next: Next hidden state
            c_next: Next cell state
        """
        # Input gate
        i = torch.sigmoid(x @ self.W_ii.t() + h_prev @ self.W_hi.t() + self.b_i)
        
        # Forget gate
        f = torch.sigmoid(x @ self.W_if.t() + h_prev @ self.W_hf.t() + self.b_f)
        
        # Cell gate
        g = torch.tanh(x @ self.W_ig.t() + h_prev @ self.W_hg.t() + self.b_g)
        
        # Output gate
        o = torch.sigmoid(x @ self.W_io.t() + h_prev @ self.W_ho.t() + self.b_o)
        
        # Cell state
        c_next = f * c_prev + i * g
        
        # Hidden state
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next

class GRUCell(nn.Module):
    """
    Custom implementation of GRU Cell.
    """
    
    def __init__(self, input_size: int, hidden_size: int):
        """
        Initialize GRU cell.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Reset gate
        self.W_ir = nn.Parameter(torch.randn(hidden_size, input_size))
        self.W_hr = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_r = nn.Parameter(torch.zeros(hidden_size))
        
        # Update gate
        self.W_iz = nn.Parameter(torch.randn(hidden_size, input_size))
        self.W_hz = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_z = nn.Parameter(torch.zeros(hidden_size))
        
        # Candidate hidden state
        self.W_in = nn.Parameter(torch.randn(hidden_size, input_size))
        self.W_hn = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_n = nn.Parameter(torch.zeros(hidden_size))
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights using Xavier initialization."""
        for param in self.parameters():
            if len(param.shape) >= 2:
                nn.init.xavier_uniform_(param)
    
    def forward(
        self,
        x: torch.Tensor,
        h_prev: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of GRU cell.
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
            h_prev: Previous hidden state (batch_size, hidden_size)
            
        Returns:
            h_next: Next hidden state
        """
        # Reset gate
        r = torch.sigmoid(x @ self.W_ir.t() + h_prev @ self.W_hr.t() + self.b_r)
        
        # Update gate
        z = torch.sigmoid(x @ self.W_iz.t() + h_prev @ self.W_hz.t() + self.b_z)
        
        # Candidate hidden state
        n = torch.tanh(
            x @ self.W_in.t() + r * (h_prev @ self.W_hn.t()) + self.b_n
        )
        
        # Hidden state
        h_next = (1 - z) * n + z * h_prev
        
        return h_next