"""
RNN-based network architectures for anomaly detection.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
from .cells import LSTMCell, GRUCell

class RNNPredictor(nn.Module):
    """
    RNN-based network for sequence-to-one prediction.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        cell_type: str = 'lstm'
    ):
        """
        Initialize the network.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units
            num_layers: Number of RNN layers
            dropout: Dropout probability
            cell_type: Type of RNN cell ('lstm' or 'gru')
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cell_type = cell_type.lower()
        
        # Create RNN cells
        self.cells = nn.ModuleList()
        curr_input_size = input_size
        
        for _ in range(num_layers):
            if self.cell_type == 'lstm':
                cell = LSTMCell(curr_input_size, hidden_size)
            else:  # gru
                cell = GRUCell(curr_input_size, hidden_size)
            self.cells.append(cell)
            curr_input_size = hidden_size
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)  # predict RUL
    
    def forward(
        self,
        x: torch.Tensor,
        h_0: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of the network.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            h_0: Initial hidden states for each layer
                If LSTM: tuple of (h_0, c_0) each of shape
                    (num_layers, batch_size, hidden_size)
                If GRU: tensor of shape (num_layers, batch_size, hidden_size)
            
        Returns:
            out: Predicted RUL values (batch_size, 1)
        """
        batch_size, seq_len, _ = x.size()
        
        # Initialize hidden states if not provided
        if h_0 is None:
            if self.cell_type == 'lstm':
                h_0 = [
                    (
                        torch.zeros(batch_size, self.hidden_size).to(x.device),
                        torch.zeros(batch_size, self.hidden_size).to(x.device)
                    )
                    for _ in range(self.num_layers)
                ]
            else:  # gru
                h_0 = [
                    torch.zeros(batch_size, self.hidden_size).to(x.device)
                    for _ in range(self.num_layers)
                ]
        
        # Process each timestep
        h_n = h_0
        for t in range(seq_len):
            x_t = x[:, t, :]
            
            # Process each layer
            layer_input = x_t
            new_h_n = []
            
            for layer in range(self.num_layers):
                if self.cell_type == 'lstm':
                    h_l, c_l = self.cells[layer](
                        layer_input,
                        h_n[layer][0],
                        h_n[layer][1]
                    )
                    new_h_n.append((h_l, c_l))
                    layer_input = self.dropout(h_l)
                else:  # gru
                    h_l = self.cells[layer](layer_input, h_n[layer])
                    new_h_n.append(h_l)
                    layer_input = self.dropout(h_l)
            
            h_n = new_h_n
        
        # Use final hidden state to predict RUL
        if self.cell_type == 'lstm':
            out = self.fc(h_n[-1][0])
        else:  # gru
            out = self.fc(h_n[-1])
        
        return out

class RNNAutoencoder(nn.Module):
    """
    RNN-based autoencoder for anomaly detection through reconstruction.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        cell_type: str = 'lstm'
    ):
        """
        Initialize the network.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units
            num_layers: Number of RNN layers
            dropout: Dropout probability
            cell_type: Type of RNN cell ('lstm' or 'gru')
        """
        super().__init__()
        
        self.encoder = RNNPredictor(
            input_size,
            hidden_size,
            num_layers,
            dropout,
            cell_type
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, input_size)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the autoencoder.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            
        Returns:
            encoded: Encoded representation
            decoded: Reconstructed input
        """
        # Encode
        encoded = self.encoder(x)
        
        # Decode
        decoded = self.decoder(encoded)
        
        return encoded, decoded