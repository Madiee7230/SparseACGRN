import torch
import torch.nn as nn
from model.FeatureSparseAGCRN_Scale05.SparseAGCRNCell import SparseAGCRNCell

class SparseAVWDCRNN(nn.Module):
    def __init__(self, node_num, dim_in, dim_out, cheb_k, embed_dim, num_layers=1):
        super(SparseAVWDCRNN, self).__init__()
        assert num_layers >= 1, 'At least one DCRNN layer in the Encoder.'
        self.node_num = node_num
        self.input_dim = dim_in
        self.num_layers = num_layers
        self.dcrnn_cells = nn.ModuleList()
        self.dcrnn_cells.append(SparseAGCRNCell(node_num, dim_in, dim_out, cheb_k, embed_dim))
        for _ in range(1, num_layers):
            self.dcrnn_cells.append(SparseAGCRNCell(node_num, dim_out, dim_out, cheb_k, embed_dim))

    def forward(self, x, init_state, node_embeddings, limiting_ks):
        #shape of x: (B, T, N, D)
        #shape of init_state: (num_layers, B, N, hidden_dim)
        assert x.shape[2] == self.node_num and x.shape[3] == self.input_dim
        seq_length = x.shape[1]
        current_inputs = x
        output_hidden = []
        for i in range(self.num_layers):
            state = init_state[i]
            inner_states = []
            for t in range(seq_length):
                state = self.dcrnn_cells[i](current_inputs[:, t, :, :], state, node_embeddings, limiting_ks)
                inner_states.append(state)
            output_hidden.append(state)
            current_inputs = torch.stack(inner_states, dim=1)
        #current_inputs: the outputs of last layer: (B, T, N, hidden_dim)
        #output_hidden: the last state for each layer: (num_layers, B, N, hidden_dim)
        #last_state: (B, N, hidden_dim)
        return current_inputs, output_hidden

    def init_hidden(self, batch_size):
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.dcrnn_cells[i].init_hidden_state(batch_size))
        return torch.stack(init_states, dim=0)      #(num_layers, B, N, hidden_dim)


class FeatureSparseAGCRN(nn.Module):
    def __init__(self, args):
        super(FeatureSparseAGCRN, self).__init__()
        self.num_node = args.num_nodes
        self.input_dim = args.input_dim
        self.hidden_dim = args.rnn_units
        self.output_dim = args.output_dim
        self.horizon = args.horizon
        self.num_layers = args.num_layers

        # Original code:
        # self.node_location_features = torch.load(args.node_location_feature_path)

        # Changed this so the features move to the GPU with the model.
        # Also normalized them since the two features have different scales.
        location_features = torch.load(
            args.node_location_feature_path,
            map_location="cpu",
            weights_only=True
        ).float()

        if location_features.ndim != 2 or location_features.shape[0] != self.num_node:
            raise ValueError("Location features do not match the sensors")

        if not torch.isfinite(location_features).all():
            raise ValueError("Invalid location features")

        feature_mean = location_features.mean(dim=0, keepdim=True)
        feature_std = location_features.std(
            dim=0, keepdim=True, unbiased=False
        ).clamp_min(1e-6)

        location_features = (location_features - feature_mean) / feature_std

        self.register_buffer("node_location_features", location_features)
        self.nlf_dim = self.node_location_features.shape[1]

        # --------------------------------------------------
        self.limiting_k_mlp = nn.Sequential(
            # Original code:
            # nn.Linear(self.nlf_dim, self.nlf_dim / 2),

            # Changed / to // because Linear needs an integer size.
            nn.Linear(self.nlf_dim, self.nlf_dim // 2),

            nn.ReLU(),

            # Original code:
            # nn.Linear(self.nlf_dim / 2, 1)

            # Same fix here so the layer sizes match.
            nn.Linear(self.nlf_dim // 2, 1)
        )

        # --------------------------------------------------

        self.default_graph = args.default_graph
        self.node_embeddings = nn.Parameter(torch.randn(self.num_node, args.embed_dim), requires_grad=True)

        self.encoder = SparseAVWDCRNN(args.num_nodes, args.input_dim, args.rnn_units, args.cheb_k,
                                args.embed_dim, args.num_layers)

        #predictor
        self.end_conv = nn.Conv2d(1, args.horizon * self.output_dim, kernel_size=(1, self.hidden_dim), bias=True)

    def forward(self, source, targets, teacher_forcing_ratio=0.5):
        #source: B, T_1, N, D
        #target: B, T_2, N, D
        #supports = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec1.transpose(0,1))), dim=1)

        # NEW
        limiting_ks = self.limiting_k_mlp(self.node_location_features)   # (N, 1)

        init_state = self.encoder.init_hidden(source.shape[0])
        output, _ = self.encoder(source, init_state, self.node_embeddings, limiting_ks)      #B, T, N, hidden
        output = output[:, -1:, :, :]                                   #B, 1, N, hidden

        #CNN based predictor
        output = self.end_conv((output))                         #B, T*C, N, 1
        output = output.squeeze(-1).reshape(-1, self.horizon, self.output_dim, self.num_node)
        output = output.permute(0, 1, 3, 2)                             #B, T, N, C

        return output, limiting_ks