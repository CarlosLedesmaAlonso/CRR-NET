import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import math

# ==============================================================================
# 1. CORE MATHEMATICAL MODULES
# ==============================================================================

class ComplexLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        # Energy-Preserving He Initialization: Var(Total) = 2/n -> Var(R)=1/n, Var(I)=1/n
        self.W_R = nn.Parameter(torch.Tensor(out_features, in_features))
        self.W_I = nn.Parameter(torch.Tensor(out_features, in_features))
        self.b_R = nn.Parameter(torch.zeros(out_features))
        self.b_I = nn.Parameter(torch.zeros(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        std_dev = np.sqrt(1.0 / self.in_features)
        nn.init.normal_(self.W_R, 0, std_dev)
        nn.init.normal_(self.W_I, 0, std_dev)

    def forward(self, x_r, x_i):
        s_r = F.linear(x_r, self.W_R) - F.linear(x_i, self.W_I) + self.b_R
        s_i = F.linear(x_r, self.W_I) + F.linear(x_i, self.W_R) + self.b_I
        return s_r, s_i

class TrueHermitianAttention(nn.Module):
    """
    Implements <Q, K> = Re(Q * K_conjugate)
    Allows for negative attention scores (destructive interference).
    """
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.q_proj = ComplexLinear(d_model, d_model)
        self.k_proj = ComplexLinear(d_model, d_model)
        self.v_proj = ComplexLinear(d_model, d_model)
        self.o_proj = ComplexLinear(d_model, d_model)

    def forward(self, x_r, x_i, causal_mask=None, padding_mask=None):
        # x: (Batch, Seq, Dim)
        Q_r, Q_i = self.q_proj(x_r, x_i)
        K_r, K_i = self.k_proj(x_r, x_i)
        V_r, V_i = self.v_proj(x_r, x_i)

        # Hermitian Inner Product: Re(Q * K*)
        # Shape: (Batch, Seq, Seq)
        attn_scores = torch.matmul(Q_r, K_r.transpose(-2, -1)) + \
                      torch.matmul(Q_i, K_i.transpose(-2, -1))
        
        attn_scores = attn_scores / math.sqrt(self.d_model)
        
        # Masking
        if causal_mask is not None:
            attn_scores = attn_scores + causal_mask
            
        if padding_mask is not None:
            # padding_mask: (Batch, Seq). Expand to (Batch, 1, Seq)
            expanded_mask = padding_mask.unsqueeze(1) 
            # Fill with -inf where mask is 0 (pad)
            attn_scores = attn_scores.masked_fill(expanded_mask == 0, -1e9)

        # Standard Softmax (Weights are positive, but derived from signed Real logits)
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # Weighted Sum
        out_r = torch.matmul(attn_weights, V_r)
        out_i = torch.matmul(attn_weights, V_i)
        
        return self.o_proj(out_r, out_i)

# ==============================================================================
# 2. MODEL ARCHITECTURE: RESONANT GEMINI
# ==============================================================================

class ComplexTokenizer(nn.Module):
    def __init__(self, vocab_size, d_model, padding_idx=0):
        super().__init__()
        self.padding_idx = padding_idx
        self.mag_emb = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.phase_emb = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        # Init Phase: Uniform circular (-PI, PI)
        nn.init.uniform_(self.phase_emb.weight, -np.pi, np.pi)
        # Init Mag: Small positive
        nn.init.uniform_(self.mag_emb.weight, 0.1, 0.5)

    def forward(self, idx):
        mag = self.mag_emb(idx)
        phase = self.phase_emb(idx)
        # Ensure PAD is absolute zero
        mask = (idx != self.padding_idx).unsqueeze(-1).float()
        return mag * torch.cos(phase) * mask, mag * torch.sin(phase) * mask

class ResonantBlock(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.attn = TrueHermitianAttention(d_model)
        self.fc = ComplexLinear(d_model, d_model)
        self.norm1_r = nn.LayerNorm(d_model)
        self.norm1_i = nn.LayerNorm(d_model)
        self.norm2_r = nn.LayerNorm(d_model)
        self.norm2_i = nn.LayerNorm(d_model)

    def forward(self, x_r, x_i, causal_mask=None, padding_mask=None):
        # Attention + Add + Norm
        h_r, h_i = self.attn(x_r, x_i, causal_mask, padding_mask)
        x_r = self.norm1_r(x_r + h_r)
        x_i = self.norm1_i(x_i + h_i)
        
        # Feed Forward + Add + Norm
        h_r, h_i = self.fc(x_r, x_i)
        h_r, h_i = F.relu(h_r), F.relu(h_i) # Component-wise ReLU
        x_r = self.norm2_r(x_r + h_r)
        x_i = self.norm2_i(x_i + h_i)
        return x_r, x_i

class ResonantGemini(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers=2, padding_idx=0):
        super().__init__()
        self.padding_idx = padding_idx
        self.tokenizer = ComplexTokenizer(vocab_size, d_model, padding_idx)
        self.layers = nn.ModuleList([ResonantBlock(d_model) for _ in range(num_layers)])
        self.head = ComplexLinear(d_model, vocab_size)

    def forward(self, idx):
        batch, seq_len = idx.size()
        
        # Create Masks
        padding_mask = (idx != self.padding_idx).float() # (Batch, Seq)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1)
        causal_mask = causal_mask.to(idx.device)
        
        x_r, x_i = self.tokenizer(idx)
        for layer in self.layers:
            x_r, x_i = layer(x_r, x_i, causal_mask, padding_mask)
            
        out_r, out_i = self.head(x_r, x_i)
        # Decision: Magnitude of the projection
        return torch.sqrt(out_r**2 + out_i**2 + 1e-8)

# ==============================================================================
# 3. DEMO / EXECUTION BLOCK
# ==============================================================================

if __name__ == "__main__":
    # 1. Micro-Corpus Setup
    corpus = [
        "la ciencia es realista",
        "la ontologia es materialista",
        "el sistema es complejo",
        "la verdad es parcial",
        "la resonancia es semantica"
    ]

    print(f"--- CRR-Net Demo: Training on {len(corpus)} sentences ---")

    # 2. Build Vocabulary
    tokens = sorted(list(set(" ".join(corpus).split())))
    vocab = ["<PAD>"] + tokens
    word2idx = {w: i for i, w in enumerate(vocab)}
    idx2word = {i: w for w, i in word2idx.items()}
    VOCAB_SIZE = len(vocab)
    PAD_IDX = 0
    print(f"Vocabulary: {vocab}")

    # 3. Prepare Data (Next Token Prediction)
    data_x = []
    data_y = []
    for sentence in corpus:
        w = sentence.split()
        ids = [word2idx[x] for x in w]
        if len(ids) > 1:
            data_x.append(ids[:-1]) # Input: "la", "ciencia"
            data_y.append(ids[1:])  # Target: "ciencia", "es"

    max_len = max([len(x) for x in data_x])
    padded_x = [x + [PAD_IDX]*(max_len-len(x)) for x in data_x]
    padded_y = [x + [PAD_IDX]*(max_len-len(x)) for x in data_y]

    X = torch.tensor(padded_x)
    Y = torch.tensor(padded_y)

    # 4. Initialize Model
    D_MODEL = 16
    model = ResonantGemini(VOCAB_SIZE, D_MODEL, num_layers=2, padding_idx=PAD_IDX)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    # 5. Training Loop
    print("\nStarting Training...")
    for epoch in range(300):
        optimizer.zero_grad()
        logits = model(X) # (Batch, Seq, Vocab)
        
        # Flatten for CrossEntropy
        loss = criterion(logits.view(-1, VOCAB_SIZE), Y.view(-1))
        loss.backward()
        optimizer.step()
        
        if epoch % 50 == 0:
            print(f"Epoch {epoch}: Loss {loss.item():.4f}")

    print("Training Complete.")

    # 6. Inference Function
    def generate(start_word):
        model.eval()
        if start_word not in word2idx: return "???"
        curr_ids = [word2idx[start_word]]
        print(f"Input: '{start_word}' ->", end=" ")
        
        for _ in range(5):
            in_tensor = torch.tensor([curr_ids])
            with torch.no_grad():
                logits = model(in_tensor)
                last_token_logits = logits[0, -1, :]
                pred_id = torch.argmax(last_token_logits).item()
                
            word = idx2word[pred_id]
            if word == "<PAD>": break
            print(word, end=" ")
            curr_ids.append(pred_id)
        print()

    print("\n--- INFERENCE TESTS ---")
    generate("la")
    generate("el")
