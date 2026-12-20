#jepa world model
#encoder, target encoder, predictor

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_OBJECTS = 11#unseen, empty, wall, floor, door, key, ball, box, goal, lava, agent
NUM_COLORS = 6#0-5
NUM_STATES = 3#door open/closed/locked
NUM_ACTIONS = 7

IN_CHANNELS = NUM_OBJECTS + NUM_COLORS + NUM_STATES  #20

def preprocess(obs):
    #converting 7,7,3 to 7,7,20 one hot encodings
    obs = torch.as_tensor(obs).long()
    objects = F.one_hot(obs[..., 0], NUM_OBJECTS)
    colors = F.one_hot(obs[..., 1], NUM_COLORS)
    states = F.one_hot(obs[..., 2], NUM_STATES)
    x = torch.cat([objects, colors, states], dim=-1).float()   # (B, 7, 7, 20)
    return x.permute(0, 3, 1, 2)   #B,20,7,7 #b is batch size

class Encoder(nn.Module):
    def __init__(self, embed_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(IN_CHANNELS, 32, kernel_size=3, padding=1), nn.ReLU(),   # (B, 32, 7, 7)
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),            # (B, 64, 7, 7)
            nn.Flatten(),                                                      # (B, 3136)
            nn.Linear(64 * 7 * 7, 256), 
            nn.ReLU(),
            nn.Linear(256, embed_dim),                                         # (B, 64)
        )
    def forward(self,x):
        return self.net(x)

class Predictor(nn.Module):
    def __init__(self, embed_dim = 64,hidden = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim + NUM_ACTIONS, hidden), #(B,71)
            nn.ReLU(),
            nn.Linear(hidden, hidden), #(B,256)
            nn.ReLU(),
            nn.Linear(hidden, embed_dim),#(B,64) #prediction of embedding of next view
        )     

    def forward(self, s, action):
            a = F.one_hot(action.long(), NUM_ACTIONS).float()   # move as 7 on/off switches
            return self.net(torch.cat([s, a], dim=-1))

def variance_penalty(s, eps=1e-4):
    """
    VICReg variance term: for each of the 64 dimensions, look at its spread
    across the batch. If the spread (std) is below 1, add a penalty.(i lowkey still dont understand this well)
    This stops the cheat where every view gets the same summary (collapse).
    """
    std = torch.sqrt(s.var(dim=0) + eps)        # (64,) spread of each dimension
    return F.relu(1.0 - std).mean()

def effective_rank(s):

    s = s - s.mean(dim=0)
    sv = torch.linalg.svdvals(s)
    p = sv / sv.sum()
    p = p[p > 0]
    return torch.exp(-(p * p.log()).sum()).item() #e^entropy  - basically how many numbers in the 64 length embedding actually represent something



class JEPA(nn.Module):
    def __init__(self, embed_dim=64, ema_tau=0.99, var_coef=1.0):
        super().__init__()
        self.encoder = Encoder(embed_dim)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False                 # never trained by gradients, only by EMA or might lead to collapse
        self.predictor = Predictor(embed_dim)
        self.ema_tau = ema_tau
        self.var_coef = var_coef

    def loss(self, obs, action, next_obs):
        s = self.encoder(preprocess(obs))                       # s_t
        s_hat_next = self.predictor(s, action)                  # guess of s_{t+1}
        with torch.no_grad():
            s_bar_next = self.target_encoder(preprocess(next_obs))   # answer key (stop-gradient)

        pred_loss = ((s_hat_next - s_bar_next) ** 2).mean()
        var_loss = variance_penalty(s)
        total = pred_loss + self.var_coef * var_loss
        stats = {
           "pred_loss": pred_loss.item(),
            "var_loss": var_loss.item(),
            "total": total.item(),
            "eff_rank": effective_rank(s.detach()),
            "mean_std": s.detach().std(dim=0).mean().item(),
        }
        return total, stats
    @torch.no_grad()
    def update_target(self):#ema
        for p_t, p in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            p_t.mul_(self.ema_tau).add_((1 - self.ema_tau) * p)

    @torch.no_grad()
    def surprise(self, obs, action, next_obs): 
        s_hat_next = self.predictor(self.encoder(preprocess(obs)), action)
        s_bar_next = self.target_encoder(preprocess(next_obs))
        return ((s_hat_next - s_bar_next) ** 2).mean(dim=-1)    # (B,)

if __name__ == "__main__":
    # quick self-test: shapes + one training step on fake data
    torch.manual_seed(0)
    model = JEPA()
    obs = torch.randint(0, 3, (8, 7, 7, 3), dtype=torch.uint8)
    next_obs = torch.randint(0, 3, (8, 7, 7, 3), dtype=torch.uint8)
    action = torch.randint(0, 7, (8,))

    print("preprocess:", tuple(obs.shape), "->", tuple(preprocess(obs).shape))
    print("encoder:   ", tuple(model.encoder(preprocess(obs)).shape))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_params:,}")

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    total, stats = model.loss(obs, action, next_obs)
    opt.zero_grad(); total.backward(); opt.step(); model.update_target()
    print("one step OK:", {k: round(v, 4) for k, v in stats.items()})
    print("surprise per move:", model.surprise(obs, action, next_obs).shape)