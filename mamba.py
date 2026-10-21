import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat

class MambaBlock(nn.Module):
    """
    Optimized Mamba (Selective State Space Model, S6) reference implementation.
    Uses native tensor broadcasting instead of runtime string-parsed einsum for faster execution.
    100% mathematically identical and weight-compatible with existing checkpoints.
    """
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        bias: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias)

        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )

        self.activation = nn.SiLU()

        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        dt_init_std = self.dt_rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)

        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True

        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)

    def forward(self, u):
        orig_dtype = u.dtype
        B_dim, L_dim, _ = u.shape

        with torch.cuda.amp.autocast(enabled=False):
            u_f = u.float()

            xz = self.in_proj(u_f)
            x, z = xz.chunk(2, dim=-1)

            x_conv = self.conv1d(x.transpose(1, 2).contiguous())[:, :, :L_dim]
            x = self.activation(x_conv.transpose(1, 2).contiguous())

            x_dbl = self.x_proj(x)
            dt, B_ssm, C_ssm = torch.split(
                x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
            )
            dt = F.softplus(self.dt_proj(dt)).clamp(min=1e-4, max=0.5)

            A = -torch.exp(self.A_log.float())  # (d_inner, d_state)

            # Vectorized broadcasting (b, d, l, n)
            # dt: (B, L, D) -> (B, D, L, 1)
            # A: (D, N) -> (1, D, 1, N)
            dt_t = dt.transpose(1, 2).unsqueeze(-1)
            A_b = A.unsqueeze(0).unsqueeze(2)
            deltaA = torch.exp(dt_t * A_b)  # (B, D, L, N)

            # deltaB_u: dt * x is (B, L, D) -> (B, D, L, 1)
            # B_ssm: (B, L, N) -> (B, 1, L, N)
            dt_x_t = (dt * x).transpose(1, 2).unsqueeze(-1)
            B_b = B_ssm.unsqueeze(1)
            deltaB_u = dt_x_t * B_b  # (B, D, L, N)

            # Fast recurrent scan with fused tensor reduction
            state = torch.zeros(
                B_dim, self.d_inner, self.d_state, device=u.device, dtype=torch.float32
            )
            ys = []
            C_unsq = C_ssm.unsqueeze(1)  # (B, 1, L, N)
            for i in range(L_dim):
                state = deltaA[:, :, i] * state + deltaB_u[:, :, i]
                # Direct multiply and sum along state dimension (no einsum string parsing)
                y_i = (state * C_unsq[:, :, i]).sum(dim=-1)
                ys.append(y_i)
            y = torch.stack(ys, dim=1)  # (B, L, d_inner)

            y = y + x * self.D
            y = y * self.activation(z)
            out = self.out_proj(y)
            return out.to(dtype=orig_dtype)


class BiMambaBlock(nn.Module):
    """
    Bidirectional Mamba block with contiguous memory safety.
    """
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fwd_mamba = MambaBlock(d_model=d_model, d_state=d_state, expand=expand)
        self.bwd_mamba = MambaBlock(d_model=d_model, d_state=d_state, expand=expand)

    def forward(self, x):
        x_norm = self.norm(x)
        out_fwd = self.fwd_mamba(x_norm)
        x_rev = x_norm.flip(dims=[1]).contiguous()
        out_bwd = self.bwd_mamba(x_rev).flip(dims=[1]).contiguous()
        return x + 0.5 * (out_fwd + out_bwd)
