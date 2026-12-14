"""The synthetic Moonlight shared branch, identical in both benchmark runners."""
import torch
from torch.nn import functional as F


class SharedExperts:
    def __init__(self, tokens, expert_width):
        self.expert_width = expert_width
        hidden = tokens.shape[-1]
        width = expert_width * 2
        generator = torch.Generator(device=tokens.device).manual_seed(29431)
        self.gate, self.up, self.down = [
            torch.empty(shape, device=tokens.device, dtype=tokens.dtype).uniform_(
                -1, 1, generator=generator
            )
            for shape in ((width, hidden), (width, hidden), (hidden, width))
        ]
        self.weight_bytes = sum(t.numel() * t.element_size() for t in self.weights)

    @property
    def weights(self):
        return self.gate, self.up, self.down

    def forward(self, tokens, routed):
        shared = F.linear(F.silu(F.linear(tokens, self.gate)) * F.linear(tokens, self.up), self.down)
        return routed + shared

    def peak_bytes(self, tokens, routed):
        self.forward(tokens, routed)
        torch.cuda.synchronize()
        held = torch.cuda.memory_allocated(tokens.device)
        torch.cuda.reset_peak_memory_stats(tokens.device)
        self.forward(tokens, routed)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated(tokens.device) - held

    def check(self, tokens, routed, routed_reference):
        expected = routed_reference.float()
        x = tokens.float()
        torch.backends.cuda.matmul.allow_tf32 = False
        for start in (0, self.expert_width):
            region = slice(start, start + self.expert_width)
            expected = expected + F.linear(
                F.silu(F.linear(x, self.gate[region].float())) * F.linear(x, self.up[region].float()),
                self.down[:, region].float(),
            )
        actual = self.forward(tokens, routed).float()
        error = ((actual - expected).norm() / expected.norm()).item()
        if not torch.isfinite(actual).all().item() or not error < 0.01:
            raise RuntimeError(f"Combined output differs from reference: relative L2={error:.6f}")
        return error
