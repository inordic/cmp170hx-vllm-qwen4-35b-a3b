import sys, time, torch
sys.path.insert(0, "/root/drafter")
from dmodel import build_draft, target_heads
from nemo_automodel.components.speculative.dflash.dflash2_core import DFlash2TrainerModule
t0 = time.time()
model, cfg, res = build_draft(attn="sdpa")
print("load_state_dict:", res, f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M params", f"{time.time()-t0:.1f}s")
embed, head, names = target_heads()
print("target heads:", names, tuple(embed.weight.shape), tuple(head.weight.shape))
tm = DFlash2TrainerModule(model.to(torch.bfloat16), head, embed, mask_token_id=248077, block_size=8,
                          attention_backend="sdpa", num_anchors=4, loss_decay_gamma=4.0, selector_loss_weight=1.0,
                          sliding_window=2048)
S = 96
ids = torch.randint(0, 200000, (1, S))
hs = torch.randn(1, S, 5 * 2048, dtype=torch.bfloat16)
lm = torch.zeros(1, S, dtype=torch.long); lm[:, 32:] = 1
m = tm(ids, hs, lm)
print("forward OK: loss %.3f acc %.3f accept_len %.3f valid %d" % (m.loss.item(), m.accuracy.item(), m.accept_len.item(), m.valid_tokens.item()))
m.loss.backward()
print("backward OK; grad norm fc %.4f" % model.fc.weight.grad.float().norm().item())
