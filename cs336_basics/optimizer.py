import torch 
import math

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Ivalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None if closure is None else closure()
        
        with torch.no_grad():
            for group in self.param_groups:
                lr = group["lr"]

                for p in group["params"]:
                    if p.grad is None:
                        continue

                    p.add_(p.grad, alpha=-lr)

        return loss 

# model = torch.nn.Linear(3, 2)
# optimizer = SGD(model.parameters())

# print(optimizer.defaults)
# print(optimizer.param_groups)
# print(optimizer.state)

class SGDMomentum(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0.9):
        if lr < 0:
            raise ValueError(f"Ivalid learning rate: {lr}")
        defaults = {
            "lr": lr,
            "momentum": momentum
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None 
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]

            for p in group["params"]:
                if p.grad is None:
                    continue 

                state = self.state[p]

                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)

                v = state["momentum_buffer"]

                v.mul_(momentum).add_(p.grad)

                p.add_(v, alpha=-lr) 

        return loss  


class AdamW(torch.optim.Optimizer):

    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }

        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None 

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue 

                grad = p.grad 
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                state["step"] += 1
                t = state["step"]

                m = state["m"]
                v = state["v"]

                alpha_t = lr * math.sqrt(
                    1 - beta2 ** t
                ) / (1 - beta1 ** t)

                p.mul_(1 - lr * weight_decay)

                m.mul_(beta1).add_(grad, alpha=1-beta1)

                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                p.addcdiv_(m, v.sqrt() + eps, value=-alpha_t)

        return loss 

        