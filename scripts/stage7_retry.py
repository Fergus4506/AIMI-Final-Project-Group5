"""Convergence retry for Stage 7 A-Safe with Stage 6.4 objective and tolerances."""
import numpy as np
import torch

from stage64_a import class_weights, objective, predict

def fit_with_extended_limits(x, y, v, gamma, c):
    n, dim = x.shape
    counts, by_grade = class_weights(y, gamma)
    center = x.mean(0, dtype=np.float64)
    X = torch.from_numpy(x - center)
    target = torch.from_numpy(y)
    weights = torch.from_numpy(by_grade[y])
    params = X.new_zeros((dim + 1, 5), requires_grad=True)
    opt = torch.optim.LBFGS([params], lr=1, max_iter=900, max_eval=1500,
                            tolerance_grad=1e-7, tolerance_change=1e-12,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = objective(params[:-1], params[-1], X, target, weights, c)
        loss.backward()
        return loss

    iterations = calls = restarts = 0
    while True:
        opt.param_groups[0].update(max_iter=900-iterations, max_eval=1500-calls)
        opt.step(closure)
        loss = closure().item()
        state = opt.state[params]
        iterations += state["n_iter"]
        calls += state["func_evals"] + 1
        grad = params.grad.abs().max().item()
        if grad <= 1e-6 or iterations >= 900 or calls >= 1498 or not np.isfinite(loss):
            break
        opt.state.clear()
        restarts += 1
    diag = dict(iterations=iterations, evaluations=calls, restarts=restarts, gradient_inf=grad,
                loss=loss, counts=counts.tolist(), class_weights=by_grade.tolist())
    if not (np.isfinite(loss) and grad <= 1e-6 and calls <= 1500):
        raise RuntimeError((n, gamma, c, diag))
    coeff = params.detach().clone()
    coeff[-1] -= torch.from_numpy(center) @ coeff[:-1]
    return predict(v, coeff.numpy()), coeff.numpy(), diag
