"""Cross-check single-image Stage 7.1 operation counts on synthetic CPU inputs."""
import csv
import json
from collections import Counter
from math import prod
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from extract_stage4 import MODEL, SIZE
from stage64_cd import Head, PATCHES, WIDTH
from stage66_fusion import EPS, _mix, _normalize, _softmax

OUT = Path("reports/aptos_linear_probe/stage7_1/run01")
PRIVATE = Path("artifacts/aptos_lp/stage7_1/run01/ops")
C = 5


def softmax_counts(elements, groups):
    # Per row: maximum, subtract, exp, sum, divide.
    return Counter(compare=elements-groups, subtract=elements, exp=elements,
                   add=elements-groups, divide=elements)


class Trace(TorchDispatchMode):
    """Separate contraction, scalar arithmetic, and excluded structural operators."""

    def __init__(self):
        self.rows = []
        self.scope = ""
        self.macs = Counter()
        self.scalar = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        op = func._schema.name.split("::")[1]
        macs = 0
        scalar = Counter()
        shape = tuple(result.shape) if isinstance(result, torch.Tensor) else None
        a = args[0] if args else None
        if op in {"convolution", "conv2d"}:
            w = args[1]
            macs = prod(shape) * prod(w.shape[1:])
            scalar["add"] = prod(shape) if args[2] is not None else 0
        elif op == "linear":
            macs = prod(shape) * a.shape[-1]
            scalar["add"] = prod(shape) if len(args) > 2 and args[2] is not None else 0
        elif op in {"mm", "bmm", "addmm", "matmul"}:
            left = args[1] if op == "addmm" else a
            macs = prod(shape) * left.shape[-1]
            if op == "addmm":
                scalar["add"] = prod(shape)
        elif op in {"scaled_dot_product_attention", "_scaled_dot_product_flash_attention_for_cpu"}:
            q, k, v = args[:3]
            pairs = prod(q.shape[:-1]) * k.shape[-2]
            macs = pairs * (q.shape[-1] + v.shape[-1])
            scalar = softmax_counts(pairs, prod(q.shape[:-1]))
            scalar["multiply"] = pairs
        elif op in {"_softmax", "softmax"}:
            scalar = softmax_counts(a.numel(), a.numel() // a.shape[args[1]])
        elif op in {"native_layer_norm", "layer_norm"}:
            n = prod(args[1])
            groups = a.numel() // n
            # Conceptual mean/variance, epsilon, inverse sqrt, affine.
            scalar.update(add=2*(a.numel()-groups)+groups+a.numel(),
                          subtract=a.numel(), multiply=3*a.numel(),
                          divide=2*groups, rsqrt=groups)
        elif op in {"sum", "mean", "amax"}:
            scalar["compare" if op == "amax" else "add"] = a.numel()-prod(shape)
            if op == "mean":
                scalar["divide"] = prod(shape)
        elif op in {"add", "sub", "rsub", "mul", "mul_", "div", "tanh", "gelu", "exp", "log", "clamp_min"}:
            kind = dict(sub="subtract", rsub="subtract", mul="multiply", mul_="multiply",
                        div="divide", clamp_min="compare").get(op, op)
            if self.scope == "head" and op == "mul" and a.shape == (1, C, WIDTH):
                macs = a.numel()
            else:
                scalar[kind] = prod(shape)
        elif op == "dropout":
            assert not args[2]
        elif op not in {"flatten", "reshape", "contiguous", "view", "_unsafe_view", "transpose", "t", "permute",
                        "slice", "select", "unsqueeze", "squeeze", "expand",
                        "cat", "clone", "detach", "unbind", "split", "alias",
                        "as_strided", "stack", "_to_copy", "lift_fresh"}:
            raise ValueError(f"Unclassified operator {func} in {self.scope}")
        if self.scope == "head" and op == "sum" and a.shape == (1, C, WIDTH):
            scalar.clear()
        self.macs[self.scope] += macs
        self.scalar.update(scalar)
        self.rows.append(dict(scope=self.scope, operator=str(func), macs=macs,
                              scalar=dict(scalar), output_shape=shape))
        return result


def trace_network(net, shape_expected, run, base_scope):
    trace = Trace()
    trace.scope = base_scope
    handles = []
    stack = []

    def pre(label):
        def enter(module, args):
            stack.append(trace.scope)
            trace.scope = label
        return enter

    def leave(module, args, result):
        trace.scope = stack.pop()

    for label, module in net.named_modules():
        if label in shape_expected:
            handles.extend((module.register_forward_pre_hook(pre(label)),
                            module.register_forward_hook(leave)))
    try:
        with trace:
            run()
    finally:
        for handle in handles:
            handle.remove()
    return trace


def check_macs(expected, trace):
    actual = {key: val for key, val in trace.macs.items() if val}
    if expected != actual:
        raise ValueError(f"Layer MAC mismatch: expected {expected}, traced {actual}")


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    net = timm.create_model(MODEL, img_size=SIZE, num_classes=0, pretrained=False).eval()
    net.global_pool = "avg"
    n = PATCHES + 5
    assert SIZE == (392, 392) and net.num_prefix_tokens == 5 and len(net.blocks) == 12
    expected = {"patch_embed.proj": PATCHES * 3 * 14**2 * WIDTH}
    for i in range(len(net.blocks)):
        prefix = f"blocks.{i}"
        expected.update({
            f"{prefix}.attn": 2*n*n*WIDTH,
            f"{prefix}.attn.qkv": n*WIDTH*(3*WIDTH),
            f"{prefix}.attn.proj": n*WIDTH*WIDTH,
            f"{prefix}.mlp.fc1": n*WIDTH*(4*WIDTH),
            f"{prefix}.mlp.fc2": n*(4*WIDTH)*WIDTH,
        })
    image = torch.zeros(1, 3, *SIZE)
    backbone = trace_network(net, expected, lambda: net(image), "backbone")
    check_macs(expected, backbone)
    backbone_macs = sum(expected.values())

    g = torch.zeros(1, WIDTH)
    x = torch.zeros(1, PATCHES, WIDTH)
    head = Head("D-Count", torch.full((1, C, 1), 0.5)).eval()
    head_expected = {
        "global_head": WIDTH*C,
        "project": PATCHES*WIDTH*64,
        "shared": PATCHES*64,
        "category": PATCHES*64*C,
        "head": PATCHES*WIDTH*C+WIDTH*C,
    }
    local = trace_network(head, head_expected, lambda: head(g, x).softmax(-1), "head")
    check_macs(head_expected, local)
    head_components = dict(global_linear=WIDTH*C, local_projection=PATCHES*WIDTH*64,
                           shared_attention=PATCHES*64, category_attention=PATCHES*64*C,
                           weighted_pool=PATCHES*WIDTH*C, local_classifier=WIDTH*C)
    head_trace = dict(global_linear=local.macs["global_head"],
                      local_projection=local.macs["project"],
                      shared_attention=local.macs["shared"],
                      category_attention=local.macs["category"],
                      weighted_pool=sum(r["macs"] for r in local.rows if r["operator"] == "aten.bmm.default"),
                      local_classifier=sum(r["macs"] for r in local.rows
                                           if r["scope"] == "head" and r["operator"] == "aten.mul.Tensor"))
    assert head_components == head_trace

    extended = torch.ones(1, WIDTH+1, dtype=torch.float64)
    weight = torch.zeros(WIDTH+1, C, dtype=torch.float64)
    lp = Trace()
    lp.scope = "lp"
    with lp:
        (extended @ weight).softmax(-1)
    check_macs({"lp": (WIDTH+1)*C}, lp)
    p = torch.rand((1, 5, C), dtype=torch.float64).softmax(-1)
    fusion = {}
    for recipe in ("T2", "T2c", "T5"):
        trace = Trace()
        trace.scope = "fusion"
        weights = torch.rand((C, 5), dtype=p.dtype).softmax(-1)
        temperature = torch.tensor([0.5, 1, 2, 0.5, 1], dtype=p.dtype)[:, None]
        with trace:
            if recipe == "T5":
                values = torch.bmm(p.transpose(1, 2).reshape(C, 1, 5),
                                   weights.reshape(C, 5, 1)).reshape(1, C)
            elif recipe == "T2c":
                values = (p.clamp_min(EPS).log()/temperature).softmax(-1).mean(1)
            else:
                values = p.mean(1)
            result = values/values.sum(-1, keepdim=True)
        reference = p.numpy()
        if recipe == "T5":
            reference = _mix(reference, weights.numpy())
        else:
            if recipe == "T2c":
                reference = _softmax(np.log(np.maximum(reference, EPS)) / temperature.numpy())
            reference = _normalize(reference.mean(axis=1))
        np.testing.assert_allclose(result.numpy(), reference, rtol=0, atol=1e-14)
        check_macs({"fusion": 25} if recipe == "T5" else {}, trace)
        fusion[recipe] = trace
    assert fusion["T2"].scalar == Counter(add=24, divide=10)
    assert fusion["T2c"].scalar == (
        fusion["T2"].scalar + softmax_counts(25, 5) + Counter(compare=25, log=25, divide=25))
    assert fusion["T5"].scalar == Counter(add=4, divide=5)

    scalar_by_component = {
        "global_linear": Counter(add=C),
        "local_projection": Counter(add=PATCHES*64, tanh=PATCHES*64),
        "shared_attention": Counter(add=PATCHES)+softmax_counts(PATCHES, 1),
        "category_attention": Counter(add=PATCHES*C)+softmax_counts(PATCHES*C, C),
        "weighted_pool": Counter(subtract=C, multiply=2*PATCHES*C, add=PATCHES*C),
        "local_classifier": Counter(add=C)+softmax_counts(C, 1),
    }
    assert sum(scalar_by_component.values(), Counter()) == local.scalar, (
        scalar_by_component, local.scalar)

    rows = []
    recipes = ("LP", "LP", "LP", "T0", "T2", "T2c", "T5", "T5", "T2")
    for i, recipe in enumerate(recipes):
        for route in ("cached", "full"):
            components = []
            if route == "full":
                components.append(("backbone", 1, backbone_macs, sum(backbone.macs.values()), backbone.scalar))
            if recipe == "LP":
                components.append(("global_linear", 1, (WIDTH+1)*C, lp.macs["lp"], lp.scalar))
            else:
                copies = 1 if recipe == "T0" else 5
                for component, macs in head_components.items():
                    scalar = Counter({key: val*copies
                                      for key, val in scalar_by_component[component].items()})
                    components.append((component, copies, macs*copies, head_trace[component]*copies, scalar))
                if recipe in fusion:
                    tr = fusion[recipe]
                    components.append(("fusion", 1, 25 if recipe == "T5" else 0, tr.macs["fusion"], tr.scalar))
            totals = (sum(c[2] for c in components), sum(c[3] for c in components),
                      sum((c[4] for c in components), Counter()))
            for component, executions, macs, traced_macs, scalar in components+[("total", "", *totals)]:
                rows.append(dict(method=f"M{i}", route=route, component=component,
                                 executions=executions, macs=macs, flops=2*macs,
                                 trace_macs=traced_macs, scalar_ops=sum(scalar.values()),
                                 scalar_breakdown=json.dumps(dict(scalar), sort_keys=True)))
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    evidence = dict(torch_version=torch.__version__, timm_version=timm.__version__,
                    device="cpu", samples="synthetic", image_shape=list(image.shape),
                    model=MODEL, backbone_expected=expected, head_expected=head_expected,
                    head_components=head_components,
                    traces={name: trace.rows for name, trace in
                            {"backbone": backbone, "head": local, "lp": lp, **fusion}.items()},
                    coverage=dict(
                        flops="Two per MAC; scalar_ops uses logical counts, including one per special-function evaluation.",
                        sdpa="Fused operator expanded to two contractions, score scaling, and conceptual softmax.",
                        local_classifier="Elementwise product followed by the sum is one dot product per class.",
                        normalization="Conceptual two-pass layer normalization; kernel internals can differ.",
                        fusion="Torch CPU equivalent of NumPy fusion; excludes contract validation.",
                        excluded="Host checks, setup, input preprocessing, allocation and data movement, layout and dtype conversions, hardware special-function internals.",
                        sharing="A0 and A1 use the same architecture; head counts are invariant across weights and seeds."))
    (PRIVATE/"trace.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
    with (OUT/"operations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(expected)} backbone scopes and {len(rows)} operation rows")


if __name__ == "__main__":
    run()
