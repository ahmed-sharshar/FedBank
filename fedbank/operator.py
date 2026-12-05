"""The one operator of FedBank: an update seen through a hospital's activations (Sec. 3.2 of the paper).

For one adapted matrix W0 (d_out x d_in), let C be the second moment of its input tokens over a hospital's panel,
C = sum_x sum_{a in tokens(x)} a a^T. The squared effect of an update M on these tokens is ||M C^{1/2}||_F^2, and

    Pi_k(M; C) = argmin_{rank N <= k} ||(M - N) C^{1/2}||_F = U_k U_k^T M,

with U_k the k leading eigenvectors of M C M^T. The result is stored as balanced factors B = U_k P Sigma^{1/2},
A = Sigma^{1/2} Q^T, where U_k^T M = P Sigma Q^T. With C = I this is the truncated SVD.

FedBank uses the operator three times (plus once inside Learn, ``place_adapter``):

* Read     every peer expert E_k is read into rank r under the receiving hospital's C_t       -> ``read``
* Learn    the own adapter starts at U U^T W_c, U chosen among the leading eigenvectors of
           W_c C_t' W_c^T by the loss gradient                                                  -> ``place_adapter``
* Publish  the trained update U_t is compressed to rank R = 3r under the hospital's C_t*        -> ``compress``

Updates are stacks of low-rank summands {(layer, op): (B (k, out, r), A (k, r, in))}, i.e. M = sum_k B_k A_k.
All linear algebra runs in float64; factors are returned in float32.
"""
from __future__ import annotations

import torch


def flatten(b, a):
    """(B (out, k r), A (k r, in)) with B A = sum_k B_k A_k, for a stack b (k, out, r), a (k, r, in)."""
    return b.permute(1, 0, 2).reshape(b.shape[1], -1), a.reshape(-1, a.shape[-1])


def second_moments(model, panel, factors, device):
    """{(layer, op): C} with C = sum over the panel's images and tokens of a a^T at the INPUT of every adapted matrix,
    for the network W0 + ``factors`` (the ViT's AB format; None = the backbone W0)."""
    modules = model.vit.adapted_layers()
    cov = {s: torch.zeros(m.in_features, m.in_features, device=device) for s, m in modules.items()}
    hooks = []
    for s, module in modules.items():
        def hook(mod, args, out, s=s):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            cov[s].addmm_(x.T, x)
        hooks.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            for x, _ in panel:
                model.vit(x.to(device, non_blocking=True), AB=factors)
    finally:
        for h in hooks:
            h.remove()
    return cov


@torch.no_grad()
def read(b, a, cov, r):
    """Read: Pi_r(E; C) of a peer expert E = sum_k B_k A_k (b (k, out, r'), a (k, r', in)), as (B (out, r), A (r, in)).

    Computed in the column space of E: with E = Bf Af and Bf = Q R, the eigenvectors of E C E^T are Q times those of
    R (Af C Af^T) R^T, a (k r') x (k r') problem. An expert of rank below r is kept whole (zero-padded factors)."""
    bf, af = flatten(b.double(), a.double())
    q, rb = torch.linalg.qr(bf)
    evals, evecs = torch.linalg.eigh(rb @ (af @ cov.double() @ af.T) @ rb.T)
    k = min(r, evecs.shape[1])
    U = q @ evecs[:, -k:].flip(1)                                    # k leading eigenvectors of E C E^T
    P, sig, Qt = torch.linalg.svd((U.T @ bf) @ af, full_matrices=False)
    B, A = U @ P * sig.sqrt(), sig.sqrt()[:, None] * Qt               # balanced factors of U U^T E
    if k < r:
        B = torch.cat([B, B.new_zeros(B.shape[0], r - k)], 1)
        A = torch.cat([A, A.new_zeros(r - k, A.shape[1])], 0)
    return B.float().contiguous(), A.float().contiguous()


@torch.no_grad()
def compress(b, a, cov, R):
    """Publish: Pi_R(U; C) of an update U = sum_k B_k A_k, as (B (out, R), A (R, in), captured), with ``captured`` the
    share of U's effect on the hospital's tokens, tr(U C U^T), that the published expert keeps. Same operator as
    ``read``, computed on the dense update (R is close to the update's rank here)."""
    bf, af = flatten(b, a)
    S = bf.double() @ af.double()                                    # (out, in)
    evals, evecs = torch.linalg.eigh(S @ cov.double() @ S.T)
    U = evecs[:, -R:].flip(1)
    captured = float(evals[-R:].clamp_min(0).sum() / evals.clamp_min(0).sum().clamp_min(1e-30))
    P, sig, Qt = torch.linalg.svd(U.T @ S, full_matrices=False)
    B, A = U @ P * sig.sqrt(), sig.sqrt()[:, None] * Qt
    return B.float().contiguous(), A.float().contiguous(), captured


@torch.no_grad()
def place_adapter(w_c, cov, grad, r, pool):
    """Learn: the starting point of the own rank-r adapter in one adapted matrix, as (B0 (out, r), A0 (r, in)).

    1. the ``pool`` leading eigenvectors of W_c C W_c^T: where the current weights W_c act most on the hospital's
       tokens (C measured at W_c);
    2. of these, the r with the largest gradient energy ||u^T G||^2 (G: the mean cross-entropy gradient of the
       matrix on the panel), the columns of U;
    3. B0 A0 = U U^T W_c in balanced factors.
    The adapter starts at (B, A) = (B0, A0) and the frozen copy B0 A0 is subtracted, so the network is unchanged."""
    w_c = w_c.double()
    evals, evecs = torch.linalg.eigh(w_c @ cov.double() @ w_c.T)
    candidates = evecs[:, -min(pool, evecs.shape[1]):]
    energy = (candidates.T @ grad.double()).pow(2).sum(1)
    U = candidates[:, energy.argsort(descending=True)[:r]]
    P, sig, Qt = torch.linalg.svd(U.T @ w_c, full_matrices=False)
    B0 = (U @ P * sig.sqrt()).float().contiguous()
    A0 = (sig.sqrt()[:, None] * Qt).float().contiguous()
    return B0, A0
