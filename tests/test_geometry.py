"""Unit tests for the diffgeom package."""

from __future__ import annotations

import torch

from diffgeom import (
    MoonsMLP,
    SimpleCifarCNN,
    __version__,
    analytic_head_subspace_loss,
    analytic_head_subspace_predict,
    anisotropy_margin_loss,
    beltrami_shear_loss,
    beltrami_shear_predict,
    build_beltrami_prototypes,
    build_bures_wasserstein_prototypes,
    build_dewitt_simplex_prototypes,
    build_grassmann_prototypes,
    build_knn_jet_operator,
    build_log_fiber_prototypes,
    build_metric_barrier_pairs,
    build_plucker_prototypes,
    bures_wasserstein_geodesic_interp,
    bures_wasserstein_loss,
    bures_wasserstein_predict,
    compute_2d_slice_central_jacobian_and_flatness,
    compute_2d_slice_curvature,
    compute_2d_slice_jacobian,
    compute_2d_slice_metric,
    compute_beltrami_coeff,
    compute_bures_wasserstein_dist_sq,
    compute_bures_wasserstein_matched_dist_sq,
    compute_canonical_2frame,
    compute_coupled_dewitt_metric,
    compute_coupled_geometric_metric,
    compute_data_information_matrix,
    compute_dewitt_dist_sq,
    compute_fast_graph_geometry,
    compute_fd_graph_curvature,
    compute_fd_pullback_metric,
    compute_gauss_map_frame,
    compute_grassmann_chordal_dist_sq,
    compute_knn_jet_geometry,
    compute_layer_geometry,
    compute_layer_jacobian,
    compute_layer_pullback_metric,
    compute_parameter_fim,
    compute_pca_tangent_basis,
    compute_plucker_bivector_cos,
    compute_poincare_dist_sq,
    compute_sketched_plane_curvature,
    compute_sketched_pullback_metric,
    compute_spectral_eccentricity,
    compute_uncoupled_coord_metric,
    coupled_subspace_orthogonality_loss,
    coupled_subspace_predict,
    curvature_margin_loss,
    dewitt_simplex_loss,
    dewitt_simplex_predict,
    discrete_gauss_turning_loss,
    discrete_gauss_turning_predict,
    fibered_dewitt_simplex_loss,
    fibered_dewitt_simplex_predict,
    fit_grassmann_class_centroids,
    flatten_params,
    geodesic_barrier_loss,
    geodesic_knn_predict,
    get_synthetic_dataset,
    gram_subspace_orthogonality_loss,
    grassmann_gauss_map_loss,
    grassmann_gauss_map_predict,
    hyperboloid_dewitt_dist_sq,
    log_fiber_dewitt_loss,
    log_fiber_dewitt_predict,
    midpoint_polygonal_barrier_loss,
    plucker_bivector_loss,
    plucker_bivector_predict,
    polygonal_barrier_knn_predict,
    sample_stiefel_2frame,
    scalar_geometric_predict,
    sketched_param_subspace_loss,
    sketched_param_subspace_predict,
    spectral_eccentricity_loss,
    spectral_eccentricity_predict,
    sym2_to_hyperboloid,
    volume_contrastive_loss,
    woodbury_coupled_ngd_direction,
)
from diffgeom.geometry import _christoffel_and_curvature_from_g_single, _sym2_inv_sqrt_analytic


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_synthetic_datasets_binary_and_multiclass() -> None:
    for ds_name, extra in [
        ("moons", {}),
        ("circles", {"factor": 0.45}),
        ("blobs", {"cluster_std": 0.65}),
        ("classification", {"class_sep": 1.3}),
        ("gaussian_quantiles", {"cov": 1.2}),
    ]:
        for n_cls in (2, 3):
            X_tr, y_tr, X_te, y_te = get_synthetic_dataset(
                dataset_name=ds_name,
                n_train=60,
                n_test=30,
                n_classes=n_cls,
                noise=0.10,
                seed=42,
                **extra,
            )
            assert X_tr.shape == (60, 2)
            assert X_te.shape == (30, 2)
            assert int(y_tr.unique().numel()) == n_cls
            assert int(y_te.unique().numel()) == n_cls


def test_analytical_sphere_and_saddle_curvature() -> None:
    R_s = 2.0
    g_sphere = lambda x: ((2.0 * R_s**2 / (R_s**2 + torch.sum(x**2))) ** 2) * torch.eye(2, dtype=x.dtype)
    _, _, _, K_sphere = _christoffel_and_curvature_from_g_single(g_sphere)(
        torch.tensor([0.8, -0.6], dtype=torch.float64)
    )
    assert abs(K_sphere.item() - 0.25) < 1e-10

    g_saddle = lambda x: torch.eye(2, dtype=x.dtype) + torch.outer(
        torch.stack([2.0 * x[0], -1.5 * x[1]]),
        torch.stack([2.0 * x[0], -1.5 * x[1]]),
    )
    _, _, _, K_saddle = _christoffel_and_curvature_from_g_single(g_saddle)(
        torch.zeros(2, dtype=torch.float64)
    )
    assert abs(K_saddle.item() - (-3.0)) < 1e-10


def test_gauss_equation_and_e2_symmetry_quotient() -> None:
    X_tr, _, _, _ = get_synthetic_dataset("moons", n_train=32, n_test=16, n_classes=2, seed=7)
    model = MoonsMLP(layer_dims=[2, 6, 4, 2], activation="tanh", output_activation="identity", seed=7)

    ref_geom = compute_layer_geometry(model, X_tr, layer_idx=model.num_layers, metric_mode="graph")
    g_fast, K_fast = compute_fast_graph_geometry(model, X_tr)
    assert torch.allclose(g_fast, ref_geom["g"], atol=1e-12)
    assert torch.allclose(K_fast, ref_geom["K"], atol=1e-12)

    # Pure output translation along final bias must lie in exact nullspace of DeWitt metric
    G_dw = compute_coupled_dewitt_metric(model, X_tr, metric_mode="graph", damping=0.0)
    P = flatten_params(dict(model.named_parameters())).numel()
    v_trans = torch.zeros(P, dtype=torch.float64)
    v_trans[-2] = 1.0
    assert abs(float(v_trans @ (G_dw @ v_trans))) < 1e-24


def test_custom_activations_multiclass_losses_and_efficient_operators() -> None:
    X_tr, y_tr, _, _ = get_synthetic_dataset("blobs", n_train=48, n_test=24, n_classes=3, seed=7)
    model = MoonsMLP(
        layer_dims=[2, 6, 8, 3],
        activation="gelu",
        output_activation="tanh",
        seed=7,
    )
    P = flatten_params(dict(model.named_parameters())).numel()

    fim, _ = compute_parameter_fim(model, X_tr[:20])
    dim_mat = compute_data_information_matrix(model, X_tr[:20])
    g_unc = compute_uncoupled_coord_metric(model, X_tr[:20])
    assert fim.shape == (P, P)
    assert dim_mat.shape == (20, 2, 2)
    assert g_unc.shape == (P, P)

    for task in ("curvature", "volume", "anisotropy"):
        G_cp = compute_coupled_geometric_metric(model, X_tr[:20], y_tr[:20], task=task, n_classes=3)
        assert G_cp.shape == (P, P) and torch.isfinite(G_cp).all()

    g_graph, K_graph = compute_fast_graph_geometry(model, X_tr[:20])
    l_curv, _ = curvature_margin_loss(K_graph, y_tr[:20], g_graph, n_classes=3)
    l_curv.backward()
    grad_flat = torch.cat(
        [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in model.parameters()]
    )
    nat_dir, r_norm = woodbury_coupled_ngd_direction(
        model, X_tr[:16], y_tr[:16], grad_flat, task="curvature", n_classes=3
    )
    assert nat_dir.shape == (P,) and r_norm > 0.0

    g_euc = compute_layer_pullback_metric(model, X_tr[:20], layer_idx=model.num_layers, metric_mode="euclidean")
    l_vol, _ = volume_contrastive_loss(g_euc, y_tr[:20], n_classes=3)
    l_ani, _ = anisotropy_margin_loss(g_graph, y_tr[:20], n_classes=3)
    preds = scalar_geometric_predict(K_graph, n_classes=3)
    assert preds.shape == (20,) and torch.isfinite(l_vol) and torch.isfinite(l_ani)

    g_fd = compute_fd_pullback_metric(model, X_tr[:20])
    g_fdk, K_fdk = compute_fd_graph_curvature(model, X_tr[:20])
    knn_idx, jet_op = build_knn_jet_operator(X_tr)
    g_knn, K_knn = compute_knn_jet_geometry(model, X_tr, knn_idx, jet_op)
    g_sk, _ = compute_sketched_pullback_metric(model, X_tr[:20])
    _, K_sk = compute_sketched_plane_curvature(model, X_tr[:20])
    assert all(torch.isfinite(t).all() for t in (g_fd, g_fdk, K_fdk, g_knn, K_knn, g_sk, K_sk))


def test_symmetric_coupled_multiclass_losses() -> None:
    # 1. Exact pairwise DeWitt equidistance for C = 2, 3, 4
    for c_cnt in (2, 3, 4):
        protos, proto_isq = build_dewitt_simplex_prototypes(c_cnt, tau=0.75)
        dists = []
        for i in range(c_cnt):
            for j in range(i + 1, c_cnt):
                ev = torch.linalg.eigvalsh(proto_isq[i] @ protos[j] @ proto_isq[i])
                dists.append(torch.sqrt((torch.log(ev) ** 2).sum()).item())
        assert max(dists) - min(dists) < 1e-13

    # 2. Exact S_3 label-permutation invariance across all three symmetric losses
    X_tr, y_tr, X_te, _ = get_synthetic_dataset("blobs", n_train=36, n_test=18, n_classes=3, seed=11)
    model = MoonsMLP(layer_dims=[2, 6, 2], activation="tanh", output_activation="identity", seed=7)
    g_graph = compute_fd_pullback_metric(model, X_tr, metric_mode="graph")
    _, proto_isq3 = build_dewitt_simplex_prototypes(3, tau=0.75)

    perm = torch.tensor([2, 0, 1], dtype=torch.long)
    y_perm = perm[y_tr]
    inv_perm = torch.argsort(perm)

    # Permuting y AND prototype assignment identically must preserve loss to machine precision
    l_orig, _ = dewitt_simplex_loss(g_graph, y_tr, proto_isq3)
    l_perm, _ = dewitt_simplex_loss(g_graph, y_perm, proto_isq3[inv_perm])
    assert abs(l_orig.item() - l_perm.item()) < 1e-13
    preds_dw = dewitt_simplex_predict(g_graph, proto_isq3)
    assert preds_dw.shape == (36,)

    # Geodesic barrier loss is strictly invariant under any label permutation without prototype relabeling
    s1, d1, s2, d2 = build_metric_barrier_pairs(X_tr, y_tr, k_same=4, k_diff=5)
    s1p, d1p, s2p, d2p = build_metric_barrier_pairs(X_tr, y_perm, k_same=4, k_diff=5)
    g_euc = compute_fd_pullback_metric(model, X_tr, metric_mode="euclidean")
    lb_orig, _ = geodesic_barrier_loss(g_euc, X_tr, s1, d1, s2, d2)
    lb_perm, _ = geodesic_barrier_loss(g_euc, X_tr, s1p, d1p, s2p, d2p)
    assert abs(lb_orig.item() - lb_perm.item()) < 1e-14
    preds_gb = geodesic_knn_predict(model, X_te, X_tr, y_tr, n_classes=3)
    assert preds_gb.shape == (18,)

    # Coupled subspace orthogonality loss is strictly invariant under any label permutation
    lc_orig, _ = coupled_subspace_orthogonality_loss(model, X_tr, y_tr, use_fd=True)
    lc_perm, _ = coupled_subspace_orthogonality_loss(model, X_tr, y_perm, use_fd=True)
    assert abs(lc_orig.item() - lc_perm.item()) < 1e-14
    preds_cs, _ = coupled_subspace_predict(model, X_te, X_tr, y_tr, n_classes=3, use_fd=True)
    assert preds_cs.shape == (18,)

    # Fibered (Sym^+_2)^C DeWitt simplex loss & predict for large C (e.g. C = 6) and d_0 >= 2
    X6, y6, X6_te, _ = get_synthetic_dataset("blobs", n_train=36, n_test=18, n_classes=6, input_dim=4, seed=19)
    q6 = compute_canonical_2frame(X6)
    m_fib = MoonsMLP(layer_dims=[4, 8, 12], activation="tanh", output_activation="identity", seed=7)
    lf_0, _ = fibered_dewitt_simplex_loss(m_fib, X6, y6, n_classes=6, frame_2d=q6)
    preds_fib = fibered_dewitt_simplex_predict(m_fib, X6_te, n_classes=6, frame_2d=q6)
    assert torch.isfinite(lf_0) and preds_fib.shape == (18,)



def test_scalable_highdim_manyclass_losses() -> None:
    torch.manual_seed(0)
    # 1. Exact Minkowski-hyperboloid DeWitt formula matches 2x2 generalized eigenvalue formula
    a_rand = torch.randn(24, 2, 2, dtype=torch.float64)
    g_spd = torch.eye(2, dtype=torch.float64) + torch.einsum("nai,naj->nij", a_rand, a_rand)
    protos, proto_isq = build_dewitt_simplex_prototypes(4, tau=0.75)
    d2_eig = compute_dewitt_dist_sq(g_spd, proto_isq)
    sg, ug = sym2_to_hyperboloid(g_spd)
    sp, up = sym2_to_hyperboloid(protos)
    up_mink = up * torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)
    d2_hyp = hyperboloid_dewitt_dist_sq(sg[:, None, None], ug[:, None, None, :], sp[None, :, None], up_mink[None, :, None, :])
    assert (d2_hyp - d2_eig).abs().max().item() < 1e-9

    # 2. Exact Gram trace identity matches explicit O(C^2) off-diagonal class-subspace overlap
    w_raw = torch.randn(30, 3, 8, dtype=torch.float64)
    w_hat = w_raw / torch.sqrt((w_raw * w_raw).sum(dim=(-2, -1), keepdim=True))
    y_lbl = torch.arange(30) % 6
    _, info_gram = gram_subspace_orthogonality_loss(w_hat, y_lbl)
    w_cls = []
    for c in range(6):
        wc = w_hat[y_lbl == c].mean(dim=0)
        w_cls.append(wc / torch.sqrt((wc * wc).sum() + 1e-8))
    w_cls_t = torch.stack(w_cls, dim=0)
    pair_sq = (torch.einsum("car,dbr->cdab", w_cls_t, w_cls_t) ** 2).sum(dim=(-2, -1))
    explicit_off = (pair_sq * (1.0 - torch.eye(6, dtype=torch.float64))).sum().item() / 30.0
    assert abs(info_gram["mean_cross_cls_sq"] - explicit_off) < 1e-13

    # 3. High-d_0 + multiclass forward/backward and prediction smoke tests (d_0 = 16, C = 8)
    X_tr, y_tr, X_te, _ = get_synthetic_dataset("blobs", n_train=48, n_test=24, n_classes=8, input_dim=16, seed=5)
    q0 = compute_canonical_2frame(X_tr)
    assert q0.shape == (16, 2)
    assert torch.allclose(q0.T @ q0, torch.eye(2, dtype=torch.float64), atol=1e-12)

    k_fib, s_p8, u_p8 = build_log_fiber_prototypes(8)
    assert k_fib == 3
    net_lf = MoonsMLP(layer_dims=[16, 12, 2 * k_fib], seed=3)
    loss_lf, _ = log_fiber_dewitt_loss(net_lf, X_tr, y_tr, k_fib, q0, s_p8, u_p8, m_neg=4)
    loss_lf.backward()
    assert log_fiber_dewitt_predict(net_lf, X_te, k_fib, q0, s_p8, u_p8).shape == (24,)

    s_s, d_s, s_d, d_d = build_metric_barrier_pairs(X_tr, y_tr, k_same=3, k_diff=5)
    net_2d = MoonsMLP(layer_dims=[16, 16, 2], seed=3)
    loss_mb, _ = midpoint_polygonal_barrier_loss(net_2d, X_tr, s_s, d_s, s_d, d_d)
    loss_mb.backward()
    assert polygonal_barrier_knn_predict(net_2d, X_te, X_tr, y_tr, n_classes=8).shape == (24,)

    net_2d.zero_grad(set_to_none=True)
    loss_ah, _ = analytic_head_subspace_loss(net_2d, X_tr, y_tr, q0)
    loss_ah.backward()
    assert analytic_head_subspace_predict(net_2d, X_te, X_tr, y_tr, n_classes=8, frame_2d=q0).shape == (24,)

    net_2d.zero_grad(set_to_none=True)
    loss_sp, _ = sketched_param_subspace_loss(net_2d, X_tr, y_tr, q0, r_probes=4)
    loss_sp.backward()
    assert sketched_param_subspace_predict(net_2d, X_te, X_tr, y_tr, n_classes=8, frame_2d=q0, r_probes=6).shape == (24,)



def test_blobs_five_classes_separable_and_synced() -> None:
    # Even when centers=5 is passed with default n_classes=2 or n_classes=5, 5 well-separated classes are returned
    _, y_tr, _, y_te = get_synthetic_dataset(
        "blobs", n_train=150, n_test=50, n_classes=5, centers=5, cluster_std=1.0, seed=42
    )
    assert int(y_tr.max().item()) == 4
    assert int(y_te.max().item()) == 4
    # If n_classes is later changed to 3 while centers=5 remains in kwargs, n_classes=3 takes precedence
    _, y3, _, _ = get_synthetic_dataset(
        "blobs", n_train=90, n_test=30, n_classes=3, centers=5, cluster_std=1.0, seed=42
    )
    assert int(y3.max().item()) == 2


def test_extended_2d_slice_losses_bures_grassmann_plucker() -> None:
    torch.manual_seed(123)

    # 1. Analytic Cayley-Hamilton 2x2 SPD inverse square root stays smooth at repeated eigenvalues
    g_iso = (3.5 * torch.eye(2, dtype=torch.float64)).unsqueeze(0).clone().requires_grad_(True)
    g_isq = _sym2_inv_sqrt_analytic(g_iso)
    assert torch.allclose(g_isq @ g_iso @ g_isq, torch.eye(2, dtype=torch.float64).unsqueeze(0), atol=1e-12)
    g_isq.sum().backward()
    assert g_iso.grad is not None and torch.isfinite(g_iso.grad).all()

    # 2. 2D-slice Jacobian & metric: exact AD (use_fd=False) matches full J_x @ Q, and FD matches AD
    X_hi, y_hi, X_hi_te, _ = get_synthetic_dataset(
        "blobs", n_train=40, n_test=20, n_classes=5, input_dim=8, seed=13
    )
    q_hi = compute_canonical_2frame(X_hi)
    m_hi = MoonsMLP(layer_dims=[8, 12, 10], activation="gelu", output_activation="identity", seed=7)
    J_ad = compute_2d_slice_jacobian(m_hi, X_hi, frame_2d=q_hi, use_fd=False)
    J_fd = compute_2d_slice_jacobian(m_hi, X_hi, frame_2d=q_hi, use_fd=True, h=1e-5)
    J_full = compute_layer_jacobian(m_hi, X_hi, layer_idx=m_hi.num_layers)
    assert torch.allclose(J_ad, torch.einsum("nai,ik->nak", J_full, q_hi), atol=1e-12)
    assert torch.allclose(J_fd, J_ad, atol=1e-4)

    g_ad = compute_2d_slice_metric(m_hi, X_hi, frame_2d=q_hi, metric_mode="euclidean", use_fd=False)
    g_fd = compute_2d_slice_metric(m_hi, X_hi, frame_2d=q_hi, metric_mode="euclidean", use_fd=True, h=1e-5)
    assert torch.allclose(g_fd, g_ad, atol=1e-3)

    # 3. Bures-Wasserstein exact closed form matches matrix sqrt formula + smooth on rank-1 singular g
    for c_cnt in (3, 4):
        p_bw = build_bures_wasserstein_prototypes(c_cnt, metric_mode="euclidean")
        d_mat = compute_bures_wasserstein_dist_sq(p_bw, p_bw, eps=1e-14)
        off = [d_mat[i, j].item() for i in range(c_cnt) for j in range(i + 1, c_cnt)]
        assert max(off) - min(off) < 1e-11

    v = torch.tensor([[1.5, -0.5]], dtype=torch.float64)
    g_sing = (v.T @ v).unsqueeze(0).clone().requires_grad_(True)
    p5 = build_bures_wasserstein_prototypes(5, metric_mode="euclidean")
    d2_sing = compute_bures_wasserstein_dist_sq(g_sing, p5)
    assert torch.isfinite(d2_sing).all()
    d2_sing.sum().backward()
    assert g_sing.grad is not None and torch.isfinite(g_sing.grad).all()

    # 4. Grassmannian: strict mutual orthogonality when d_L >= 2*C + translation invariance
    p_gr_orth = build_grassmann_prototypes(5, output_dim=10, graph_embed=False, seed=0)
    ov_orth = compute_grassmann_chordal_dist_sq(p_gr_orth, p_gr_orth)
    expected_orth = 2.0 * (1.0 - torch.eye(5, dtype=torch.float64))
    assert torch.allclose(ov_orth, expected_orth, atol=1e-12)

    U_hi, _ = compute_gauss_map_frame(m_hi, X_hi, frame_2d=q_hi, graph_embed=False, use_fd=False, eps=1e-12)
    eye2_b = torch.eye(2, dtype=torch.float64).unsqueeze(0).expand(X_hi.shape[0], 2, 2)
    assert torch.allclose(torch.einsum("nmi,nmj->nij", U_hi, U_hi), eye2_b, atol=1e-10)

    # 5. Plucker bivector: Cauchy-Binet matches explicit wedge inner product + flips sign on column swap
    F_a = torch.randn(6, 5, 2, dtype=torch.float64)
    F_b = torch.randn(4, 5, 2, dtype=torch.float64)
    cos_cb = compute_plucker_bivector_cos(F_a, F_b, eps=1e-12)

    def explicit_wedge(F: torch.Tensor) -> torch.Tensor:
        m_dim = F.shape[1]
        comps = []
        for i in range(m_dim):
            for j in range(i + 1, m_dim):
                comps.append(F[:, i, 0] * F[:, j, 1] - F[:, j, 0] * F[:, i, 1])
        w = torch.stack(comps, dim=-1)
        return w / torch.linalg.norm(w, dim=-1, keepdim=True)

    cos_exp = explicit_wedge(F_a) @ explicit_wedge(F_b).T
    assert torch.allclose(cos_cb, cos_exp, atol=1e-11)
    cos_flip = compute_plucker_bivector_cos(F_a[:, :, [1, 0]], F_b, eps=1e-12)
    assert torch.allclose(cos_flip, -cos_cb, atol=1e-11)

    # 6. Full forward, backward, and prediction checks for BOTH use_fd=True and use_fd=False
    #    on both d_L=2 (graph-lifted auto) and d_L=10 (direct ambient) with C=5
    X_2d, y_2d, X_2d_te, _ = get_synthetic_dataset("blobs", n_train=40, n_test=20, n_classes=5, seed=42)
    q_2d = compute_canonical_2frame(X_2d)
    m_2d = MoonsMLP(layer_dims=[2, 10, 10, 2], activation="gelu", output_activation="identity", seed=7)

    configs = [
        (m_2d, X_2d, y_2d, X_2d_te, q_2d, 2, "auto"),
        (m_hi, X_hi, y_hi, X_hi_te, q_hi, 10, False),
    ]
    for mdl, Xtr, ytr, Xte, q_f, out_d, g_emb in configs:
        p_bw = build_bures_wasserstein_prototypes(5, metric_mode="euclidean")
        p_gr = build_grassmann_prototypes(5, output_dim=out_d, graph_embed=g_emb, seed=0)
        p_pl = build_plucker_prototypes(5, output_dim=out_d, graph_embed=g_emb, seed=0)
        for fd_flag in (True, False):
            for loss_call, pred_call in [
                (
                    lambda: bures_wasserstein_loss(mdl, Xtr, ytr, p_bw, frame_2d=q_f, use_fd=fd_flag),
                    lambda: bures_wasserstein_predict(mdl, Xte, p_bw, frame_2d=q_f, use_fd=fd_flag),
                ),
                (
                    lambda: grassmann_gauss_map_loss(
                        mdl, Xtr, ytr, p_gr, frame_2d=q_f, graph_embed=g_emb, use_fd=fd_flag
                    ),
                    lambda: grassmann_gauss_map_predict(
                        mdl, Xte, p_gr, frame_2d=q_f, graph_embed=g_emb, use_fd=fd_flag
                    ),
                ),
                (
                    lambda: plucker_bivector_loss(
                        mdl, Xtr, ytr, p_pl, frame_2d=q_f, graph_embed=g_emb, use_fd=fd_flag
                    ),
                    lambda: plucker_bivector_predict(
                        mdl, Xte, p_pl, frame_2d=q_f, graph_embed=g_emb, use_fd=fd_flag
                    ),
                ),
            ]:
                mdl.zero_grad(set_to_none=True)
                loss_val, info = loss_call()
                assert torch.isfinite(loss_val) and 0.0 <= info["geom_acc"] <= 1.0
                loss_val.backward()
                # Every hidden/output weight (excluding output bias which is gauge-invariant) must get finite grads
                has_nonzero_grad = any(
                    p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0
                    for p in mdl.parameters()
                )
                assert has_nonzero_grad
                preds = pred_call()
                assert preds.shape == (Xte.shape[0],)


def test_cnn_4d_image_2d_slice_and_multifiber_bw() -> None:
    torch.manual_seed(42)
    X_img = torch.randn(8, 3, 32, 32, dtype=torch.float32)
    y_img = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
    Q_img = compute_canonical_2frame(X_img)
    assert Q_img.shape == (3 * 32 * 32, 2)
    assert torch.allclose(Q_img.T @ Q_img, torch.eye(2, dtype=torch.float32), atol=1e-5)

    # Smooth CNN supports both use_fd=True (3N FD) and use_fd=False (exact 2D-slice jacfwd)
    cnn = SimpleCifarCNN(out_dim=16, channels=(8, 16, 16), num_groups=4, seed=7, dtype=torch.float32)
    J_ad = compute_2d_slice_jacobian(cnn, X_img[:4], frame_2d=Q_img, use_fd=False)
    J_fd = compute_2d_slice_jacobian(cnn, X_img[:4], frame_2d=Q_img, use_fd=True, h=3e-2)
    assert J_ad.shape == (4, 16, 2)
    assert (J_fd - J_ad).norm().item() / J_ad.norm().item() < 2e-2

    # Multi-fiber Bures-Wasserstein on (Sym^+_2)^K (K=8, d_L=16, C=10)
    p_bw_k = build_bures_wasserstein_prototypes(10, n_fibers=8, dtype=torch.float32)
    assert p_bw_k.shape == (10, 8, 2, 2)
    for fd_flag in (True, False):
        cnn.zero_grad(set_to_none=True)
        l_bw, info = bures_wasserstein_loss(cnn, X_img[:4], y_img[:4], p_bw_k, frame_2d=Q_img, use_fd=fd_flag, h=3e-2)
        assert torch.isfinite(l_bw) and 0.0 <= info["geom_acc"] <= 1.0
        l_bw.backward()
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in cnn.parameters())
        assert bures_wasserstein_predict(cnn, X_img[4:], p_bw_k, frame_2d=Q_img, use_fd=fd_flag, h=3e-2).shape == (4,)

    # Grassmannian & Plucker on 4D images with direct ambient orthogonal 2-planes (d_L=16, C=8)
    p_gr = build_grassmann_prototypes(8, output_dim=16, graph_embed=False, dtype=torch.float32)
    p_pl = build_plucker_prototypes(8, output_dim=16, graph_embed=False, dtype=torch.float32)
    for loss_fn, pred_fn, protos in [
        (grassmann_gauss_map_loss, grassmann_gauss_map_predict, p_gr),
        (plucker_bivector_loss, plucker_bivector_predict, p_pl),
    ]:
        cnn.zero_grad(set_to_none=True)
        lv, _ = loss_fn(cnn, X_img[:4], y_img[:4], protos, frame_2d=Q_img, graph_embed=False, use_fd=True, h=3e-2)
        assert torch.isfinite(lv)
        lv.backward()
        assert pred_fn(cnn, X_img[4:], protos, frame_2d=Q_img, graph_embed=False, use_fd=True, h=3e-2).shape == (4,)


def test_remaining_2d_slice_losses_curv_beltrami_ecc_turning_dewitt() -> None:
    torch.manual_seed(9)
    # 1. Beltrami conformal invariance (g -> c * g leaves mu unchanged) & Spectral Eccentricity O(2) invariance
    A = torch.randn(6, 2, 2, dtype=torch.float64)
    g = torch.einsum("nai,naj->nij", A, A) + 0.5 * torch.eye(2, dtype=torch.float64).unsqueeze(0)
    mu1 = compute_beltrami_coeff(g)
    mu2 = compute_beltrami_coeff(7.3 * g)
    assert torch.allclose(mu1, mu2, atol=1e-11)

    theta = 0.7
    R = torch.tensor([[torch.cos(torch.tensor(theta)), -torch.sin(torch.tensor(theta))],
                      [torch.sin(torch.tensor(theta)), torch.cos(torch.tensor(theta))]], dtype=torch.float64)
    g_rot = torch.einsum("ij,njk,lk->nil", R, g, R)
    ecc1 = compute_spectral_eccentricity(g)
    ecc2 = compute_spectral_eccentricity(g_rot)
    assert torch.allclose(ecc1, ecc2, atol=1e-10)
    assert torch.allclose(compute_poincare_dist_sq(mu1, mu1).diagonal(), torch.zeros(6, dtype=torch.float64), atol=1e-9)

    # 2. 2D-slice curvature FD vs exact AD on 2D MLP and 4D CNN
    X_img = torch.randn(8, 3, 32, 32, dtype=torch.float32)
    y_img = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
    Q_img = compute_canonical_2frame(X_img) * (3 * 32 * 32) ** 0.5
    cnn = SimpleCifarCNN(out_dim=16, channels=(8, 16, 16), num_groups=4, seed=7, dtype=torch.float32)

    g_c_fd, K_c_fd = compute_2d_slice_curvature(cnn, X_img[:4], frame_2d=Q_img, use_fd=True, h=2e-2)
    g_c_ad, K_c_ad = compute_2d_slice_curvature(cnn, X_img[:4], frame_2d=Q_img, use_fd=False)
    assert torch.isfinite(K_c_fd).all() and torch.isfinite(K_c_ad).all()
    assert (g_c_fd - g_c_ad).abs().max().item() < 1e-2

    # 3. Forward/backward/predict for Beltrami (multi-fiber), Spectral Eccentricity, Discrete Turning, Hyperboloid DeWitt
    p_belt = build_beltrami_prototypes(4, n_fibers=8, dtype=torch.float32)
    for fd_flag in (True, False):
        cnn.zero_grad(set_to_none=True)
        l_b, _ = beltrami_shear_loss(cnn, X_img, y_img, p_belt, frame_2d=Q_img, use_fd=fd_flag, h=1e-3)
        assert torch.isfinite(l_b)
        l_b.backward()
        assert beltrami_shear_predict(cnn, X_img[:4], p_belt, frame_2d=Q_img, use_fd=fd_flag, h=1e-3).shape == (4,)

        cnn.zero_grad(set_to_none=True)
        l_e, _ = spectral_eccentricity_loss(cnn, X_img, y_img, frame_2d=Q_img, use_fd=fd_flag, h=1e-3, n_classes=4)
        assert torch.isfinite(l_e)
        l_e.backward()
        assert spectral_eccentricity_predict(cnn, X_img[:4], frame_2d=Q_img, use_fd=fd_flag, h=1e-3, n_classes=4).shape == (4,)

        cnn.zero_grad(set_to_none=True)
        l_t, _ = discrete_gauss_turning_loss(cnn, X_img, y_img, frame_2d=Q_img, graph_embed=False, use_fd=fd_flag, h=1e-3)
        assert torch.isfinite(l_t)
        l_t.backward()
        cents = fit_grassmann_class_centroids(cnn, X_img, y_img, n_classes=4, frame_2d=Q_img, graph_embed=False, use_fd=fd_flag, h=1e-3)
        assert discrete_gauss_turning_predict(cnn, X_img[:4], cents, frame_2d=Q_img, graph_embed=False, use_fd=fd_flag, h=1e-3).shape == (4,)

    k_dw, sp, up = build_log_fiber_prototypes(4, n_fibers=8, dtype=torch.float32)
    cnn.zero_grad(set_to_none=True)
    l_dw, _ = log_fiber_dewitt_loss(cnn, X_img, y_img, k_dw, Q_img, sp, up, m_neg=3, use_fd=True, h=1e-3)
    assert torch.isfinite(l_dw)
    l_dw.backward()
    assert log_fiber_dewitt_predict(cnn, X_img[:4], k_dw, Q_img, sp, up, use_fd=True, h=1e-3).shape == (4,)


def test_native_bures_wasserstein_regularizers() -> None:
    torch.manual_seed(11)
    # 1. Exact McCann geodesic property: d_BW(A, G(lam)) == lam * d_BW(A, B)
    raw_a = torch.randn(4, 3, 2, 2, dtype=torch.float64)
    raw_b = torch.randn(4, 3, 2, 2, dtype=torch.float64)
    eye2 = torch.eye(2, dtype=torch.float64)[None, None]
    A = torch.einsum("nkai,nkaj->nkij", raw_a, raw_a) + 0.5 * eye2
    B = torch.einsum("nkai,nkaj->nkij", raw_b, raw_b) + 0.5 * eye2

    G0 = bures_wasserstein_geodesic_interp(A, B, 0.0)
    G1 = bures_wasserstein_geodesic_interp(A, B, 1.0)
    assert torch.allclose(G0, A, atol=1e-9)
    assert torch.allclose(G1, B, atol=1e-9)

    lam = torch.tensor([0.2, 0.4, 0.65, 0.85], dtype=torch.float64)
    Glam = bures_wasserstein_geodesic_interp(A, B, lam)
    # Verify per-fiber geodesic linearity (for each fiber k independently)
    d_ab = torch.sqrt(compute_bures_wasserstein_matched_dist_sq(A[:, 0], B[:, 0], eps=1e-12))
    d_al = torch.sqrt(compute_bures_wasserstein_matched_dist_sq(A[:, 0], Glam[:, 0], eps=1e-12))
    d_lb = torch.sqrt(compute_bures_wasserstein_matched_dist_sq(Glam[:, 0], B[:, 0], eps=1e-12))
    assert torch.allclose(d_al, lam * d_ab, atol=1e-7)
    assert torch.allclose(d_lb, (1.0 - lam) * d_ab, atol=1e-7)

    # 2. PCA tangent basis & Stiefel 2-frame jitter preserve norm & orthogonality
    X_img = torch.randn(16, 3, 32, 32, dtype=torch.float32)
    y_img = torch.arange(16, dtype=torch.long) % 4
    U_pca = compute_pca_tangent_basis(X_img, rank=8)
    assert U_pca.shape == (3072, 8)
    assert torch.allclose(U_pca.T @ U_pca, torch.eye(8, dtype=torch.float32), atol=1e-4)

    Q_rms = U_pca[:, :2] * (3072.0 ** 0.5)
    g_rng = torch.Generator().manual_seed(42)
    Q_jit = sample_stiefel_2frame(Q_rms, pca_basis=U_pca, slice_jitter=0.30, random_sign=True, generator=g_rng)
    assert torch.allclose(Q_jit.T @ Q_jit, 3072.0 * torch.eye(2, dtype=torch.float32), rtol=1e-4, atol=1e-2)

    # 3. Central 5N flatness vanishes on linear map and matches jacfwd on CNN
    lin_m = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 16))
    J_lin_c, flat_lin = compute_2d_slice_central_jacobian_and_flatness(lin_m, X_img[:4], frame_2d=Q_rms, h=2e-2)
    assert flat_lin.item() < 1e-6

    cnn = SimpleCifarCNN(out_dim=16, channels=(8, 16, 16), num_groups=4, seed=7, dtype=torch.float32)
    J_cnn_ad = compute_2d_slice_jacobian(cnn, X_img[:4], frame_2d=Q_rms, use_fd=False)
    J_cnn_c, flat_cnn = compute_2d_slice_central_jacobian_and_flatness(cnn, X_img[:4], frame_2d=Q_rms, h=2e-2)
    assert ((J_cnn_c - J_cnn_ad).norm() / J_cnn_ad.norm()).item() < 2e-2
    assert torch.isfinite(flat_cnn) and flat_cnn.item() > 0.0

    # 4. All 7 native regularizers individually & combined on SimpleCifarCNN (K=8 f_dim=2 AND K=4 f_dim=4)
    p_k8 = build_bures_wasserstein_prototypes(4, scale=0.4, n_fibers=8, dtype=torch.float32)
    p_k4 = build_bures_wasserstein_prototypes(4, scale=0.4, n_fibers=4, dtype=torch.float32)
    reg_configs = [
        (p_k8, dict(slice_jitter=0.25, pca_basis=U_pca, random_slice_sign=True)),
        (p_k8, dict(fiber_dropout=0.35)),
        (p_k8, dict(h_max=0.15)),
        (p_k4, dict()),  # f_dim = 4 factorization at identical d_L = 16
        (p_k8, dict(label_smoothing=0.10, barycenter_weight=0.05)),
        (p_k8, dict(mixup_alpha=0.4)),
        (p_k8, dict(flatness_weight=0.05, h_flat=2e-2)),
        (
            p_k4,
            dict(
                slice_jitter=0.25, pca_basis=U_pca, random_slice_sign=True,
                fiber_dropout=0.25, h_max=0.10, label_smoothing=0.10,
                barycenter_weight=0.05, mixup_alpha=0.4, flatness_weight=0.02, h_flat=2e-2,
            ),
        ),
    ]
    for protos, kw in reg_configs:
        cnn.zero_grad(set_to_none=True)
        loss, metrics = bures_wasserstein_loss(
            cnn, X_img[:8], y_img[:8], protos, frame_2d=Q_rms, use_fd=True, h=1e-3,
            generator=torch.Generator().manual_seed(3), **kw,
        )
        assert torch.isfinite(loss), f"Non-finite loss for {kw}"
        loss.backward()
        grad_norm = sum(p.grad.norm().item() for p in cnn.parameters() if p.grad is not None)
        assert grad_norm > 0.0 and torch.isfinite(torch.tensor(grad_norm))


def test_data_ablation_utilities_and_all_15_objectives() -> None:
    import numpy as np

    from diffgeom import (
        METHOD_SPECS,
        build_all_prototypes,
        build_nested_cifar100_indices,
        compute_ablation_schedule,
        compute_slice_principal_angles,
        train_and_eval_single_run,
    )

    assert len(METHOD_SPECS) == 15

    # 1. Nested subsets must be strictly nested and class-balanced
    y_synth = np.repeat(np.arange(10, dtype=np.int64), 20)
    subsets = build_nested_cifar100_indices(y_synth, samples_per_class=[2, 5, 10, 20], seed=42)
    prev_set: set[int] = set()
    for n_pc in [2, 5, 10, 20]:
        idx = subsets[n_pc]
        assert len(idx) == 10 * n_pc
        assert np.all(np.bincount(y_synth[idx], minlength=10) == n_pc)
        cur_set = set(idx.tolist())
        assert prev_set.issubset(cur_set)
        prev_set = cur_set

    # 2. Adaptive schedule enforces >= min_opt_steps at small N and base_epochs at large N
    s2 = compute_ablation_schedule(2, n_classes=100, max_batch_size=256, base_epochs=30, min_opt_steps=600)
    s100 = compute_ablation_schedule(100, n_classes=100, max_batch_size=256, base_epochs=30, min_opt_steps=600)
    s500 = compute_ablation_schedule(500, n_classes=100, max_batch_size=256, base_epochs=30, min_opt_steps=600)
    assert s2["n_train"] == 200 and s2["batch_size"] == 200 and s2["total_steps"] >= 600
    assert s100["n_train"] == 10000 and s100["batch_size"] == 256 and s100["epochs"] == 30
    assert s500["n_train"] == 50000 and s500["batch_size"] == 256 and s500["epochs"] == 30

    # 3. Principal angle sanity check (identical 2-frames -> 0 deg; orthogonal 2-frames -> 90 deg)
    Q_id = torch.eye(8, 2)
    Q_orth = torch.zeros(8, 2)
    Q_orth[2, 0] = 1.0
    Q_orth[3, 1] = 1.0
    t1_0, t2_0, ch_0 = compute_slice_principal_angles(Q_id, Q_id)
    t1_90, t2_90, ch_90 = compute_slice_principal_angles(Q_id, Q_orth)
    assert max(t1_0, t2_0, ch_0) < 1e-6
    assert abs(t1_90 - 90.0) < 1e-4 and abs(t2_90 - 90.0) < 1e-4 and abs(ch_90 - 2.0 ** 0.5) < 1e-4

    # 4. End-to-end 1-step smoke check across ALL 15 objectives on tiny synthetic CIFAR-shaped data
    torch.manual_seed(0)
    n_cls = 4
    X_tr = torch.randn(16, 3, 32, 32, dtype=torch.float32)
    y_tr = torch.arange(16, dtype=torch.long) % n_cls
    X_te = torch.randn(12, 3, 32, 32, dtype=torch.float32)
    y_te = torch.arange(12, dtype=torch.long) % n_cls
    f2c = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    sub_idx = np.arange(16, dtype=np.int64)
    protos = build_all_prototypes(n_classes=n_cls, dtype=torch.float32)
    for spec in METHOD_SPECS:
        res = train_and_eval_single_run(
            method_key=spec.key,
            n_per_class=4,
            X_train_full=X_tr,
            y_train_full=y_tr,
            X_test=X_te,
            y_test=y_te,
            fine_to_coarse=f2c,
            subset_indices=sub_idx,
            protos=protos,
            channels=(8, 16, 16),
            max_batch_size=16,
            base_epochs=1,
            min_opt_steps=1,
            n_checkpoints=1,
        )
        assert np.isfinite(res["final_loss"])
        assert 0.0 <= res["test_top1"] <= 100.0
        assert 0.0 <= res["margin_auroc"] <= 1.0


def test_continual_learning_utilities_and_all_13_arms() -> None:
    import numpy as np

    from diffgeom import (
        CL_METHOD_SPECS,
        build_simplex_etf_prototypes,
        build_split_cifar100_tasks,
        compute_cl_summary_metrics,
        train_and_eval_cl_arm,
    )
    from diffgeom.continual import _append_orthonormal_basis, _project_backbone_step

    assert len(CL_METHOD_SPECS) == 13

    # 1. Task split is a bijection across all 100 classes
    order, inv_map = build_split_cifar100_tasks(n_classes=100, n_tasks=5, seed=42)
    assert len(set(order.tolist())) == 100
    assert np.all(inv_map[order] == np.arange(100))

    # 2. Simplex-ETF prototypes are unit-norm and well-dispersed
    etf = build_simplex_etf_prototypes(n_classes=10, feat_dim=16, seed=0)
    assert etf.shape == (10, 16)
    assert torch.allclose(etf.norm(dim=-1), torch.ones(10), atol=1e-5)
    off_diag = (etf @ etf.T) - torch.eye(10)
    assert float(off_diag.max().item()) < 0.05

    # 3. Exact-step OGD projection guarantees Q^T delta == 0
    mdl = SimpleCifarCNN(out_dim=4, channels=(8, 16, 16), seed=0)
    p_tot = sum(p.numel() for p in mdl.features.parameters())
    q_basis = _append_orthonormal_basis(None, [torch.randn(p_tot), torch.randn(p_tot)])
    prev_p = [p.detach().clone() for p in mdl.features.parameters()]
    with torch.no_grad():
        for p in mdl.features.parameters():
            p.add_(0.1 * torch.randn_like(p))
    _project_backbone_step(mdl, prev_p, q_basis)
    delta = torch.cat([(p.detach() - p0).reshape(-1) for p, p0 in zip(mdl.features.parameters(), prev_p, strict=True)])
    assert float((q_basis.T @ delta).abs().max().item()) < 1e-5

    # 4. Summary metrics sanity check
    summ = compute_cl_summary_metrics([[80.0, 0.0], [60.0, 90.0]])
    assert abs(summ["final_avg"] - 75.0) < 1e-6
    assert abs(summ["bwt"] - (-20.0)) < 1e-6

    # 5. End-to-end 2-task, 1-epoch smoke check across ALL 13 continual learning arms
    torch.manual_seed(0)
    n_cls = 4
    X_tr = torch.randn(16, 3, 32, 32, dtype=torch.float32)
    y_tr = torch.arange(16, dtype=torch.long) % n_cls
    X_te = torch.randn(12, 3, 32, 32, dtype=torch.float32)
    y_te = torch.arange(12, dtype=torch.long) % n_cls
    for spec in CL_METHOD_SPECS:
        res = train_and_eval_cl_arm(
            method_key=spec.key,
            X_train=X_tr,
            y_train_raw=y_tr,
            X_test=X_te,
            y_test_raw=y_te,
            n_tasks=2,
            epochs_per_task=1,
            batch_size=8,
            replay_batch_size=4,
            exemplars_per_class=2,
            channels=(8, 16, 16),
        )
        assert len(res["cil_matrix"]) == 2 and len(res["til_matrix"]) == 2
        assert 0.0 <= res["cil_summary"]["final_avg"] <= 100.0
        assert 0.0 <= res["til_summary"]["final_avg"] <= 100.0
        assert 0.0 <= res["final_auroc"] <= 1.0
        assert abs(res["t1_feat_cos_curve"][0] - 1.0) < 1e-5
        assert res["t1_metric_drift_curve"][0] == 0.0
        assert np.isfinite(res["t1_metric_drift_curve"][1])


def test_robustness_and_ood_utilities_and_all_10_models(tmp_path) -> None:
    import math

    import numpy as np

    from diffgeom import (
        CORRUPTION_NAMES,
        ROB_METHOD_SPECS,
        apply_corruption,
        build_all_prototypes,
        build_synthetic_ood_sets,
        compute_canonical_2frame,
        compute_ece_and_calibration,
        compute_ood_metrics,
        evaluate_checkpoint_corruptions_and_adversarial,
        evaluate_checkpoint_ood_and_calibration,
        fit_temperature_scaler,
        from_pixel_space,
        to_pixel_space,
        train_single_robustness_checkpoint,
    )

    assert len(ROB_METHOD_SPECS) == 10
    assert len(CORRUPTION_NAMES) == 10

    # 0. Regression check: multi-fiber BW prototypes must be invariant across BLAS thread counts
    prev_thr = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        p_t1 = build_bures_wasserstein_prototypes(100, scale=0.40, n_fibers=96, seed=0, dtype=torch.float32)
        torch.set_num_threads(4)
        p_t4 = build_bures_wasserstein_prototypes(100, scale=0.40, n_fibers=96, seed=0, dtype=torch.float32)
        torch.set_num_threads(8)
        p_t8 = build_bures_wasserstein_prototypes(100, scale=0.40, n_fibers=96, seed=0, dtype=torch.float32)
    finally:
        torch.set_num_threads(prev_thr)
    assert torch.allclose(p_t1, p_t4, atol=1e-5)
    assert torch.allclose(p_t1, p_t8, atol=1e-5)

    # 1. Pixel-space normalization round-trip & all 10 corruptions preserve shape & finiteness
    torch.manual_seed(0)
    x_pix = torch.rand(6, 3, 32, 32, dtype=torch.float32)
    x_norm = from_pixel_space(x_pix)
    assert torch.allclose(to_pixel_space(x_norm), x_pix, atol=1e-5)

    for cname in CORRUPTION_NAMES:
        for sev in (1, 5):
            xc = apply_corruption(x_norm, cname, severity=sev, seed=42)
            assert xc.shape == x_norm.shape and torch.isfinite(xc).all()

    # 2. Synthetic OOD suites, temperature scaling, ECE/AURC, and OOD AUROC/FPR95
    ood_synth = build_synthetic_ood_sets(x_norm, n_per_set=4, seed=42)
    assert set(ood_synth.keys()) == {"rotated_90_180", "jigsaw_4x4", "gaussian_noise", "smooth_sine"}
    for xo in ood_synth.values():
        assert xo.shape == (4, 3, 32, 32) and torch.isfinite(xo).all()

    sc_demo = torch.tensor([[4.0, 0.1, -1.0], [-1.0, 3.0, 0.0], [0.2, 0.5, 2.5], [1.0, 2.0, 0.1]])
    y_demo = torch.tensor([0, 1, 2, 0])
    t_star = fit_temperature_scaler(sc_demo, y_demo)
    assert 1e-3 <= t_star <= 1e3
    cal_m = compute_ece_and_calibration(sc_demo, y_demo, temperature=t_star)
    assert 0.0 <= cal_m["ece"] <= 1.0 and 0.0 <= cal_m["aurc"] <= 1.0 and np.isfinite(cal_m["nll"])
    ood_m = compute_ood_metrics(np.array([2.0, 3.0, 4.0, 5.0]), np.array([-2.0, -1.0, 0.0, 1.0]))
    assert ood_m["auroc"] == 1.0 and ood_m["fpr95"] == 0.0

    # 3. End-to-end tiny 4-class train + OOD/cal + white-box FGSM/PGD (nonzero attack grads!) + corruptions + smoothness
    n_cls = 4
    X_tr = from_pixel_space(torch.rand(16, 3, 32, 32, dtype=torch.float32))
    y_tr = torch.arange(16, dtype=torch.long) % n_cls
    X_te = from_pixel_space(torch.rand(12, 3, 32, 32, dtype=torch.float32))
    y_te = torch.arange(12, dtype=torch.long) % n_cls
    f2c = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    frame_2d = compute_canonical_2frame(X_tr) * math.sqrt(float(3 * 32 * 32))
    protos = build_all_prototypes(n_classes=n_cls, dtype=torch.float32)
    ood_tiny = {"gaussian_noise": ood_synth["gaussian_noise"]}

    for spec in ROB_METHOD_SPECS:
        ckpt_p = tmp_path / f"{spec.key}.pt"
        meta_p = tmp_path / f"{spec.key}.json"
        meta = train_single_robustness_checkpoint(
            method_key=spec.key,
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            fine_to_coarse=f2c,
            ckpt_path=ckpt_p,
            meta_path=meta_p,
            channels=(8, 16, 16),
            epochs=1,
            batch_size=8,
            seed=7,
        )
        assert np.isfinite(meta["final_loss"]) and 0.0 <= meta["clean_top1"] <= 100.0

        ck = torch.load(ckpt_p, weights_only=True)
        mdl = SimpleCifarCNN(out_dim=int(ck["out_dim"]), channels=tuple(ck["channels"]), seed=7)
        mdl.load_state_dict(ck["state_dict"])

        ood_res = evaluate_checkpoint_ood_and_calibration(
            spec.key, mdl, X_tr, y_tr, X_te, y_te, ood_tiny, frame_2d, protos, seed=42
        )
        assert 0.0 <= ood_res["best_mean_ood_auroc"] <= 1.0
        assert 0.0 <= ood_res["cal_ts"]["ece"] <= 1.0
        if spec.family == "Hybrid":
            assert "aux_geom" in ood_res["detector_names"] and "hybrid_fusion" in ood_res["detector_names"]

        rob_res = evaluate_checkpoint_corruptions_and_adversarial(
            spec.key,
            mdl,
            X_te,
            y_te,
            frame_2d,
            protos,
            n_adv=8,
            n_corr=8,
            n_mech=4,
            pgd_steps=2,
            linf_epsilons=(0.0, 4.0 / 255.0),
            l2_epsilons=(0.0, 0.5),
            seed=42,
            adv_save_path=tmp_path / f"{spec.key}_pgd4.pt",
        )
        # Critical sanity check: zero gradient masking on EVERY model including pure geometric manifolds!
        assert rob_res["mean_attack_grad_norm"] > 0.0 and np.isfinite(rob_res["mean_attack_grad_norm"])
        assert 0.0 <= rob_res["mca"] <= 100.0
        assert np.isfinite(rob_res["mechanistic"]["score_grad_norm"])
        assert np.isfinite(rob_res["mechanistic"]["backbone_flatness"])
        assert (tmp_path / f"{spec.key}_pgd4.pt").exists()


def test_fewshot_and_transfer_utilities_and_all_8_models() -> None:
    import numpy as np

    from diffgeom import (
        FS_METHOD_SPECS,
        build_superclass_fewshot_split,
        train_and_eval_fewshot_model,
    )
    from diffgeom.fewshot import _sym2_log_vec

    assert len(FS_METHOD_SPECS) == 8

    # 1. Superclass-disjoint split has zero class and zero superclass overlap
    f2c = np.repeat(np.arange(20, dtype=np.int64), 5)
    split = build_superclass_fewshot_split(f2c, n_novel_superclasses=4, seed=42)
    assert len(split["base_classes"]) == 80 and len(split["novel_classes"]) == 20
    assert set(split["base_classes"]).isdisjoint(set(split["novel_classes"]))
    assert set(split["base_coarse"]).isdisjoint(set(split["novel_coarse"]))

    # 2. Closed-form 2x2 SPD matrix log matches torch.linalg.eigh reference
    torch.manual_seed(0)
    raw = torch.randn(5, 2, 2, dtype=torch.float64)
    G = torch.einsum("nai,naj->nij", raw, raw) + 0.5 * torch.eye(2, dtype=torch.float64)
    lg_vec = _sym2_log_vec(G)
    ev, evec = torch.linalg.eigh(G)
    G_log_ref = torch.einsum("nik,nk,njk->nij", evec, torch.log(ev), evec)
    ref_vec = torch.stack([G_log_ref[:, 0, 0], (2.0**0.5) * G_log_ref[:, 0, 1], G_log_ref[:, 1, 1]], dim=-1)
    assert torch.allclose(lg_vec, ref_vec, atol=1e-6)

    # 3. End-to-end 1-epoch smoke check across ALL 8 few-shot models on tiny synthetic data
    X_b_tr = torch.randn(20, 3, 32, 32, dtype=torch.float32)
    y_b_tr = torch.arange(20, dtype=torch.long) % 5
    X_b_te = torch.randn(10, 3, 32, 32, dtype=torch.float32)
    y_b_te = torch.arange(10, dtype=torch.long) % 5
    X_n_ep = torch.randn(36, 3, 32, 32, dtype=torch.float32)
    y_n_ep = torch.arange(36, dtype=torch.long) % 6
    X_n_ret = torch.randn(18, 3, 32, 32, dtype=torch.float32)
    y_n_ret = torch.arange(18, dtype=torch.long) % 6
    fake_tr = {
        "toy_target": (
            torch.randn(16, 3, 32, 32, dtype=torch.float32),
            torch.arange(16, dtype=torch.long) % 4,
            torch.randn(12, 3, 32, 32, dtype=torch.float32),
            torch.arange(12, dtype=torch.long) % 4,
        )
    }
    for spec in FS_METHOD_SPECS:
        res = train_and_eval_fewshot_model(
            method_key=spec.key,
            X_base_tr=X_b_tr,
            y_base_tr=y_b_tr,
            X_base_te=X_b_te,
            y_base_te=y_b_te,
            X_novel_ep=X_n_ep,
            y_novel_ep=y_n_ep,
            X_novel_ret=X_n_ret,
            y_novel_ret=y_n_ret,
            transfer_datasets=fake_tr,
            channels=(8, 16, 16),
            epochs=1,
            batch_size=10,
            n_episodes=4,
            seed=7,
            eval_seed=42,
        )
        assert np.isfinite(res["final_loss"]) and 0.0 <= res["base_top1"] <= 100.0
        assert "5w_1s" in res["episodic"] and 0.0 <= res["episodic"]["5w_1s"]["dual_ridge"]["mean"] <= 100.0
        assert res["retrieval"]["effective_rank"] > 0.0
        assert 0.0 <= res["transfer"]["toy_target"]["full_dual"] <= 100.0


def test_label_noise_utilities_and_all_10_models() -> None:
    import numpy as np

    from diffgeom import (
        LN_METHOD_SPECS,
        NOISE_REGIMES,
        generalized_cross_entropy_loss,
        inject_label_noise,
        symmetric_cross_entropy_loss,
        train_and_eval_label_noise_run,
    )

    assert len(LN_METHOD_SPECS) == 10
    assert len(NOISE_REGIMES) == 5

    # 1. Exact symmetric & within-superclass asymmetric noise injection invariants
    f2c = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    y_cl = torch.arange(60, dtype=torch.long) % 6
    y_c0, m0 = inject_label_noise(y_cl, f2c, mode="clean", rate=0.0, seed=42)
    assert torch.equal(y_c0, y_cl) and m0.all()

    y_s40, ms = inject_label_noise(y_cl, f2c, mode="symmetric", rate=0.40, seed=42)
    assert abs(float((~ms).float().mean().item()) - 0.40) < 1e-6
    assert (y_s40[~ms] != y_cl[~ms]).all()

    y_a40, ma = inject_label_noise(y_cl, f2c, mode="asymmetric_superclass", rate=0.40, seed=42)
    assert abs(float((~ma).float().mean().item()) - 0.40) < 1e-6
    assert (y_a40[~ma] != y_cl[~ma]).all()
    assert torch.equal(f2c[y_a40[~ma]], f2c[y_cl[~ma]])  # strictly inside SAME superclass!

    # 2. GCE & SCE losses are finite and have positive gradients
    logits = torch.randn(8, 6, requires_grad=True)
    y_t = torch.arange(8, dtype=torch.long) % 6
    lg = generalized_cross_entropy_loss(logits, y_t, q=0.5)
    ls = symmetric_cross_entropy_loss(logits, y_t)
    assert torch.isfinite(lg) and torch.isfinite(ls)
    (lg + ls).backward()
    assert logits.grad is not None and logits.grad.norm().item() > 0.0

    # 3. End-to-end 2-epoch smoke check across ALL 10 label-noise models under 40% asymmetric noise
    torch.manual_seed(0)
    n_cls = 4
    X_tr = torch.randn(20, 3, 32, 32, dtype=torch.float32)
    y_tr = torch.arange(20, dtype=torch.long) % n_cls
    X_te = torch.randn(12, 3, 32, 32, dtype=torch.float32)
    y_te = torch.arange(12, dtype=torch.long) % n_cls
    f2c4 = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    for spec in LN_METHOD_SPECS:
        res = train_and_eval_label_noise_run(
            method_key=spec.key,
            regime_key="asym_40",
            X_train=X_tr,
            y_train_clean=y_tr,
            X_test=X_te,
            y_test=y_te,
            fine_to_coarse=f2c4,
            channels=(8, 16, 16),
            epochs=2,
            batch_size=10,
            checkpoint_epochs=(1, 2),
            seed=7,
            noise_seed=42,
        )
        assert np.isfinite(res["final_loss"])
        assert len(res["curve_epochs"]) == 2
        assert 0.0 <= res["final_test_top1"] <= 100.0
        assert 0.0 <= res["final_noisy_mem"] <= 100.0
        assert 0.0 <= res["mid_detect"]["margin_auroc"] <= 1.0


def test_multimodal_models_datasets_and_all_6_experiments(tmp_path) -> None:
    import numpy as np

    from diffgeom import (
        DATASET_SPECS,
        TABULAR_CORRUPTIONS,
        TS_CORRUPTIONS,
        apply_modality_corruption,
        build_modality_model,
        build_modality_synthetic_ood,
        build_nested_multimodal_subsets,
        run_single_mm_ablation,
        run_single_mm_continual,
        run_single_mm_fewshot,
        run_single_mm_label_noise,
        run_single_mm_rob_ood,
    )

    assert set(DATASET_SPECS.keys()) == {
        "tabular_dionis",
        "tabular_helena",
        "timeseries_wisdm_usc",
        "timeseries_satellite",
        "imagery_organamnist",
        "timeseries_insectsound",
        "tabular_gas_drift",
        "imagery_bloodmnist",
        "imagery_eurosat",
        "imagery_insectsound_spec",
    }
    assert len(TABULAR_CORRUPTIONS) == 10
    assert len(TS_CORRUPTIONS) == 10

    # 1. All 3 smooth architectures expose .features(x), .head(h), .feat_dim with finite non-zero gradients
    torch.manual_seed(0)
    for arch, shape in (
        ("tabular_resnet_plr_tiny", (12,)),
        ("ts_1dcnn_tiny", (6, 32)),
        ("ts_patchtst_tiny", (10, 24)),
    ):
        mdl = build_modality_model(arch, shape, out_dim=8, seed=7)
        x_in = torch.randn(4, *shape, requires_grad=True)
        h = mdl.features(x_in)
        assert h.shape == (4, mdl.feat_dim)
        z = mdl(x_in)
        assert z.shape == (4, 8)
        assert torch.allclose(z, mdl.head(h), atol=1e-5)
        z.pow(2).sum().backward()
        assert x_in.grad is not None and x_in.grad.norm().item() > 0.0

    # 2. All tabular & time-series corruptions and synthetic OOD builders return finite tensors of exact shape
    x_tab = torch.randn(16, 12)
    for cn in TABULAR_CORRUPTIONS:
        xp = apply_modality_corruption(x_tab, "tabular", cn, severity=3, seed=42)
        assert xp.shape == x_tab.shape and torch.isfinite(xp).all()
    ood_tab = build_modality_synthetic_ood(x_tab, "tabular", n_per_set=8, seed=42)
    assert len(ood_tab) == 4 and all(v.shape == (8, 12) for v in ood_tab.values())

    x_ts = torch.randn(16, 6, 32)
    for cn in TS_CORRUPTIONS:
        xp = apply_modality_corruption(x_ts, "timeseries", cn, severity=3, seed=42)
        assert xp.shape == x_ts.shape and torch.isfinite(xp).all()
    ood_ts = build_modality_synthetic_ood(x_ts, "timeseries", n_per_set=8, seed=42)
    assert len(ood_ts) == 4 and all(v.shape == (8, 6, 32) for v in ood_ts.values())

    # 3. Nested subsets work both for balanced counts and imbalanced percentages
    y_bal = torch.arange(40) % 10
    subs_bal = build_nested_multimodal_subsets(y_bal, [1, 2, 4], is_pct=False, seed=42)
    assert set(subs_bal[1].tolist()).issubset(set(subs_bal[2].tolist()))
    subs_pct = build_nested_multimodal_subsets(y_bal, [25, 50, 100], is_pct=True, seed=42)
    assert set(subs_pct[25].tolist()).issubset(set(subs_pct[50].tolist()))

    # 4. End-to-end 1-epoch smoke across ALL 6 experiment engines on synthetic timeseries_satellite bundle (20 cls, 10x24)
    torch.manual_seed(1)
    n_cls = 20
    X_tr = torch.randn(120, 10, 24)
    y_tr = torch.arange(120, dtype=torch.long) % n_cls
    X_te = torch.randn(60, 10, 24)
    y_te = torch.arange(60, dtype=torch.long) % n_cls
    bundle = {
        "X_train": X_tr,
        "y_train": y_tr,
        "X_test": X_te,
        "y_test": y_te,
        "fine_to_coarse": torch.arange(n_cls, dtype=torch.long) // 4,
        "ood_real": {"near_fake": torch.randn(20, 10, 24)},
        "transfer": {"ext_fake": (torch.randn(32, 10, 24), torch.arange(32) % 4, torch.randn(16, 10, 24), torch.arange(16) % 4)},
    }

    r_abl = run_single_mm_ablation("timeseries_satellite", "ce_bw_flat", 5, bundle, arch_override="ts_patchtst_tiny", epochs_override=1)
    assert np.isfinite(r_abl["final_loss"]) and 0.0 <= r_abl["test_top1"] <= 100.0
    # Verify double-backward (ce_gradpen) works cleanly on PatchTSTLite (no CPU flash-attention crash)
    r_gp = run_single_mm_ablation("timeseries_satellite", "ce_gradpen", 5, bundle, arch_override="ts_patchtst_tiny", epochs_override=1)
    assert np.isfinite(r_gp["final_loss"]) and 0.0 <= r_gp["test_top1"] <= 100.0

    for cl_k in ("ce_ogd", "hybrid_gb_geom_ogd", "hybrid_bw_metric_kd", "hybrid_gb_tangent_kd"):
        r_cl = run_single_mm_continual("timeseries_satellite", cl_k, bundle, arch_override="ts_patchtst_tiny", epochs_override=1)
        assert len(r_cl["cil_matrix"]) == 5 and np.isfinite(r_cl["t1_metric_drift_curve"][-1])

    r_rob = run_single_mm_rob_ood(
        "timeseries_satellite",
        "ce_gauss_beltrami",
        bundle,
        ckpt_path=tmp_path / "ckpt.pt",
        adv_save_path=tmp_path / "adv.pt",
        arch_override="ts_patchtst_tiny",
        epochs_override=1,
        n_adv=8,
        n_corr=8,
        pgd_steps=2,
    )
    assert r_rob["robust"]["mean_attack_grad_norm"] > 0.0
    assert 0.0 <= r_rob["ood"]["best_mean_ood_auroc"] <= 1.0

    r_fs = run_single_mm_fewshot("timeseries_satellite", "ce_bw_flat", bundle, arch_override="ts_patchtst_tiny", epochs_override=1, n_episodes=3)
    assert "5w_1s" in r_fs["episodic"] and "ext_fake" in r_fs["transfer"]

    r_ln = run_single_mm_label_noise("timeseries_satellite", "gce_bw_flat", "asym_40", bundle, arch_override="ts_patchtst_tiny", epochs_override=1)
    assert np.isfinite(r_ln["final_loss"]) and 0.0 <= r_ln["final_test_top1"] <= 100.0


def test_wave2_imagery_and_regression_suite(tmp_path) -> None:
    import numpy as np

    from diffgeom import (
        IMAGE_CORRUPTIONS,
        REG_DATASET_SPECS,
        apply_modality_corruption,
        build_modality_model,
        build_modality_synthetic_ood,
        build_regression_manifold_anchors,
        compute_reg_metrics,
        inject_target_noise,
        run_single_mm_continual,
        run_single_reg_ablation,
        run_single_reg_continual,
        run_single_reg_fewshot,
        run_single_reg_rob_ood,
        run_single_reg_target_noise,
    )

    assert set(REG_DATASET_SPECS.keys()) == {
        "reg_imagery_smallnorb",
        "reg_ts_cmapss",
        "reg_tabular_superconduct",
        "reg_imagery_coil100",
        "reg_tabular_sarcos",
        "reg_ts_benzene",
    }
    assert len(IMAGE_CORRUPTIONS) == 10

    # 1. Smooth SimpleImage2DCNN (1ch & 2ch stereo) + imagery corruptions & OOD
    torch.manual_seed(0)
    for ch in (1, 2):
        mdl = build_modality_model("image_2dcnn_tiny", (ch, 28, 28), out_dim=11, seed=7)
        x_in = torch.randn(4, ch, 28, 28, requires_grad=True)
        h = mdl.features(x_in)
        assert h.shape == (4, mdl.feat_dim)
        z = mdl(x_in)
        assert z.shape == (4, 11) and torch.allclose(z, mdl.head(h), atol=1e-5)
        z.pow(2).sum().backward()
        assert x_in.grad is not None and x_in.grad.norm().item() > 0.0

    x_im = torch.randn(12, 2, 28, 28)
    for cn in IMAGE_CORRUPTIONS:
        xp = apply_modality_corruption(x_im, "imagery", cn, severity=3, seed=42)
        assert xp.shape == x_im.shape and torch.isfinite(xp).all()
    ood_im = build_modality_synthetic_ood(x_im, "imagery", n_per_set=8, seed=42)
    assert len(ood_im) == 4 and all(v.shape == (8, 2, 28, 28) for v in ood_im.values())

    # 2. Uneven Split CL (11 classes across 5 tasks on imagery_organamnist)
    X_11 = torch.randn(55, 1, 28, 28)
    y_11 = torch.arange(55, dtype=torch.long) % 11
    b_11 = {"X_train": X_11, "y_train": y_11, "X_test": X_11[:33], "y_test": y_11[:33]}
    r_cl11 = run_single_mm_continual("imagery_organamnist", "hybrid_bw_metric_kd", b_11, arch_override="image_2dcnn_tiny", epochs_override=1)
    assert len(r_cl11["cil_matrix"]) == 5 and np.isfinite(r_cl11["t1_metric_drift_curve"][-1])

    # 3. Continuous target-manifold SPD anchors are strictly symmetric positive definite (scalar & S^2)
    for tdim, sph in ((1, False), (3, True)):
        man = build_regression_manifold_anchors(tdim, sph)
        bw = man["bw_anchors"]  # (M, K, 2, 2)
        det = bw[..., 0, 0] * bw[..., 1, 1] - bw[..., 0, 1] * bw[..., 1, 0]
        assert torch.allclose(bw, bw.transpose(-1, -2), atol=1e-6)
        assert (det > 0.0).all() and (bw[..., 0, 0] > 0.0).all()
        if sph:
            assert torch.allclose(man["anchors"].norm(dim=-1), torch.ones(man["anchors"].shape[0]), atol=1e-5)

    # 4. Target noise injector (scalar heavy/asym & spherical)
    y_sc = torch.randn(200, 1)
    yn_h, is_c = inject_target_noise(y_sc, "heavy", 0.30, is_spherical=False, seed=7)
    assert 0.15 < float((~is_c).float().mean().item()) < 0.45 and torch.allclose(yn_h[is_c], y_sc[is_c])
    y_sp = torch.nn.functional.normalize(torch.randn(100, 3), p=2, dim=-1)
    yn_s, _ = inject_target_noise(y_sp, "asym", 0.30, is_spherical=True, seed=7)
    assert torch.allclose(yn_s.norm(dim=-1), torch.ones(100), atol=1e-5)
    assert compute_reg_metrics(y_sp, y_sp, is_spherical=True)["ang_err_deg"] < 1e-3

    # 5. End-to-end 1-epoch smoke across ALL 6 regression suites on synthetic scalar (tabular) + spherical (imagery)
    torch.manual_seed(2)
    X_tr = torch.randn(96, 16)
    y_tr = torch.randn(96, 1) * 10.0 + 30.0
    X_te = torch.randn(48, 16)
    y_te = torch.randn(48, 1) * 10.0 + 30.0
    reg_bundle = {
        "X_train": X_tr,
        "y_train": y_tr,
        "X_test": X_te,
        "y_test": y_te,
        "y_mean": y_tr.mean(dim=0),
        "y_std": y_tr.std(dim=0) + 1e-6,
        "cl_domains": [{"name": f"D{i}", "X_train": X_tr[:32], "y_train": y_tr[:32], "X_test": X_te[:16], "y_test": y_te[:16]} for i in range(3)],
        "ood_real": {"near_fake": torch.randn(20, 16)},
        "fewshot_base": (X_tr, y_tr, X_te, y_te),
        "transfer": {"Unseen T0": (X_tr[:40], y_tr[:40], X_te[:24], y_te[:24])},
    }
    for mk in ("mse", "gnll", "bw_reg", "bw_combo5n_reg", "plucker_reg", "mse_bw_flat", "mse_gauss_beltrami", "hgb_tree"):
        r_a = run_single_reg_ablation("reg_tabular_superconduct", mk, 100, reg_bundle, arch_override="tabular_resnet_plr_tiny", epochs_override=1)
        assert np.isfinite(r_a["test_rmse"])

    for ck in ("mse_seq", "bw_local", "mse_ewc", "mse_ogd", "hyb_gb_geom_cl", "hyb_bw_metric_kd", "hyb_gb_tangent_kd"):
        r_c = run_single_reg_continual("reg_tabular_superconduct", ck, reg_bundle, arch_override="tabular_resnet_plr_tiny", epochs_override=1)
        assert len(r_c["rmse_matrix"]) == 3 and np.isfinite(r_c["final_avg_rmse"])

    for rk in ("mse_gradpen", "bw_combo5n_reg", "mse_bw_flat", "mse_gauss_beltrami"):
        r_r = run_single_reg_rob_ood(
            "reg_tabular_superconduct", rk, reg_bundle,
            ckpt_path=tmp_path / f"{rk}.pt", adv_save_path=tmp_path / f"{rk}_adv.pt",
            arch_override="tabular_resnet_plr_tiny", epochs_override=1, n_adv=8, n_corr=8, pgd_steps=2,
        )
        assert r_r["robust"]["mean_attack_grad_norm"] > 0.0
        assert 0.0 <= r_r["ood"]["best_mean_ood_auroc"] <= 1.0

    r_f = run_single_reg_fewshot("reg_tabular_superconduct", "mse_bw_flat", reg_bundle, arch_override="tabular_resnet_plr_tiny", epochs_override=1)
    assert "Unseen T0" in r_f["transfer"] and np.isfinite(r_f["transfer"]["Unseen T0"]["shot50_dual_rmse"])

    r_tn = run_single_reg_target_noise("reg_tabular_superconduct", "huber_bw_flat", "heavy_40", reg_bundle, arch_override="tabular_resnet_plr_tiny", epochs_override=2)
    assert np.isfinite(r_tn["final_test_rmse"]) and 0.0 <= r_tn["mid_detect_auroc"] <= 1.0

    # SmallNORB stereo 2D-CNN smoke check (elevation degrees)
    X_sp = torch.randn(48, 2, 32, 32)
    y_el = torch.rand(48, 1) * 40.0 + 30.0
    sp_bundle = {
        "X_train": X_sp, "y_train": y_el, "X_test": X_sp[:16], "y_test": y_el[:16],
        "y_mean": torch.tensor([50.0]), "y_std": torch.tensor([13.0]),
    }
    r_sp = run_single_reg_ablation("reg_imagery_smallnorb", "bw_combo5n_reg", 100, sp_bundle, arch_override="image_2dcnn_tiny", epochs_override=1)
    assert np.isfinite(r_sp["test_rmse"]) and r_sp["test_rmse"] >= 0.0


def test_wave3_s1_closed_bw_loop_and_human_noise_hook() -> None:
    import math

    import numpy as np

    from diffgeom import (
        HUMAN_NOISE_REGIME,
        NOISE_REGIME_BY_KEY,
        build_regression_manifold_anchors,
        compute_bures_wasserstein_matched_dist_sq,
        compute_reg_metrics,
        inject_target_noise,
        run_single_reg_ablation,
        run_single_reg_target_noise,
        train_and_eval_label_noise_run,
    )
    from diffgeom.regression_suite import _targets_to_bw_spd

    # 1. Exact S^1 closed SO(2)-equivariant SPD loop: det G_k(theta) == 1, 2*pi periodicity, SO(2) BW invariance
    man = build_regression_manifold_anchors(target_dim=2, is_spherical=True, dtype=torch.float64)
    assert man["anchors"].shape == (72, 2)
    bw = man["bw_anchors"]  # (72, K, 2, 2)
    det = bw[..., 0, 0] * bw[..., 1, 1] - bw[..., 0, 1] * bw[..., 1, 0]
    assert torch.allclose(det, torch.ones_like(det), atol=1e-10)
    assert torch.allclose(bw, bw.transpose(-1, -2), atol=1e-12)

    # Exact SO(2) rotational invariance of d_BW^2(gamma(theta1), gamma(theta2)) under theta -> theta + delta
    th1 = torch.tensor([0.1, 0.7, 2.3, 5.9], dtype=torch.float64)
    th2 = torch.tensor([0.5, 1.4, 3.8, 0.2], dtype=torch.float64)
    delta = 1.2345
    u1 = torch.stack([torch.cos(th1), torch.sin(th1)], dim=-1)
    u2 = torch.stack([torch.cos(th2), torch.sin(th2)], dim=-1)
    u1_r = torch.stack([torch.cos(th1 + delta), torch.sin(th1 + delta)], dim=-1)
    u2_r = torch.stack([torch.cos(th2 + delta), torch.sin(th2 + delta)], dim=-1)
    d_orig = compute_bures_wasserstein_matched_dist_sq(_targets_to_bw_spd(u1, man), _targets_to_bw_spd(u2, man), eps=1e-12)
    d_rot = compute_bures_wasserstein_matched_dist_sq(_targets_to_bw_spd(u1_r, man), _targets_to_bw_spd(u2_r, man), eps=1e-12)
    assert torch.allclose(d_orig, d_rot, atol=1e-8)

    # Exact 2*pi continuity at the 0 == 2*pi branch cut
    u_lo = torch.tensor([[math.cos(-1e-4), math.sin(-1e-4)]], dtype=torch.float64)
    u_hi = torch.tensor([[math.cos(1e-4), math.sin(1e-4)]], dtype=torch.float64)
    assert (_targets_to_bw_spd(u_lo, man) - _targets_to_bw_spd(u_hi, man)).abs().max().item() < 1e-3

    # 2. S^1 circular target noise & 1-epoch COIL-100 ablation + target-noise smoke
    y_s1 = torch.nn.functional.normalize(torch.randn(48, 2), p=2, dim=-1)
    yn_h, _ = inject_target_noise(y_s1, "heavy", 0.30, is_spherical=True, seed=7)
    yn_a, _ = inject_target_noise(y_s1, "asym", 0.30, is_spherical=True, seed=7)
    assert torch.allclose(yn_h.norm(dim=-1), torch.ones(48), atol=1e-5)
    assert torch.allclose(yn_a.norm(dim=-1), torch.ones(48), atol=1e-5)
    assert compute_reg_metrics(y_s1, -y_s1, is_spherical=True)["ang_err_deg"] > 179.9

    X_c = torch.randn(48, 3, 32, 32)
    coil_b = {
        "X_train": X_c, "y_train": y_s1, "X_test": X_c[:16], "y_test": y_s1[:16],
        "y_mean": torch.zeros(2), "y_std": torch.ones(2),
    }
    r_c1 = run_single_reg_ablation("reg_imagery_coil100", "bw_combo5n_reg", 100, coil_b, arch_override="image_2dcnn_tiny", epochs_override=1)
    assert np.isfinite(r_c1["test_rmse"]) and 0.0 <= r_c1["test_ang_deg"] <= 180.0
    r_cn = run_single_reg_target_noise("reg_imagery_coil100", "huber_bw_flat", "asym_30", coil_b, arch_override="image_2dcnn_tiny", epochs_override=2)
    assert np.isfinite(r_cn["final_test_rmse"])

    # 3. CIFAR-100N human_cifar100n regime registration & override hook
    assert HUMAN_NOISE_REGIME.key in NOISE_REGIME_BY_KEY
    X_ln = torch.randn(32, 3, 32, 32)
    y_cl = torch.arange(32, dtype=torch.long) % 4
    y_no = (y_cl + torch.tensor([1 if i % 2 == 0 else 0 for i in range(32)])) % 4
    r_hu = train_and_eval_label_noise_run(
        "ce_bw_flat", "human_cifar100n", X_ln, y_cl, X_ln[:12], y_cl[:12],
        fine_to_coarse=torch.tensor([0, 0, 1, 1]), channels=(8, 16, 16), epochs=1,
        batch_size=16, checkpoint_epochs=(1,), y_train_noisy_override=y_no,
    )
    assert abs(r_hu["actual_noise_rate"] - 0.5) < 1e-6 and np.isfinite(r_hu["final_loss"])


