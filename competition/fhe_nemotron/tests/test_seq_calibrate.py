"""Sequential calibration and the depth-free circuit designs (static norms, pow_exp attention, static decay)."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.fhe_nemotron import FHECircuitConfig, PolyRMSNorm, compute_ckks_budget, install_fhe_circuit  # noqa: E402
from competition.fhe_nemotron.seq_calibrate import (  # noqa: E402
    CalibrationSpec,
    calibrate_circuit,
    domain_round_robin,
    norm_poly,
)
from competition.fhe_nemotron import poly_ops  # noqa: E402
from competition.fhe_nemotron.poly_ops import PlaintextPrefix  # noqa: E402
from competition.fhe_nemotron.schema import build_default_fhe_config, eval_chebyshev_torch  # noqa: E402
from competition.fhe_nemotron.tests.test_poly_ops import _stock_nemotron_h, _StockNemotronHRMSNorm  # noqa: E402

# (spec, CKKS levels of each norm): a static norm folds into the next layer; soft degree 7 + one Newton step is
# 3 + 3 + 1.
FULL = (
    ("norm:static,act:lsq,attn:pow_exp,attn_deg:16,attn_norm:static_count,prefix:2", 0),
    ("norm:soft,norm_deg:7,norm_newton:1,act:lsq,attn:pow_exp,attn_deg:16,attn_norm:soft_inv,prefix:2", 7),
)


def _rows() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(11)
    ids = torch.randint(0, 128, (3, 24))
    mask = torch.ones_like(ids)
    mask[1, 18:] = 0  # one right-padded row
    return ids, mask


class TestSequentialCalibration(unittest.TestCase):
    def test_calibrated_full_circuit_is_finite_and_its_json_reproduces_it(self) -> None:
        """Every family polynomial at alpha=1 with no clamp: finite logits, and the saved config reinstalled on a fresh
        copy of the weights gives the same logits (what is judged is exactly what was calibrated)."""
        for spec, norm_levels in FULL:
            with self.subTest(spec=spec):
                model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
                fresh = copy.deepcopy(model)
                ids, mask = _rows()
                ctrl, sites = calibrate_circuit(model, CalibrationSpec.parse(spec), ids, mask)
                self.assertEqual({rec["family"] for rec in sites.values()},
                                 {"norm", "mamba_norm", "mamba_silu", "mlp", "attn"})
                with torch.no_grad():
                    logits = model(ids).logits
                self.assertTrue(torch.isfinite(logits).all())
                with tempfile.TemporaryDirectory() as tmp:
                    cfg = FHECircuitConfig.load(ctrl.config.save(Path(tmp) / "c.json"))
                install_fhe_circuit(fresh, cfg).set_alpha(1.0)
                fresh.eval()
                with torch.no_grad():
                    self.assertLess((fresh(ids).logits - logits).abs().max().item(), 1e-5)
                budget = compute_ckks_budget(cfg)
                self.assertEqual(budget["final_norm_levels"], norm_levels)
                self.assertEqual({layer["norm"] for layer in budget["per_layer"].values()}, {norm_levels})

    def test_selective_decay_fits_the_observed_u_and_its_json_reproduces_it(self) -> None:
        """decay:poly_selective refits each Mamba layer's dt and dA on the u it sees (domain = observed range widened by
        decay_margin), stays finite at alpha=1 with no clamp, round-trips through JSON and costs its levels."""
        model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
        fresh = copy.deepcopy(model)
        ids, mask = _rows()
        spec = CalibrationSpec.parse("norm:soft,norm_deg:7,norm_newton:1,act:lsq,decay:poly_selective,decay_deg:7,"
                                     "decay_margin:0.5,prefix:2,exact:attn")
        ctrl, sites = calibrate_circuit(model, spec, ids, mask)
        decay_sites = {n: r for n, r in sites.items() if r["family"] == "mamba_decay"}
        self.assertEqual(len(decay_sites), 2)
        for name, rec in decay_sites.items():
            decay = model.get_submodule(name)
            lo_hi = torch.tensor(rec["u_lo_hi"])
            width = lo_hi[:, 1] - lo_hi[:, 0]
            self.assertTrue(torch.allclose(decay.u_min, lo_hi[:, 0] - 0.5 * width, atol=1e-5))
            self.assertTrue(torch.allclose(decay.u_max, lo_hi[:, 1] + 0.5 * width, atol=1e-5))
            self.assertLess(rec["dA_max_abs_err"], 1e-2)
        with torch.no_grad():
            logits = model(ids).logits
        self.assertTrue(torch.isfinite(logits).all())
        with tempfile.TemporaryDirectory() as tmp:
            cfg = FHECircuitConfig.load(ctrl.config.save(Path(tmp) / "c.json"))
        self.assertEqual(cfg.mamba_decay_mode, "poly_selective")
        install_fhe_circuit(fresh, cfg).set_alpha(1.0)
        fresh.eval()
        with torch.no_grad():
            self.assertLess((fresh(ids).logits - logits).abs().max().item(), 1e-5)
        mamba = [layer for layer in compute_ckks_budget(cfg)["per_layer"].values() if layer["block_type"] == "mamba"]
        self.assertEqual({(layer["mamba_decay"], layer["ssm_recurrence"]) for layer in mamba}, {(3, 3)})

    def test_stable_selective_decay_never_amplifies_inside_its_domain(self) -> None:
        """decay_stable:1 keeps |P_h| <= 1 over each head's whole domain, where a plain degree-3 fit overshoots (u spans
        the sharp step from dA ~ 1 to dA ~ 0)."""
        for stable in (0, 1):
            model = _stock_nemotron_h(torch.linspace(-4.0, 4.0, 8))
            with torch.no_grad():
                for layer in model.model.layers:
                    if layer.block_type == "linear_attention":
                        layer.mixer.in_proj.weight[-layer.mixer.num_heads :] *= 50.0
            ids, mask = _rows()
            calibrate_circuit(model, CalibrationSpec.parse(
                f"decay:poly_selective,decay_deg:3,decay_margin:2,decay_stable:{stable},prefix:2,exact:attn+mlp+norm"), ids, mask)
            peaks = []
            for mod in model.modules():
                if isinstance(mod, poly_ops.PolyMamba2Decay):
                    span = mod.u_min + (mod.u_max - mod.u_min) * torch.linspace(0.0, 1.0, 2049)[:, None]
                    peaks.append(eval_chebyshev_torch(span, mod.u_min, mod.u_max, mod.dA_cheb_coeffs,
                                                      cast_back=False).abs().max().item())
            with self.subTest(stable=stable):
                if stable:
                    self.assertLessEqual(max(peaks), 1.0 + 1e-6)
                else:
                    self.assertGreater(max(peaks), 1.0)

    def test_exact_families_are_left_uncalibrated_and_exact(self) -> None:
        model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
        stock = copy.deepcopy(model)
        ids, mask = _rows()
        _, sites = calibrate_circuit(model, CalibrationSpec.parse("exact:" + "+".join(
            ("mlp", "norm", "attn", "mamba_silu", "mamba_norm", "mamba_decay"))), ids, mask)
        self.assertEqual(sites, {})
        with torch.no_grad():
            self.assertLess((model(ids).logits - stock(ids).logits).abs().max().item(), 1e-4)

    def test_relu2_and_silu_margins_set_their_own_domains(self) -> None:
        model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
        ids, mask = _rows()
        spec = CalibrationSpec.parse("norm:soft,act_margin:0.25,relu2_margin:3,silu_margin:0,exact:attn")
        _, sites = calibrate_circuit(model, spec, ids, mask)
        widen = {"mlp": 4.0, "mamba_silu": 1.0}
        acts = [rec for rec in sites.values() if rec["family"] in widen]
        self.assertEqual({rec["family"] for rec in acts}, set(widen))
        for rec in acts:
            self.assertAlmostEqual(rec["bound"], widen[rec["family"]] * rec["abs_max"], places=4)

    def test_activation_target_sets_the_range_loss_reference(self) -> None:
        """relu2_target makes each ReLU^2's L_range penalize |x| above it (SiLU keeps 0.95 x its bound), with a
        gradient that shrinks |x| and none below the target."""
        model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
        ids, mask = _rows()
        spec = CalibrationSpec.parse("norm:soft,relu2_deg:15,silu_deg:15,relu2_target:0.001,exact:attn")
        ctrl, _ = calibrate_circuit(model, spec, ids, mask)
        acts = [m for m in ctrl.poly_modules if isinstance(m, poly_ops._PolyElementwiseAct)]
        self.assertEqual({m.act_target for m in acts if isinstance(m, poly_ops.PolyReLU2)}, {0.001})
        self.assertEqual({m.act_target for m in acts if isinstance(m, poly_ops.PolySiLU)}, {0.0})
        relu2 = next(m for m in acts if isinstance(m, poly_ops.PolyReLU2))
        relu2.act_target, relu2.prefix, relu2.collect_aux = 1.0, None, True
        x = torch.tensor([[[0.5, -2.0]]], requires_grad=True)
        relu2(x)
        loss = relu2.pop_aux_losses()["range_loss"]
        self.assertAlmostEqual(float(loss), 0.5, places=6)  # mean of 0 and (2 / 1 - 1)^2
        loss.backward()
        self.assertEqual(float(x.grad[0, 0, 0]), 0.0)
        self.assertLess(float(x.grad[0, 0, 1]), 0.0)  # descent moves -2 toward -1

    def test_padding_far_outside_every_domain_leaves_a_rows_real_positions_unchanged(self) -> None:
        """Padding is never encrypted, so the circuit never calibrates on it: a pad token whose variances overflow
        every polynomial must still not reach the real positions of its row (through 0 * inf in a masked product)."""
        model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
        ids, mask = _rows()
        calibrate_circuit(model, CalibrationSpec.parse("norm:soft,norm_newton:1,act:lsq,exact:attn"), ids, mask)
        pad = min(set(range(128)) - set(ids.flatten().tolist()))
        with torch.no_grad():
            model.get_input_embeddings().weight[pad] = 1e6
            alone = model(ids[1:2, :18]).logits
            batched = model(torch.where(mask.bool(), ids, pad), attention_mask=mask).logits
        self.assertTrue(torch.isfinite(alone).all())
        self.assertLess((batched[1, :18] - alone[0]).abs().max().item(), 1e-4)

    def test_cached_decoding_matches_the_parallel_forward_under_a_circuit(self) -> None:
        """eval_fhe.py decodes with the cache; perplexity and the gate decode without it. Each decoded token's logits
        must match the parallel forward over the same tokens, under the circuit as with stock ops."""
        ids, mask = _rows()
        for spec in (None, "norm:soft,norm_newton:1,exact:attn+mlp+mamba_silu", "norm:soft,norm_newton:1,act:lsq,exact:attn",
                     "norm:soft,norm_newton:1,act:lsq,decay:poly_selective,exact:attn"):
            with self.subTest(spec=spec):
                model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
                if spec is not None:
                    calibrate_circuit(model, CalibrationSpec.parse(spec), ids, mask)
                prompt = ids[:1, :12]
                with torch.no_grad():
                    out = model.generate(prompt, max_new_tokens=6, do_sample=False, output_logits=True,
                                         return_dict_in_generate=True, pad_token_id=0, eos_token_id=None)
                    cached = torch.stack(out.logits, dim=1)
                    parallel = model(out.sequences, use_cache=False).logits[:, prompt.shape[1] - 1 : -1]
                self.assertLess((cached - parallel).abs().max().item(), 1e-3)

    def test_corpus_calibration_rows_include_a_rare_domain(self) -> None:
        rows = [{"domain": "chat", "i": i} for i in range(50)] + [{"domain": "tables", "i": 0}]
        picked = domain_round_robin(rows, 6, seed=3)
        self.assertEqual(len(picked), 6)
        self.assertIn({"domain": "tables", "i": 0}, picked)
        self.assertEqual(picked, domain_round_robin(rows, 6, seed=3))
        self.assertEqual(len(domain_round_robin(rows, 100, seed=3)), len(rows))


# (sq_poly kernel spec, levels of the kernel, levels of the row normalization): g's depth (an affine g folds into
# q_proj) plus its squarings; count_inv is the plaintext count scale, the degree-7 1/z, 2 per Newton step and the final
# multiply; staged is the count scale, then per squaring the square, the 1/z, its Newton step and the multiply.
SQ_POLY = (
    ("attn_kernel:affine", 1, 1 + 3 + 2 + 1),
    ("attn_kernel:relu,attn_deg:15", 5, 7),
    ("attn_kernel:exp,attn_deg:15", 5, 7),
    ("attn_kernel:exp,attn_deg:7,attn_sq:4", 7, 7),
    ("attn_kernel:exp,attn_deg:7,attn_sq:4,attn_norm:staged", 3, 1 + 4 * (1 + 3 + 2 + 1)),
)
SQ_NORM = "attn:sq_poly,attn_norm:count_inv,attn_inv_deg:7,attn_newton:1,prefix:2"


class TestSquaredPolynomialAttention(unittest.TestCase):
    def test_every_design_is_finite_reproducible_from_json_and_counted(self) -> None:
        """The whole circuit polynomial (attention included) at alpha=1 with no clamp: finite logits, the saved config
        reproduces them on fresh weights, and the budget counts the attention levels."""
        for kernel, kernel_levels, norm_levels in SQ_POLY:
            with self.subTest(kernel=kernel):
                model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
                fresh = copy.deepcopy(model)
                ids, mask = _rows()
                spec = CalibrationSpec.parse(f"norm:soft,norm_deg:7,norm_newton:1,act:lsq,{SQ_NORM},{kernel}")
                ctrl, sites = calibrate_circuit(model, spec, ids, mask)
                self.assertIn("attn", {rec["family"] for rec in sites.values()})
                with torch.no_grad():
                    logits = model(ids).logits
                self.assertTrue(torch.isfinite(logits).all())
                with tempfile.TemporaryDirectory() as tmp:
                    cfg = FHECircuitConfig.load(ctrl.config.save(Path(tmp) / "c.json"))
                install_fhe_circuit(fresh, cfg).set_alpha(1.0)
                fresh.eval()
                with torch.no_grad():
                    self.assertLess((fresh(ids).logits - logits).abs().max().item(), 1e-5)
                attn = [layer for layer in compute_ckks_budget(cfg)["per_layer"].values()
                        if layer["block_type"] == "attention"]
                self.assertTrue(attn)
                self.assertEqual({(layer["attn_exp"], layer["attn_inv"]) for layer in attn},
                                 {(kernel_levels, norm_levels)})

    def test_exp_design_matches_the_exact_softmax(self) -> None:
        """exp(u) = exp(u/2^j)^(2^j) with only attention polynomial: the logits match stock ops, as softmax is invariant
        to the first-key shift and the fit is accurate on the calibrated range. With the queries scaled 8x, rows spread
        far above their first key; dividing after every squaring (staged) still matches."""
        only_attn = "prefix:2,exact:mlp+norm+mamba_silu+mamba_norm+mamba_decay"
        cases = (
            (1.0, "attn_kernel:exp,attn_deg:15,attn_sq:3,attn_norm:count_inv,attn_inv_deg:15,attn_newton:2"),
            (1.0, "attn_kernel:exp,attn_deg:7,attn_sq:5,attn_norm:staged,attn_inv_deg:15,attn_newton:2"),
            (8.0, "attn_kernel:exp,attn_deg:7,attn_sq:5,attn_norm:staged,attn_inv_deg:15,attn_newton:2"),
        )
        for q_scale, kernel in cases:
            with self.subTest(q_scale=q_scale, kernel=kernel):
                model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
                with torch.no_grad():
                    for mod in model.modules():
                        if hasattr(mod, "q_proj"):
                            mod.q_proj.weight.mul_(q_scale)
                stock = copy.deepcopy(model)
                ids, mask = _rows()
                _, sites = calibrate_circuit(model, CalibrationSpec.parse(f"attn:sq_poly,{kernel},{only_attn}"), ids, mask)
                (rec,) = [r for r in sites.values() if r["family"] == "attn"]
                self.assertLess(max(rec["heads"]["tv_circuit"]), 1e-3)
                with torch.no_grad():
                    got = model(ids[:1]).logits[0, 2:]
                    want = stock(ids[:1]).logits[0, 2:]
                self.assertLess(((got - want).abs().max() / want.abs().max()).item(), 1e-3)

    def test_heads_in_chunks_give_the_same_logits_and_telemetry(self) -> None:
        """A calibration batch evaluates attention a few heads at a time; one head at a time must change nothing."""
        model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
        ids, mask = _rows()
        ctrl, _ = calibrate_circuit(model, CalibrationSpec.parse(
            f"attn_kernel:exp,attn_deg:15,{SQ_NORM},exact:mlp+norm+mamba_silu+mamba_norm+mamba_decay"), ids, mask)
        runs = []
        for chunk in (poly_ops._ATTN_CHUNK_ELEMS, 1):
            with mock.patch.object(poly_ops, "_ATTN_CHUNK_ELEMS", chunk), torch.no_grad():
                ctrl.set_collect_aux(True)
                logits = model(ids, attention_mask=mask).logits
                runs.append((logits, ctrl.out_of_range_by_family()))
                ctrl.reset_aux()
        self.assertLess((runs[0][0] - runs[1][0]).abs().max().item(), 1e-5)
        self.assertEqual(runs[0][1].keys(), runs[1][1].keys())
        for key, value in runs[0][1].items():
            self.assertAlmostEqual(value, runs[1][1][key], places=6)

    def test_staged_rows_with_one_dominant_key_stay_finite_and_normalized(self) -> None:
        """Calibration rows are never peaked in the early stages, yet a row with a single key, or one key far above
        the rest, makes every stage's sum of squares 1: the stage domains cover it, and the row still sums to 1."""
        model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
        ids, mask = _rows()
        ctrl, _ = calibrate_circuit(model, CalibrationSpec.parse(
            "attn:sq_poly,attn_kernel:exp,attn_deg:7,attn_sq:5,attn_norm:staged,attn_inv_deg:31,attn_newton:2,"
            "prefix:2,exact:mlp+norm+mamba_silu+mamba_norm+mamba_decay"), ids, mask)
        (mod,) = [m for m in ctrl.poly_modules if type(m).__name__ == "FHEAttention"]
        n_heads, k = mod.num_heads, 24
        g = torch.full((1, n_heads, 2, k), 0.3)
        g[:, :, 0, 5] = 3.0  # one key far above the rest (its weight ~ (3 / 0.3)^32 times theirs)
        mask_f = torch.ones(1, 1, 2, k)
        mask_f[:, :, 1, 1:] = 0.0  # a row with a single key
        g = g * mask_f
        with torch.no_grad():
            w, _, _, _ = mod._staged(g, mask_f, slice(None))
        self.assertTrue(torch.isfinite(w).all())
        self.assertLess((w.sum(-1) - 1.0).abs().max().item(), 1e-2)
        self.assertGreater(w[:, :, 0, 5].min().item(), 0.99)

    def test_kernel_is_never_negative_far_outside_its_domain(self) -> None:
        """A single squaring already makes every weight >= 0: ten domain widths past either end the kernel is
        non-negative (or +inf in fp32), never negative or NaN."""
        for kernel in ("attn_kernel:relu,attn_deg:15", "attn_kernel:exp,attn_deg:15"):
            with self.subTest(kernel=kernel):
                model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
                ids, mask = _rows()
                ctrl, _ = calibrate_circuit(model, CalibrationSpec.parse(
                    f"{kernel},{SQ_NORM},exact:mlp+norm+mamba_silu+mamba_norm+mamba_decay"), ids, mask)
                (mod,) = [m for m in ctrl.poly_modules if type(m).__name__ == "FHEAttention"]
                lo, hi = mod.g_lo.view(1, -1, 1, 1), mod.g_hi.view(1, -1, 1, 1)
                t = torch.linspace(-10.0, 11.0, 4001).view(1, 1, 1, -1)
                with torch.no_grad():
                    w = mod._kernel(lo + t * (hi - lo), slice(None))
                self.assertFalse(torch.isnan(w).any())
                self.assertTrue((w >= 0).all())


class TestNormDesigns(unittest.TestCase):
    def test_static_norm_is_linear_in_x_for_any_magnitude(self) -> None:
        norm = PolyRMSNorm(_StockNemotronHRMSNorm(16), deg=0, v_min=0.1, v_max=10.0, cheb_coeffs=[0.5])
        norm.eval()
        x = torch.randn(2, 3, 16)
        self.assertTrue(torch.allclose(norm(1e6 * x), 1e6 * norm(x), rtol=1e-5))
        self.assertTrue(torch.allclose(norm(x), 0.5 * x, atol=1e-6))

    def test_soft_norm_keeps_the_normalized_amplitude_bounded_over_a_wide_range(self) -> None:
        """Variances spread over ~4 decades (a few tokens 1000x the median): the soft fit's normalized amplitude
        sqrt(v) p(v) stays below 3 everywhere on its domain and near 1 at the median."""
        torch.manual_seed(0)
        samples = torch.exp(0.6 * torch.randn(20_000))
        samples[:4] = 1000.0
        deg, lo, hi, coeffs = norm_poly("soft", samples, deg=15, margin=1.0, band=16.0)
        v = torch.linspace(1e-3, hi, 20_000, dtype=torch.float64)
        h = v.sqrt() * eval_chebyshev_torch(v, lo, hi, coeffs)
        self.assertLess(float(h.abs().max()), 3.0)
        med = torch.tensor([float(samples.median())], dtype=torch.float64)
        self.assertLess(abs(float(med.sqrt() * eval_chebyshev_torch(med, lo, hi, coeffs)) - 1.0), 0.3)

    def test_prefix_outlier_far_outside_the_domain_leaves_gradients_finite(self) -> None:
        """A plaintext-prefix token (exact there) with a variance 1e8 times the domain: the polynomial must not be
        evaluated on it, or backward sends 0 * inf = NaN through the unselected branch."""
        norm = PolyRMSNorm(_StockNemotronHRMSNorm(16), deg=15, v_min=0.5, v_max=2.0, train_safety_clamp=False)
        norm.train()
        norm.prefix = PlaintextPrefix(1)
        norm.prefix.mask = torch.tensor([[True, False, False]])
        x = torch.ones(1, 3, 16, requires_grad=True)
        with torch.no_grad():
            x[0, 0] = 1e4
        out = norm(x)
        out.square().sum().backward()
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(norm.weight.grad).all())

    def test_static_sites_fold_only_the_named_norms(self) -> None:
        """static:mlp+group makes the MLP pre-norms and the Mamba group norms degree-0 scales (no level, no Newton
        step) while every other norm keeps the soft design; the saved config reproduces the calibrated logits."""
        model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
        fresh = copy.deepcopy(model)
        ids, mask = _rows()
        spec = CalibrationSpec.parse("norm:soft,norm_deg:7,norm_newton:1,static:mlp+group,exact:attn")
        ctrl, sites = calibrate_circuit(model, spec, ids, mask)
        self.assertEqual({rec["site"] for rec in sites.values() if "site" in rec},
                         {"mamba", "mlp", "attention", "group", "final"})
        with torch.no_grad():
            logits = model(ids).logits
        with tempfile.TemporaryDirectory() as tmp:
            cfg = FHECircuitConfig.load(ctrl.config.save(Path(tmp) / "c.json"))
        install_fhe_circuit(fresh, cfg).set_alpha(1.0)
        fresh.eval()
        with torch.no_grad():
            self.assertLess((fresh(ids).logits - logits).abs().max().item(), 1e-5)
        budget = compute_ckks_budget(cfg)
        pre_norm = {layer["block_type"]: layer["norm"] for layer in budget["per_layer"].values()}
        self.assertEqual(pre_norm, {"mlp": 0, "mamba": 7, "attention": 7})
        self.assertEqual({layer["group_norm"] for layer in budget["per_layer"].values() if "group_norm" in layer}, {0})
        self.assertEqual(budget["final_norm_levels"], 7)
        with self.assertRaises(ValueError):
            CalibrationSpec.parse("static:mlp+bogus")

    def test_keep_soft_exempts_a_layer_from_its_static_site(self) -> None:
        model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
        ids, mask = _rows()
        first = min(int(k) for k, layer in build_default_fhe_config(model).layers.items() if layer.block_type == "mamba")
        spec = CalibrationSpec.parse(f"norm:soft,norm_deg:7,norm_newton:1,static:group,keep_soft:{first},exact:attn")
        ctrl, _ = calibrate_circuit(model, spec, ids, mask)
        group = {k: layer["group_norm"] for k, layer in compute_ckks_budget(ctrl.config)["per_layer"].items()
                 if "group_norm" in layer}
        self.assertEqual(group.pop(str(first)), 7)
        self.assertTrue(group)
        self.assertEqual(set(group.values()), {0})

    def test_site_alpha_fits_a_tapered_norm_but_runs_it_at_its_own_alpha(self) -> None:
        """A norm mid-ramp is fitted (static: degree 0) while the calibration forward runs it at its own alpha, so
        the ops downstream calibrate on what the ramp feeds them; every other norm runs at alpha 1."""
        model = _stock_nemotron_h(torch.linspace(0.0, 2.0, 8))
        ids, mask = _rows()
        spec = CalibrationSpec.parse("norm:soft,norm_deg:7,static:mlp,exact:attn")
        ctrl, sites = calibrate_circuit(model, spec, ids, mask, site_alpha={"mlp": 0.0})
        norms = ctrl.norm_sites()
        self.assertTrue(norms["mlp"])
        self.assertEqual({(m.deg, m.alpha) for m in norms["mlp"]}, {(0, 0.0)})
        self.assertEqual({m.alpha for m in norms["mamba"] + norms["group"]}, {1.0})
        self.assertEqual(sum(rec.get("site") == "mlp" for rec in sites.values()), len(norms["mlp"]))

    def test_rms_anchor_pulls_token_rms_toward_the_static_scale(self) -> None:
        """L_rms is the mean of (sqrt(v) c - 1)^2 over encrypted tokens: zero for a token at rms 1/c, and its gradient
        shrinks a token above 1/c and grows one below."""
        norm = PolyRMSNorm(_StockNemotronHRMSNorm(16), deg=0, v_min=0.1, v_max=10.0, cheb_coeffs=[0.5])
        norm.rms_anchor, norm.collect_aux = True, True
        # token rms 1/c = 2, twice it, and a quarter of it
        x = torch.stack([torch.full((16,), r) for r in (2.0, 4.0, 0.5)])[None].requires_grad_(True)
        norm(x)
        loss = norm.pop_aux_losses()["rms_loss"]
        eps = norm.variance_epsilon
        expected = sum((((r * r + eps) ** 0.5) * 0.5 - 1.0) ** 2 for r in (2.0, 4.0, 0.5)) / 3
        self.assertAlmostEqual(float(loss), expected, places=5)
        loss.backward()
        self.assertLess(abs(float(x.grad[0, 0].sum())), 1e-4)
        self.assertGreater(float(x.grad[0, 1].sum()), 0.0)  # descent shrinks the loud token
        self.assertLess(float(x.grad[0, 2].sum()), 0.0)  # and grows the quiet one

    def test_newton_steps_approach_rsqrt_near_the_median(self) -> None:
        samples = torch.exp(torch.randn(10_000)) * 3.0
        med = float(samples.median())
        v = torch.linspace(0.6 * med, 1.6 * med, 50)
        target = v.rsqrt()
        errors = {}
        for design in ("static", "newton1", "newton2"):
            deg, lo, hi, coeffs = norm_poly(design, samples, deg=7, margin=1.0, band=16.0)
            errors[design] = float(((eval_chebyshev_torch(v, lo, hi, coeffs) - target).abs() / target).max())
        self.assertLess(errors["newton2"], errors["newton1"])
        self.assertLess(errors["newton1"], errors["static"])
        self.assertLess(errors["newton2"], 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
