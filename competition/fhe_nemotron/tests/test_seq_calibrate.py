"""Sequential calibration and the depth-free circuit designs (static norms, pow_exp attention, static decay)."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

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
from competition.fhe_nemotron.poly_ops import PlaintextPrefix  # noqa: E402
from competition.fhe_nemotron.schema import eval_chebyshev_torch  # noqa: E402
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
        for spec in (None, "norm:soft,norm_newton:1,exact:attn+mlp+mamba_silu", "norm:soft,norm_newton:1,act:lsq,exact:attn"):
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
