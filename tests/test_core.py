"""Offline tests. All examples use synthetic values."""

import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from twinscale.adapters import MossSpeakerAdapter, AcousticSkip, activity_masks, frame_states
from twinscale.artifacts import fetch, matches
from twinscale.audio import parse, audio
from twinscale.conditioning import acoustic_hook, condition
from twinscale.penalty import TokenPenalty, penalize_repeats
from twinscale.voice import observations, VOICE


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_native_turns_keep_the_generated_labels(self):
        raw = "[0.00][S01]hello[1.40][1.00][S09]hi[2.15]"
        rows, counts = parse(raw, 2.0)
        self.assertEqual([s["speaker_id"] for s in rows], ["S01", "S09"])
        self.assertEqual(rows[0]["end"], 1.4)
        self.assertEqual(rows[1]["end"], 2.0)
        self.assertEqual(counts, dict(dropped_spans=0, clipped_ends=1, malformed_blocks=0))

    def test_empty_and_invalid_intervals(self):
        rows, counts = parse("bad [1.00][S02]x[0.90][1.23][S03] [2.00]", 3.0)
        self.assertEqual(rows, [])
        self.assertEqual(counts["dropped_spans"], 2)
        self.assertEqual(counts["malformed_blocks"], 1)

    def test_first_channel(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "two.wav"
            sf.write(path, np.column_stack([np.zeros(1600), np.ones(1600)]), 16000)
            values = audio({"audio": path, "duration": 0.1})
            self.assertEqual(values.shape, (1600,))
            self.assertEqual(float(abs(values).max()), 0.0)

    def test_masks_and_partial_tail(self):
        p = torch.zeros(9, 8)
        p[1, 0] = 1
        p[2, :2] = 1
        scene, state = activity_masks(p)
        torch.testing.assert_close(scene.sum(-1), torch.ones(9))
        torch.testing.assert_close(state.sum(-1), torch.ones(9, 8))
        self.assertEqual(state[2, 1, 2].item(), 1)
        for step, n in [(2, 5), (8, 2)]:
            global_, local = frame_states(p, 9 * 160, n, stride=step)
            self.assertEqual(global_.shape, (n, 3))
            self.assertEqual(local.shape, (n, 8, 3))
            self.assertEqual(global_[-1, 0].item(), 1.0)
        with self.assertRaises(ValueError):
            frame_states(p, 9 * 160, 3, stride=8)

    def test_clips_use_only_active_single_speaker_regions(self):
        p = np.zeros((301, 8), dtype=np.float32)
        p[:125, 0] = 0.95
        p[125:, 1:3] = 0.95
        _, clips = observations(np.ones(301 * 160, dtype=np.float32), p, VOICE)
        items = list(clips)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0][0], (0, 0))
        self.assertAlmostEqual(items[0][1], 1.25)
        self.assertEqual(items[0][2].shape, (48000,))

    def test_no_voice_support(self):
        bank = (
            np.zeros((100, 8), np.float32),
            np.zeros((1, 8, 192), np.float32),
            np.zeros((1, 8), np.float32),
        )
        scene, states, voices, c = condition(bank, 16000, None, "cpu", stride=2)
        self.assertEqual(scene.shape, (50, 3))
        self.assertEqual(states.shape, (50, 8, 3))
        self.assertTrue((voices == 0).all() and (c == 0).all())

    @torch.no_grad()
    def test_adapter_mix_and_skip(self):
        scene, states = frame_states(torch.rand(32, 8), 32 * 160, 4)
        a = torch.randn(1, 4, 1024)
        voices = torch.randn(8, 192)
        conf = torch.rand(8)
        model = MossSpeakerAdapter(4, 0.05, 0.2).eval()
        shape = []
        handle = model.mix.register_forward_pre_hook(lambda m, args: shape.append(args[0].shape))
        b = model(a, scene, states, voices, conf)
        handle.remove()
        self.assertEqual(shape, [(4, 3075)])
        torch.testing.assert_close(a, b)
        skip = AcousticSkip().eval()
        torch.testing.assert_close(skip(a[0], a, b, scene, states, voices, conf), b)

    def test_early_hook_does_not_change_padding(self):
        layer = torch.nn.Identity()
        inputs = torch.zeros(2, 5, 4)
        calls = []
        with acoustic_hook(layer, lambda x, *_: x + 1, (torch.zeros(7, 3),), calls):
            out = layer(inputs).flatten(0, 1)
        self.assertEqual(len(calls), 1)
        self.assertTrue((out[:7] == 1).all() and (out[7:] == 0).all())
        self.assertTrue((layer(inputs) == 0).all())

    @torch.no_grad()
    def test_penalty_affects_only_the_input_token(self):
        from types import SimpleNamespace

        embed = torch.nn.Embedding(20, 1024)
        head = torch.nn.Linear(1024, 20)
        model = SimpleNamespace(
            model=SimpleNamespace(language_model=SimpleNamespace(embed_tokens=embed)), lm_head=head
        )
        penalty = TokenPenalty()
        penalty.offset.fill_(-1000.0)
        token = torch.tensor([[5]])
        before = head(embed(token))
        with penalize_repeats(model, penalty) as count:
            after = head(embed(token))
        self.assertEqual(count.item(), 1)
        self.assertEqual((after != before).sum().item(), 1)
        self.assertLess(after[0, 0, 5], before[0, 0, 5])
        torch.testing.assert_close(head(embed(token)), before)

    @patch("twinscale.artifacts.time.sleep")
    @patch("twinscale.artifacts.urllib.request.build_opener")
    def test_download_retry_and_cache(self, opener, sleep):
        source = opener.return_value
        source.open.side_effect = [TimeoutError(), BytesIO(b"truncated"), BytesIO(b"valid")]
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "model"

            def verify(path):
                return path.read_bytes() == b"valid"

            fetch("https://example.org/model", file, verify)
            fetch("https://example.org/model", file, verify)
            self.assertTrue(verify(file))
            self.assertEqual(source.open.call_count, 3)
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual(list(file.parent.iterdir()), [file])

    @patch("twinscale.artifacts.time.sleep")
    @patch("twinscale.artifacts.urllib.request.build_opener")
    def test_rejects_unverified_download(self, opener, sleep):
        opener.return_value.open.side_effect = [BytesIO(b"bad") for _ in range(3)]
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "model"
            file.write_bytes(b"original")
            with self.assertRaises(RuntimeError):
                fetch("https://example.org/model", file, lambda p: False)
            self.assertEqual(file.read_bytes(), b"original")
            with self.assertRaises(ValueError):
                fetch("http://example.org/model", file, lambda p: False)

    def test_detects_same_size_file_change(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "weights"
            file.write_bytes(b"abc")
            desc = {"size": 3, "lfs": {"sha256": hashlib.sha256(b"abc").hexdigest()}}
            self.assertTrue(matches(file, desc))
            file.write_bytes(b"xyz")
            self.assertFalse(matches(file, desc))


if __name__ == "__main__":
    unittest.main()
