"""The final cut of video 2 (author's review of 2026-11-28): one video that mixes clips of the normal and the slow versions."""
import pathlib
import tempfile
import unittest

import compose_final as C
import segments_v5 as N
import segments_v5_final as F
import segments_v5_slow as S

CUT = [("t01", "slow"), ("t02", "normal"), ("t03", "slow"), ("t04", "slow"), ("t05d", "slow"), ("t05", "normal"), ("t05e", "slow"), ("t06", "slow"),
       ("t07", "slow"), ("t08", "normal"), ("t10", "slow")]


def by_id(module, sid):
    return next(s for s in module.SEGMENTS if s.id == sid)


class FinalCut(unittest.TestCase):
    def test_order_and_versions(self):
        self.assertEqual([(s.id, F.SOURCE[s.id]) for s in F.SEGMENTS], CUT)

    def test_each_clip_keeps_the_length_and_captions_of_its_version(self):
        for seg in F.SEGMENTS:
            origin = by_id({"normal": N, "slow": S}[F.SOURCE[seg.id]], seg.id)
            if seg.id == "t01":
                self.assertEqual((seg.dur, seg.title), (origin.dur, origin.title))
            else:
                self.assertEqual(seg, origin)

    def test_the_opening_card_no_longer_announces_the_removed_true_scale_clip(self):
        card = by_id(F, "t01")
        self.assertNotIn("true scale", card.key)
        self.assertIn("wormhole", card.key)

    def test_starts_follow_the_new_order(self):
        starts, total = F.starts()
        self.assertEqual(total, 170)
        self.assertEqual(starts["t01"], 0)
        self.assertEqual((starts["t05d"], starts["t05"], starts["t05e"]), (59, 74, 84))

    def test_frames_needed_per_clip(self):
        self.assertEqual(F.frames_needed("t02"), 630)   # 20 s plus the 1 s cross-fade
        self.assertEqual(F.frames_needed("t10"), 120)   # last clip: no cross-fade


class Frames(unittest.TestCase):
    def folder(self, numbers):
        d = pathlib.Path(self.tmp.name) / str(len(list(pathlib.Path(self.tmp.name).iterdir())))
        d.mkdir()
        for k in numbers:
            (d / f"frame_{k:05d}.png").write_bytes(b"x")
        return d

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_renderer_frames_start_at_zero_and_ffmpeg_cards_at_one(self):
        for first in (0, 1):
            got = C.clip_frames(self.folder(range(first, first + 5)), 5)
            self.assertEqual([f.name for f in got], [f"frame_{k:05d}.png" for k in range(first, first + 5)])

    def test_a_gap_or_a_short_clip_stops_everything(self):
        for numbers in ([0, 1, 3, 4, 5], [0, 1, 2, 3], []):
            with self.assertRaises(SystemExit):
                C.clip_frames(self.folder(numbers), 5)


if __name__ == "__main__":
    unittest.main()
