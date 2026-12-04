"""The slow version of video 2: the speeds the author asked for (2026-11-27), per second of video, whatever the clip length."""
import unittest

import segments_v5 as N
import segments_v5_slow as S
import slowmotion as M
import wh_orbit_clip as WC


def dur(sid):
    return next(s.dur for s in S.SEGMENTS if s.id == sid)


class Speeds(unittest.TestCase):
    def per_second(self, f, d):
        """every one-second step of f over the clip and its overlap"""
        return [f(s + 1.0) - f(s) for s in range(int(d))]

    def assertRate(self, f, d, rate):
        for step in self.per_second(f, d):
            self.assertAlmostEqual(step, rate, places=9)

    def test_camera_orbit_is_one_degree_per_second(self):
        for clip in (0, 1):
            self.assertRate(lambda s, c=clip: M.debris(c, s)[0], 20, 1.0)
        self.assertRate(lambda s: M.interstellar(s, 20)[0], 20, 1.0)
        self.assertEqual(M.TRUESCALE_DEG_PER_S, 1.0)

    def test_disks_advance_one_or_two_m_per_second(self):
        self.assertRate(lambda s: M.interstellar(s, 20)[3], 20, 1.0)
        self.assertRate(M.fly_disk_time, 26, 1.0)
        self.assertRate(lambda s: M.debris(0, s)[1], 15, 2.0)   # the ring
        self.assertRate(M.debdisk_time, 15, 2.0)

    def test_stream_uses_the_app_debris_default(self):
        self.assertRate(lambda s: M.debris(1, s)[1], 40, 40.0)

    def disk_time(self, f):
        def t_m(s):
            i0, frac = f(s)
            self.assertTrue(0.0 <= frac < 1.0)
            return (i0 + frac) * M.DUMP_M
        return t_m

    def test_sane_grmhd_advances_two_m_per_second(self):
        self.assertRate(self.disk_time(M.sane_dump), 30, 2.0)
        self.assertEqual(M.sane_dump(0.0), (300, 0.0))

    def test_tilted_run_is_fast_enough_to_see_the_precession(self):
        t_m = self.disk_time(M.lt_dump)
        self.assertRate(t_m, 20, 240.0)
        self.assertEqual(M.lt_dump(0.0), (120, 0.0))
        # the whole clip stays inside the interval of the precession fit (2000 to 10000 M, note 43)
        self.assertGreaterEqual(t_m(0.0), 2000.0)
        self.assertLessEqual(t_m(dur("t03") + S.OVERLAP), 10000.0)

    def test_wormhole_crossing_reaches_the_other_sky(self):
        self.assertRate(M.wh_tau, 30, 1.0)
        # measured with the renderer: this path crosses the throat at tau ~ 17 and is at l = -6.5 rho at tau = 26
        self.assertGreaterEqual(M.wh_tau(dur("t06")), 26.0)
        # the bouncing path (0.056 c sideways) is closest at tau = 17.1 and the throat has left the view at tau ~ 18.6 (measured with the renderer);
        # 22 s was chosen by the author: after that there is only sky
        self.assertEqual(dur("t07"), 22)
        self.assertGreaterEqual(M.wh_tau(dur("t07")), 18.6 + 3.0)

    def test_bounce_passes_close_to_the_throat_without_crossing(self):
        extra = WC.CLIPS[1][4]
        self.assertEqual(extra, ["--wh-orbit", "12,-0.6,0.056"])
        _, beta_l, beta_perp = map(float, extra[1].split(","))
        # crossing needs beta_perp below |beta_l| / sqrt(r(l0)^2 - 1) = 0.0471 c, with r(12) = 12.7716 throat radii
        critical = abs(beta_l) / (12.7716 ** 2 - 1) ** 0.5
        self.assertGreater(beta_perp, critical)
        self.assertLess(beta_perp, 1.25 * critical)

    def test_free_fly_path_covers_the_clip(self):
        total = sum(float(seg.split(":")[0]) for seg in M.FLY_PATH.split(";"))
        self.assertGreaterEqual(total, dur("t08") + S.OVERLAP)


class Segments(unittest.TestCase):
    def test_same_clips_as_the_normal_version_and_never_shorter(self):
        self.assertEqual([s.id for s in S.SEGMENTS], [s.id for s in N.SEGMENTS])
        for slow, normal in zip(S.SEGMENTS, N.SEGMENTS):
            self.assertGreaterEqual(slow.dur, normal.dur, slow.id)
            self.assertEqual(slow.args, normal.args, slow.id)

    def test_captions_do_not_quote_the_normal_speeds(self):
        text = " ".join(s.title + " " + s.key for s in S.SEGMENTS)
        for stale in ("600 M", "400 M in 10 s", "one frame per snapshot", "precesses as one body"):
            self.assertNotIn(stale, text)

    def test_tilted_torus_captions_say_what_was_measured(self):
        """note 43: the shells share a rate but stay twisted, and the period is extrapolated from about 200 degrees"""
        for module in (N, S):
            seg = next(s for s in module.SEGMENTS if s.id == "t03")
            text = seg.title + " " + seg.key
            for needed in ("common rate", "14 500 M", "extrapolated from about 200°"):
                self.assertIn(needed, text, module.__name__)
            for overstated in ("as one body", "whole disk", "solid"):
                self.assertNotIn(overstated, text, module.__name__)

    def test_slow_tilted_torus_caption_matches_its_speed(self):
        seg = next(s for s in S.SEGMENTS if s.id == "t03")
        covered = M.LT_M_PER_S * seg.dur
        self.assertIn(f"{M.LT_M_PER_S:.0f} M per second ({covered:.0f} M in {seg.dur:.0f} s)", seg.key)
        self.assertIn(f"about {0.0247 * covered:.0f}°", seg.key)  # 0.0247 deg/M: common rate fitted in note 43

    def test_interstellar_caption_matches_the_approved_look(self):
        for module in (N, S):
            seg = next(s for s in module.SEGMENTS if s.id == "t05e")
            self.assertIn("a = 0.6", seg.key)
            self.assertNotIn("shadow", (seg.title + seg.key).lower())  # the shadow term no longer exists

    def test_bounce_caption_quotes_the_new_path(self):
        for module in (N, S):
            seg = next(s for s in module.SEGMENTS if s.id == "t07")
            self.assertIn("0.056 c sideways", seg.key)
            self.assertIn("1.19 throat radii", seg.key)


class Pipeline(unittest.TestCase):
    def test_only_the_ship_route_is_rendered_in_pq(self):
        """assemble.py converts every PNG clip from SDR to PQ: a PNG already rendered with --hdr10 is encoded twice and looks washed out."""
        with open(M.__file__.rsplit("/", 1)[0] + "/render.py") as f:
            lines = [ln for ln in f if '"--hdr10"' in ln]
        self.assertEqual(len(lines), 1, lines)
        self.assertIn('seg.args.get("flags"', lines[0])  # the route command line

    def test_the_interstellar_look_is_defined_only_by_the_preset(self):
        """One definition (presets.hpp), shared with the app and guarded by tests/look_interstellar3d.py: render.py must not restate it."""
        with open(M.__file__.rsplit("/", 1)[0] + "/render.py") as f:
            text = f.read()
        block = text[text.index('if kind == "interstellar3d":'):text.index("batch_lines.append(")]
        self.assertIn('"--preset", "interstellar3d"', block)
        for flag in ("--a", "--hr", "--tau", "--flare", "--exposure", "--fov", "--glare", "--rout", "--edge-soft", "--vol-sub",
                     "--disk-filaments", "--disk-rings", "--disk-arms"):
            self.assertNotIn(f'"{flag}"', block)


if __name__ == "__main__":
    unittest.main()
