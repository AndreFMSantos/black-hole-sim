import unittest

import truescale as T


class TrueScaleTests(unittest.TestCase):
    def test_units_sgr_a_star(self):
        self.assertAlmostEqual(T.TG, 21.16, places=1)          # s per M (units.hpp)
        self.assertAlmostEqual(T.RG_KM, 6.345e6, delta=2e3)    # km per M

    def test_radius_endpoints_and_monotonic(self):
        self.assertAlmostEqual(T.radius(0.0), 500.0)
        self.assertAlmostEqual(T.radius(1.0), 3.0)
        self.assertAlmostEqual(T.radius(2.0), 3.0)             # clamped (overlap frames)
        rs = [T.radius(i / 100) for i in range(101)]
        self.assertTrue(all(a > b for a, b in zip(rs, rs[1:])))

    def test_period_at_isco_scale(self):
        # r = 6, a = 0.9375: 2 pi (6^1.5 + 0.9375) M = 98.2 M = 2079 s = 34.7 min
        self.assertAlmostEqual(T.period_s(6.0) / T.TG, 98.2, delta=0.1)
        self.assertEqual(T.human_time(T.period_s(6.0)), "34.7 min")

    def test_hud_is_ffmpeg_safe(self):
        for r in (500.0, 40.0, 6.0, 3.0):
            h = T.hud(r)
            self.assertFalse(any(c in h for c in ":,;'\\%"), h)
        self.assertTrue(T.hud(500.0).startswith("r = 500.0 M   3.17e+09 km"), T.hud(500.0))

    def test_sendcmd_one_line_per_frame(self):
        txt = T.sendcmd(31, 30.0, 1.0)
        self.assertEqual(len(txt.strip().split("\n")), 31)


if __name__ == "__main__":
    unittest.main()
