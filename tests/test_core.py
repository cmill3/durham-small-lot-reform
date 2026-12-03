"""Unit tests for the definitions and spatial statistics the findings depend on.

Run with:  python -m unittest discover tests      (pytest also works)

Tests that need the raw Durham data are skipped when it isn't present.
"""
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers import durham_small_homes as dsh  # noqa: E402


class Definitions(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(dsh.SMALL_HOUSE_HEATED_SQFT, 1300)
        self.assertEqual(dsh.SMALL_LOT_SQFT, 5000)
        self.assertEqual(str(dsh.REFORM_DATE.date()), "2019-10-01")

    def test_periods(self):
        years = pd.Series([2014, 2015, 2019, 2020, 2021, 2022, 2025, 2026])
        got = dsh.assign_period(years).tolist()
        self.assertTrue(pd.isna(got[0]) and pd.isna(got[-1]))
        self.assertEqual(got[1:7], ["Baseline 2015-19", "Baseline 2015-19", "Ramp-up 2020-21",
                                    "Ramp-up 2020-21", "Post-reform 2022-25", "Post-reform 2022-25"])


class Affordability(unittest.TestCase):
    def test_price_scales_with_income(self):
        a, b = dsh.max_affordable_price(50_000, 2025), dsh.max_affordable_price(100_000, 2025)
        self.assertAlmostEqual(b / a, 2.0, places=6)

    def test_higher_rates_mean_lower_prices(self):
        # 2021 averaged 2.96%, 2023 6.81%
        self.assertGreater(dsh.max_affordable_price(100_000, 2021), dsh.max_affordable_price(100_000, 2023))

    def test_plausible_magnitude(self):
        # 80% of 2025 AMI at 6.6%, 10% down: a few hundred thousand dollars
        p = dsh.max_affordable_price(0.8 * dsh.HUD_AMI[2025], 2025)
        self.assertTrue(250_000 < p < 400_000, p)


class SpatialStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import h3
        from helpers import durham_devmodel as M
        cls.M = M
        centre = h3.latlng_to_cell(35.99, -78.90, 9)
        cls.cells = sorted(h3.grid_disk(centre, 8))
        cls.nb = M.neighbours(cls.cells)
        lat = np.array([h3.cell_to_latlng(c)[0] for c in cls.cells])
        cls.clustered = (lat > np.median(lat)).astype(float)          # north half high, south half low

    def test_neighbours_symmetric(self):
        for i, n in enumerate(self.nb):
            for j in n:
                self.assertIn(i, self.nb[j])

    def test_morans_i_detects_clustering(self):
        i, p = self.M.morans_i(self.clustered, self.nb, permutations=199)
        self.assertGreater(i, 0.5)
        self.assertLess(p, 0.01)

    def test_morans_i_random_is_near_zero(self):
        x = np.random.default_rng(1).normal(size=len(self.cells))
        i, p = self.M.morans_i(x, self.nb, permutations=199)
        self.assertLess(abs(i), 0.15)
        self.assertGreater(p, 0.01)

    def test_lisa_labels(self):
        labels = self.M.local_morans(self.clustered, self.nb, permutations=99)
        self.assertIn("High-High", set(labels))
        self.assertIn("Low-Low", set(labels))


class Gtfs(unittest.TestCase):
    def test_clean_gtfs_drops_empty_tables(self):
        from helpers import durham_access as acc
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "feed.zip"
            with zipfile.ZipFile(src, "w") as z:
                z.writestr("stops.txt", "stop_id,stop_lat,stop_lon\r\n1,36,-78.9\r\n")
                z.writestr("transfers.txt", "from_stop_id,to_stop_id,transfer_type\r\n")
            old = dsh.CACHE
            dsh.CACHE = Path(d)
            try:
                out = acc.clean_gtfs(src)
            finally:
                dsh.CACHE = old
            names = zipfile.ZipFile(out).namelist()
            self.assertIn("stops.txt", names)
            self.assertNotIn("transfers.txt", names)
            self.assertNotEqual(out.name, src.name)   # r5py caches by base name


@unittest.skipUnless(dsh.PERMITS_GEOJSON.exists() or (dsh.CACHE / "new_residential.pkl").exists(),
                     "raw Durham permit data not present")
class PermitData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new = dsh.load_new_residential()

    def test_small_house_flag_matches_heated_area_rule(self):
        sf = self.new[self.new.BLD_Type.eq("Single Family House") & self.new.size_source.eq("county heated area")]
        self.assertTrue((sf.small_house == (sf.heated_sqft <= dsh.SMALL_HOUSE_HEATED_SQFT)).all())

    def test_small_lot_flag(self):
        sf = self.new[self.new.BLD_Type.eq("Single Family House") & self.new.SQFT_LAND.notna()]
        self.assertTrue((sf.small_lot == (sf.SQFT_LAND < dsh.SMALL_LOT_SQFT)).all())

    def test_headline_post_reform_count(self):
        sf = self.new[self.new.BLD_Type.eq("Single Family House") & self.new.period.eq("Post-reform 2022-25")]
        n = int((sf.small_house & sf.small_lot & sf.lon.notna()).sum())
        self.assertEqual(n, 310)   # the count on the maps and in DATA_GUIDE.md


if __name__ == "__main__":
    unittest.main()
