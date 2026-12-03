#!/usr/bin/env python3

import argparse
import json
import unittest
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse


class TexmexSourceCatalogTest(unittest.TestCase):
    def test_catalog_has_complete_texmex_contract(self):
        catalog_path = Path(ARGS.catalog)
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

        self.assertEqual(catalog["format_version"], 1)
        self.assertEqual(set(catalog["datasets"]), {"sift1m", "gist1m"})
        for name, item in catalog["datasets"].items():
            parsed = urlparse(item["url"])
            self.assertIn(parsed.scheme, ("http", "https", "ftp"))
            self.assertEqual(
                parsed.scheme,
                "ftp",
                "the canonical IRISA HTTP endpoint rejects archive downloads",
            )
            self.assertTrue(parsed.hostname and parsed.hostname.endswith("irisa.fr"))
            self.assertEqual(item["distance"], "squared_l2")
            self.assertEqual(item["base_count"], 1_000_000)
            self.assertTrue(item["base_member"].endswith("_base.fvecs"))
            self.assertTrue(item["query_member"].endswith("_query.fvecs"))
            self.assertFalse(Path(item["archive_name"]).is_absolute())
            self.assertEqual(PurePosixPath(item["base_member"]).parts[0], name[:-2])
            self.assertIn("verify", item["count_note"].lower())
            self.assertIn("not redistributed", item["redistribution_notice"].lower())
            self.assertRegex(item["official_md5"], r"^[0-9a-f]{32}$")
            self.assertEqual(
                item["official_md5_url"],
                "ftp://ftp.irisa.fr/local/texmex/corpus/MD5SUM",
            )

        self.assertEqual(catalog["datasets"]["sift1m"]["dimension"], 128)
        self.assertEqual(catalog["datasets"]["gist1m"]["dimension"], 960)
        self.assertGreaterEqual(catalog["datasets"]["sift1m"]["query_count"], 1200)
        self.assertGreaterEqual(catalog["datasets"]["gist1m"]["query_count"], 1000)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    unittest.main(argv=["test_texmex_source_catalog.py"])
