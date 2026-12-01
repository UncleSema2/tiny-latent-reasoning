import re
import unittest
from pathlib import Path

import yaml


class PublicSourceTests(unittest.TestCase):
    def test_hook_rejects_private_service_names(self):
        root = Path(__file__).resolve().parents[1]
        config = yaml.safe_load((root / ".pre-commit-config.yaml").read_text())
        hook = next(
            hook
            for repo in config["repos"]
            for hook in repo["hooks"]
            if hook["id"] == "public-source"
        )
        expression = re.compile(hook["entry"])
        for value in (
            "ml" + "space",
            "ml" + "sj",
            "gi" + "ga.example",
            "gi" + "gahf",
            "git" + "lab",
            "cloud" + ".ru",
            "job_" + "submitter",
        ):
            with self.subTest(value=value):
                self.assertIsNotNone(expression.search(value))
        self.assertIsNone(expression.search(hook["entry"]))


if __name__ == "__main__":
    unittest.main()
