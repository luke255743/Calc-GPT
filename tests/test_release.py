import unittest, json, hashlib
import torch
from train.core import split, BOS, EOS, V, encode, normalize
from inference.predict import ROOT, load, generate
from benchmark.run import cases, original


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.m = load()

    def test_architecture(self):
        m = self.m
        self.assertEqual(sum(p.numel() for p in m.parameters()), 2433435)
        self.assertTrue(all(torch.isfinite(p).all() for p in m.parameters()))
        self.assertEqual(len(m.state_dict()), 78)
        self.assertEqual(
            "".join(json.loads((ROOT / "model/tokenizer.json").read_text())["vocab"][:24]), V
        )
        self.assertEqual(normalize("１２乘以３"), "12*3=")

    def test_examples(self):
        data = json.loads((ROOT / "benchmark/original.json").read_text())
        self.assertEqual(data["estimated_flops"], 6 * data["parameters"] * data["tokens"])
        for k, z in data["eval"].items():
            for q, _, raw in z["examples"]:
                self.assertEqual(generate(self.m, [q], k.split("_")[1]), [(raw, True)])

    def test_new_set(self):
        folder = ROOT / "benchmark/results"
        file = folder / "predictions.jsonl"
        stats = json.loads((folder / "scores.json").read_text())
        self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), stats["sha256"])
        hold = dict(cases(1000))
        old = original()
        self.assertEqual(len(old), 797)
        seen = set()
        outputs = {}
        for line in file.read_text().splitlines():
            row = json.loads(line)
            q = row["question"]
            k = row["group"]
            mode = row["mode"]
            self.assertNotIn((q, mode), seen)
            seen.add((q, mode))
            self.assertNotIn(q, old)
            self.assertTrue(split(q))
            self.assertEqual(hold[k][q], row["expected"])
            if k == "rem":
                self.assertIn("~", row["expected"])
            s = row["raw"]
            self.assertEqual(
                row["correct"],
                row["eos"]
                and s.rsplit("@", 1)[-1] == row["expected"]
                and (mode == "instant" or "@" in s),
            )
            outputs.setdefault((k, mode), []).append(row)
        self.assertEqual(len(seen), 16306)
        for (k, mode), rows in outputs.items():
            self.assertEqual([sum(r["correct"] for r in rows), len(rows)], stats["groups"][k][mode])
            self.assertEqual(len(rows), len(hold[k]))
            # Check a cached batch output against the full-prefix reference, including extrapolation cases.
            row = rows[len(rows) // 2]
            q = row["question"]
            ids = [BOS] + encode(normalize(q) + ("!" if mode == "thinking" else "@"))
            seq = []
            ended = False
            with torch.inference_mode():
                for _ in range(160 if mode == "thinking" else 16):
                    idx = self.m(torch.tensor([ids]))[0, -1].argmax().item()
                    if idx == EOS:
                        ended = True
                        break
                    seq.append(V[idx] if idx < len(V) else "?")
                    ids.append(idx)
            self.assertEqual(("".join(seq), ended), (row["raw"], row["eos"]))


if __name__ == "__main__":
    unittest.main()
