import unittest
import torch
from src.corpus import generate_parallel_corpus, tokenize, Vocabulary
from src.model import Seq2SeqAttentionNMT


class TestNMTAttentionVisualizer(unittest.TestCase):
    def test_corpus_minimum_size_requirement(self):
        pairs = generate_parallel_corpus(num_pairs=10500, seed=42)
        self.assertGreaterEqual(len(pairs), 10000)

    def test_seq2seq_multihead_attention_shapes_and_normalization(self):
        pairs = generate_parallel_corpus(num_pairs=200, seed=42)
        src_vocab = Vocabulary()
        trg_vocab = Vocabulary()
        src_vocab.build([tokenize(en) for en, _ in pairs])
        trg_vocab.build([tokenize(fr) for _, fr in pairs])

        model = Seq2SeqAttentionNMT(len(src_vocab), len(trg_vocab), embed_dim=32, hidden_dim=64, num_heads=4)
        src_ids = src_vocab.encode(tokenize("i see the red car today"), add_eos=True)
        pred_ids, per_step_heads = model.translate_with_attention(src_ids, max_len=10)

        self.assertGreater(len(pred_ids), 0)
        self.assertEqual(len(per_step_heads), len(pred_ids))
        # Check 4 heads and softmax sum-to-1 across source tokens
        self.assertEqual(len(per_step_heads[0]), 4)
        self.assertEqual(len(per_step_heads[0][0]), len(src_ids))
        self.assertAlmostEqual(sum(per_step_heads[0][0]), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
