import random
import re
from collections import Counter
from typing import List, Tuple, Dict

SPECIAL_TOKENS = ["<pad>", "<sos>", "<eos>", "<unk>"]
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3


def tokenize(text: str) -> List[str]:
    text = text.lower().strip()
    text = re.sub(r"([?.!,¿¡'])", r"  ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split(" ") if text else []


class Vocabulary:
    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.token_to_idx: Dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.idx_to_token: Dict[int, str] = {idx: tok for idx, tok in enumerate(SPECIAL_TOKENS)}

    def build(self, sentences: List[List[str]]) -> None:
        counts = Counter(tok for sent in sentences for tok in sent)
        for tok, freq in sorted(counts.items()):
            if freq >= self.min_freq and tok not in self.token_to_idx:
                idx = len(self.token_to_idx)
                self.token_to_idx[tok] = idx
                self.idx_to_token[idx] = tok

    def encode(self, tokens: List[str], add_eos: bool = True) -> List[int]:
        ids = [self.token_to_idx.get(t, UNK_IDX) for t in tokens]
        if add_eos:
            ids.append(EOS_IDX)
        return ids

    def decode(self, ids: List[int], stop_at_eos: bool = True) -> List[str]:
        tokens = []
        for i in ids:
            if stop_at_eos and i == EOS_IDX:
                break
            if i not in (PAD_IDX, SOS_IDX, EOS_IDX):
                tokens.append(self.idx_to_token.get(i, "<unk>"))
        return tokens

    def __len__(self) -> int:
        return len(self.token_to_idx)

    def state_dict(self) -> dict:
        return {"min_freq": self.min_freq, "token_to_idx": self.token_to_idx}

    @classmethod
    def from_state_dict(cls, state: dict) -> "Vocabulary":
        vocab = cls(min_freq=state["min_freq"])
        vocab.token_to_idx = state["token_to_idx"]
        vocab.idx_to_token = {int(v): k for k, v in vocab.token_to_idx.items()}
        return vocab


def generate_parallel_corpus(num_pairs: int = 12500, seed: int = 42) -> List[Tuple[str, str]]:
    """
    Generates >= 10,000 diverse English -> French parallel sentence pairs featuring:
      - Post-nominal adjective reordering (e.g., 'the blue book' -> 'le livre bleu')
      - Subject-verb agreement, negation, questions, and prepositional locations
      - Rich lexical combinations so attention heatmaps demonstrate sharp diagonal & off-diagonal swaps
    """
    rng = random.Random(seed)

    subjects = [
        ("i", "je", "vois"),
        ("you", "tu", "vois"),
        ("he", "il", "voit"),
        ("she", "elle", "voit"),
        ("we", "nous", "voyons"),
        ("they", "ils", "voient"),
        ("the student", "l'étudiant", "lit"),
        ("the engineer", "l'ingénieur", "prépare"),
        ("the doctor", "le médecin", "examine"),
        ("the artist", "l'artiste", "peint"),
        ("my friend", "mon ami", "cherche"),
        ("the teacher", "le professeur", "explique"),
    ]

    # (en_noun, fr_det_noun, gender_is_fem)
    nouns = [
        ("car", "la voiture", True),
        ("book", "le livre", False),
        ("house", "la maison", True),
        ("cat", "le chat", False),
        ("dog", "le chien", False),
        ("apple", "la pomme", True),
        ("train", "le train", False),
        ("flower", "la fleur", True),
        ("computer", "l'ordinateur", False),
        ("letter", "la lettre", True),
        ("bicycle", "le vélo", False),
        ("painting", "le tableau", False),
    ]

    # (en_adj, fr_masc, fr_fem) — placed BEFORE noun in English, AFTER noun in French!
    adjectives = [
        ("red", "rouge", "rouge"),
        ("blue", "bleu", "bleue"),
        ("green", "vert", "verte"),
        ("black", "noir", "noire"),
        ("white", "blanc", "blanche"),
        ("small", "petit", "petite"),
        ("fast", "rapide", "rapide"),
        ("new", "nouveau", "nouvelle"),
        ("old", "vieux", "vieille"),
        ("beautiful", "beau", "belle"),
    ]

    verbs_present = [
        ("likes", "aime"),
        ("buys", "achète"),
        ("finds", "trouve"),
        ("prefers", "préfère"),
        ("brings", "apporte"),
        ("watches", "regarde"),
    ]

    locations = [
        ("in the garden", "dans le jardin"),
        ("near the station", "près de la gare"),
        ("at the library", "à la bibliothèque"),
        ("in the city", "dans la ville"),
        ("on the table", "sur la table"),
        ("today", "aujourd'hui"),
        ("every morning", "chaque matin"),
    ]

    pairs_set = set()

    # Curated canonical examples for demo showcase
    canonical = [
        ("i see the red car today", "je vois la voiture rouge aujourd'hui"),
        ("she reads the small blue book at the library", "elle lit le livre bleu petit à la bibliothèque"),
        ("the engineer prepares the new computer today", "l'ingénieur prépare l'ordinateur nouveau aujourd'hui"),
        ("we like the beautiful green garden", "nous aimons le jardin vert beau"),
        ("my friend finds the black cat in the garden", "mon ami trouve le chat noir dans le jardin"),
        ("they watch the fast white train near the station", "ils regardent le train blanc rapide près de la gare"),
        ("does the student read the old letter today ?", "est-ce que l'étudiant lit la lettre vieille aujourd'hui ?"),
        ("she does not buy the expensive red car", "elle n'achète pas la voiture rouge chère"),
    ]
    for en, fr in canonical:
        pairs_set.add((en, fr))

    while len(pairs_set) < num_pairs:
        en_subj, fr_subj, fr_default_verb = rng.choice(subjects)
        en_noun, fr_det_noun, is_fem = rng.choice(nouns)
        en_adj, fr_adj_m, fr_adj_f = rng.choice(adjectives)
        fr_adj = fr_adj_f if is_fem else fr_adj_m
        en_loc, fr_loc = rng.choice(locations)

        template_id = rng.randint(0, 4)
        if template_id == 0:
            # Adjective-Noun swap sentence: "he sees the red car today" -> "il voit la voiture rouge aujourd'hui"
            en_v = "see" if en_subj in ("i", "you", "we", "they") else "sees"
            en_sent = f"{en_subj} {en_v} the {en_adj} {en_noun} {en_loc}"
            fr_sent = f"{fr_subj} {fr_default_verb} {fr_det_noun} {fr_adj} {fr_loc}"
        elif template_id == 1:
            # Third-person transitive action with adjective inversion
            en_s, fr_s, _ = rng.choice(subjects[2:])
            en_v, fr_v = rng.choice(verbs_present)
            en_sent = f"{en_s} {en_v} the {en_adj} {en_noun} {en_loc}"
            fr_sent = f"{fr_s} {fr_v} {fr_det_noun} {fr_adj} {fr_loc}"
        elif template_id == 2:
            # Question form
            en_s, fr_s, _ = rng.choice(subjects[2:])
            en_v_base, fr_v = rng.choice([("like", "aime"), ("buy", "achète"), ("find", "trouve"), ("watch", "regarde")])
            en_sent = f"does {en_s} {en_v_base} the {en_adj} {en_noun} ?"
            fr_sent = f"est-ce que {fr_s} {fr_v} {fr_det_noun} {fr_adj} ?"
        elif template_id == 3:
            # Two-object comparative clause
            en_n2, fr_n2, is_fem2 = rng.choice(nouns)
            en_a2, fr_a2_m, fr_a2_f = rng.choice(adjectives)
            fr_a2 = fr_a2_f if is_fem2 else fr_a2_m
            en_sent = f"the {en_adj} {en_noun} is near the {en_a2} {en_n2}"
            fr_sent = f"{fr_det_noun} {fr_adj} est près de {fr_n2} {fr_a2}"
        else:
            # Negation pattern
            en_s, fr_s, _ = rng.choice(subjects[2:])
            en_v_base, fr_v = rng.choice([("like", "aime"), ("buy", "achète"), ("find", "trouve")])
            en_sent = f"{en_s} does not {en_v_base} the {en_adj} {en_noun} {en_loc}"
            fr_sent = f"{fr_s} ne {fr_v} pas {fr_det_noun} {fr_adj} {fr_loc}"

        pairs_set.add((en_sent, fr_sent))

    pairs = sorted(pairs_set)
    rng.shuffle(pairs)
    return pairs
