import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dedup_verify import minhash_near_duplicates  # noqa: E402

PREFIX = "Continue the following passage naturally in the same style and language without repeating it:\n\n"


def _random_text(rng: random.Random, alphabet: str, n: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(n))


def test_distinct_texts_sharing_a_prefix_are_kept_in_any_script():
    rng = random.Random(0)
    scripts = ["abcdefghij klmnopqrstuvwxyz ", "абвгдежзийклмнопрстуфхцчшщ ", "日本語の文章を書くための例です東京大阪", "한국어문장예시입니다서울부산"]
    texts = [PREFIX + _random_text(rng, scripts[i % 4], 600) for i in range(200)]
    assert minhash_near_duplicates(texts) == set()


def test_short_distinct_questions_are_kept():
    films = ["The Godfather", "Inception", "Alien", "Jaws", "Vertigo", "Psycho", "Heat", "Up", "Rocky", "Fargo"]
    texts = [f"Can you tell me who directed the movie '{f}'?" for f in films]
    assert minhash_near_duplicates(texts, threshold=0.8) == set()


def test_near_copies_are_removed_and_first_occurrence_kept():
    rng = random.Random(1)
    base = [_random_text(rng, "abcdefghijklmnopqrstuvwxyz     ", 800) for _ in range(20)]
    copies = [b[:400] + "X" + b[401:] for b in base]  # one-character edit
    near = minhash_near_duplicates(base + copies, threshold=0.8)
    assert near == set(range(20, 40))
