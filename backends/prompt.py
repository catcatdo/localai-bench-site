"""A fixed raw-text workload shared by all protocol 5 runtimes."""
from hashlib import sha256

RECIPE = "river-station-v1"
WORDS = ("the river runs through a green valley where people work and live "
         "the sun rises over the water and a small boat leaves the shore").split()
ENDING = ("\n\nWrite a detailed chapter of a novel about a surveyor discovering an abandoned "
          "railway station beside this river. Describe the rooms, the weather and what the surveyor "
          "finds in an old notebook. Continue for at least a thousand words.\n\nChapter One\n\n")


def text(count):
    return "".join(" " + WORDS[i % len(WORDS)] for i in range(count)) + ENDING


def fixed_prompt(target, count_tokens, word_count=None):
    """Once a reference exists, require both its bytes and the observed token count."""
    count = max(0, target - 60) if word_count is None else word_count
    for _ in range(10):
        passage = text(count)
        observed = count_tokens(passage)
        if observed == target:
            return passage, count
        if word_count is not None:
            raise ValueError(f"Fixed prompt tokenized to {observed} tokens, expected {target}")
        count = max(0, count + target - observed)
    raise ValueError(f"Could not construct a {target}-token prompt")


def evidence(passage, count):
    return {"prompt_word_count": count, "prompt_sha256": sha256(passage.encode()).hexdigest()}
