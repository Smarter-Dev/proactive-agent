"""When an idle fold pays for itself (#532): prices and sizes, no model call.

A fold at the end of a quiet hour turns the history (H tokens) into a memory
note (N tokens). It costs one request that reads the history from the cache
and writes the note; it saves the next wake having to write that history into
a cache that has by then expired, which is the common case after an idle
hour. Per million tokens, Claude Opus 5.5 (smarter_dev/web/llm_pricing.py):

    input $4, output $20, cache read $0.20, 1-hour cache write $8

    fold cost (warm)  = (S + H) * read  + P * write + (N + T) * output
    fold cost (cold)  = (S + H + P) * input         + (N + T) * output
    fold saving       = (H - N) * write

S is the tools and instructions that precede the history, P the compaction
prompt (the only new block), T the thinking the model spends before the note.
A cold fold is sent with no cache breakpoints at all (``wake_shaped_summary``),
so nothing is written and nothing is read: the whole request is input.
"Warm" means a wake's own request left the history in the cache within the TTL
(idle.py prices warm only from a wake's save, never the dream's). A fold priced
warm that finds the cache gone writes the whole history at the write price,
which is dearer than the cold price, so the gate does not guess warm. The fold
pays when saving > cost. Warm, that is

    H > (write + output * (N + T) / N) / (write - read) * N
        + (read * S + write * P) / (write - read)

which is a threshold on H alone: 14,334 tokens warm and 34,919 cold, with the
sizes below. Only the history's size is looked at: the saving of later wakes
reading a shorter prefix, and of a size compaction that does not come, are left
out, so the rule errs towards keeping history. At today's sizes (6-10k real H)
the idle fold therefore rarely fires; the 24-hour age cap still folds it.

A skipped fold leaves the history verbatim; the 24-hour age cap (idle.py)
still folds it, whatever it costs. smarter-dev's bot sweep carries a copy of this
module (``smarter_dev/bot/proactive/fold_cost.py``). The warm half is the same
in both and a test in each repo pins the same table. The cold half differs on
purpose: the bot's fold sends no tools and no instructions, so it has no S to
pay for and keeps the cheaper cold price (27,541 tokens).
"""

from __future__ import annotations

# Claude Opus 5.5, dollars per million tokens.
INPUT_PRICE = 4.0
OUTPUT_PRICE = 20.0
CACHE_READ_PRICE = 0.20
CACHE_WRITE_PRICE = 8.0

# Measured on real runs of the wake-shaped fold (task #532, Opus 5.5):
# tokens in the tools and instructions ahead of the history, and the compaction
# prompt (the 780-850 tokens the fold newly writes).
# What the fold outputs is from production, not from test histories: the first
# 8 production folds (Dec 2-3 2026, the live guild) output 3,562-4,274 tokens
# (the earlier 480-766 came from synthetic 54-message histories and was 5-6
# times too low), and the one note measured was 8,793 characters, about 2,200
# tokens. The rule has to hold for the expensive fold, not the mean one, so the
# output term is the highest seen, rounded up to 4,300 (N + T), and the saving
# uses the measured note, N = 2,200: THINKING_TOKENS is what is left of the
# output, not a separate measurement. Re-measure from the ``outcome=`` log line
# (it carries the real output) when the compaction prompt changes.
# PREFIX_TOKENS: live wakes before #526 read 7,065 tokens from the cache ahead
# of the history. #526 (the member-stance section and its tools) grew that
# prefix by 1,133 tokens, measured in one pod as the same cold request, no
# history, with the pre-#526 source (6,292) and the merged source (7,425);
# 7,065 + 1,133 = 8,198. Re-measure when the system prompt or the tools change.
PREFIX_TOKENS = 8_198
PROMPT_TOKENS = 820
NOTE_TOKENS = 2_200
THINKING_TOKENS = 2_100


def fold_cost(history_tokens: int, *, warm: bool) -> float:
    """Dollars the fold request costs."""
    output = (NOTE_TOKENS + THINKING_TOKENS) * OUTPUT_PRICE
    if warm:
        return (
            (PREFIX_TOKENS + history_tokens) * CACHE_READ_PRICE
            + PROMPT_TOKENS * CACHE_WRITE_PRICE
            + output
        ) / 1_000_000
    # No breakpoints: everything the request carries is billed as input.
    return (
        (PREFIX_TOKENS + history_tokens + PROMPT_TOKENS) * INPUT_PRICE + output
    ) / 1_000_000


def fold_saving(history_tokens: int) -> float:
    """Dollars the next wake no longer writes into the cache."""
    return max(0, history_tokens - NOTE_TOKENS) * CACHE_WRITE_PRICE / 1_000_000


def fold_pays(history_tokens: int, *, warm: bool) -> bool:
    return fold_saving(history_tokens) > fold_cost(history_tokens, warm=warm)


# The gate sees an estimate (``estimated_history_tokens``: serialised bytes
# // 4), not the history's real size H, and the estimate runs HIGH: the real H
# is 0.820-0.905 of it in the nine samples below, and the reviewer of #532
# (#538) measured it up to 27% high (real / estimate = 0.787). A high estimate
# is the direction that loses money: a true H below the break-even is read as
# above it and folds. So the gate prices the estimate times this floor, the
# lowest real / estimated ratio seen, rounded down to cover the 27%.
# An estimate that ran low would only delay a fold, which costs nothing.
#   samples (real H = request input minus the same pod's prefix and prompt,
#   at the same S; no sample ran low):
#     3 cold wake-shaped folds, Opus 5.5, 54 messages: estimate 13,503 /
#       14,410 / 13,304 against real 11,617 / 13,022 / 11,272 (0.860, 0.904,
#       0.847; the same real H on the pre-#526 and the merged prompt)
#     6 wakes then folds (shape run, 10 and 30 wakes): estimate 10,887 /
#       11,929 / 10,870 / 32,344 / 31,759 / 31,461 against real 9,025 /
#       10,548 / 8,912 / 29,021 / 27,632 / 27,142 (0.829, 0.884, 0.820,
#       0.897, 0.870, 0.863)
# The forced fold at the age bound (idle.py) does not look at price at all.
ESTIMATE_RATIO_FLOOR = 0.78


def fold_pays_estimated(estimated_tokens: int, *, warm: bool) -> bool:
    """``fold_pays`` for an estimated size: the real size is taken to be the
    estimate times ``ESTIMATE_RATIO_FLOOR``, so a fold the estimate's bias
    could make a loss is skipped."""
    return fold_pays(int(estimated_tokens * ESTIMATE_RATIO_FLOOR), warm=warm)


def break_even_estimated_tokens(*, warm: bool) -> int:
    """The smallest estimate the gate folds at."""
    low, high = 0, 10_000_000
    while low < high:
        middle = (low + high) // 2
        if fold_pays_estimated(middle, warm=warm):
            high = middle
        else:
            low = middle + 1
    return low


def break_even_tokens(*, warm: bool) -> int:
    """The smallest history (tokens) a fold pays for."""
    low, high = 0, 10_000_000
    while low < high:
        middle = (low + high) // 2
        if fold_pays(middle, warm=warm):
            high = middle
        else:
            low = middle + 1
    return low
