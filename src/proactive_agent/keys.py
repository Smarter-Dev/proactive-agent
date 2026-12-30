"""Redis key construction shared by worker queue and history components."""

from __future__ import annotations

KEY_PREFIX = "proactive:v1"
READY_GUILDS_KEY = f"{KEY_PREFIX}:guilds-with-wakes"
READY_STREAM_KEY = f"{KEY_PREFIX}:ready"
# A forum post's notifications (#248) travel on keys of their own, which a
# worker from before forum support never reads, so it cannot take a post's
# wake and drop it.
FORUM_READY_STREAM_KEY = f"{KEY_PREFIX}:forum-ready"
DEAD_LETTER_STREAM_KEY = f"{KEY_PREFIX}:dead-letter"
LEGACY_HISTORY_PREFIX = "proactive:guild-history"
# Sorted set guild_id -> epoch seconds of the guild's last history write; the
# idle sweep's candidate index. Each guild's own history-meta hash is the
# authority, written in the same script as the history.
HISTORY_IDLE_INDEX_KEY = f"{KEY_PREFIX}:history-idle"
# Guild id -> epoch seconds the oldest verbatim message entered its history,
# worked out from the stored messages' own timestamps (a history with nothing
# verbatim, only its memory note, has no member). See history.oldest_verbatim_at.
HISTORY_AGE_INDEX_KEY = f"{KEY_PREFIX}:history-age"


def guild_tag(guild_id: str) -> str:
    # Up to 22 digits, as the privacy purge contract allows for snowflakes.
    if not guild_id.isdigit() or len(guild_id) > 22:
        raise ValueError("guild_id must be a Discord snowflake")
    return f"{{guild:{guild_id}}}"


def wake_stream_key(guild_id: str) -> str:
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:wake"


def pending_key(guild_id: str) -> str:
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:pending"


def pending_dropped_key(guild_id: str) -> str:
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:pending-dropped"


def forum_wake_stream_key(guild_id: str) -> str:
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:forum-wake"


def forum_pending_key(guild_id: str) -> str:
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:forum-pending"


def forum_pending_dropped_key(guild_id: str) -> str:
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:forum-pending-dropped"


def ownership_key(guild_id: str) -> str:
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:owner"


def batch_key(guild_id: str, wake_id: str) -> str:
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:batch:{wake_id}"


def batch_dropped_key(guild_id: str, wake_id: str) -> str:
    return f"{batch_key(guild_id, wake_id)}:dropped"


def lease_key(guild_id: str) -> str:
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:lease"


def checkpoint_key(guild_id: str, wake_id: str) -> str:
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:checkpoint:{wake_id}"


def attempts_key(guild_id: str, wake_id: str) -> str:
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:attempts:{wake_id}"


def failure_notice_key(guild_id: str) -> str:
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:failure-notice"


def history_key(guild_id: str) -> str:
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:history"


def history_meta_key(guild_id: str) -> str:
    """Hash beside the v1 history: ``written_at`` (epoch seconds of the last
    history write) and ``fresh`` ("1" while the history is exactly a wake
    compaction's output, note + kept tail)."""
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:history-meta"


def cleared_names_key(guild_id: str) -> str:
    """Hash of what the guild's saved channel names were cleared by
    (cleared_names)."""
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:cleared-names"


def legacy_history_key(guild_id: str) -> str:
    return f"{LEGACY_HISTORY_PREFIX}:{guild_id}"


def control_stream_key() -> str:
    return f"{KEY_PREFIX}:control"


def purge_epoch_key(guild_id: str) -> str:
    """Bumped after every privacy purge of the guild's history.

    Runtimes reload history when it moves, and its existence alone forbids
    restoring the pre-split legacy history key for the guild.
    """
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:purge-epoch"


def privacy_lock_key(guild_id: str) -> str:
    """Purge fence for a guild the external worker does not own."""
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:privacy-lock"


PRIVACY_PURGE_STREAM_KEY = "privacy:v1:purge"


def privacy_enforcing_key(component: str) -> str:
    """Set after each blocked-users fetch; tells the purge job we enforce it."""
    return f"privacy:v1:enforcing:{component}"


def history_invalid_key(guild_id: str) -> str:
    """Tombstone: the v1 history key must not be read (Postgres is newer).

    Set when a purge rewrote Postgres but could neither write nor delete the
    v1 key; cleared by the next successful v1 write.
    """
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:history-invalid"


def batch_key_pattern(guild_id: str) -> str:
    """SCAN pattern for the guild's claimed-batch lists (and their counters)."""
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:batch:*"


def privacy_enforcing_replica_key(component: str, replica_id: str) -> str:
    """One replica's own enforcing report; the component key is their minimum."""
    return f"{privacy_enforcing_key(component)}:{replica_id}"


def privacy_enforcing_replicas_key(component: str) -> str:
    """Set of live replica keys (outside the replica key pattern)."""
    return f"privacy:v1:enforcing-replicas:{component}"


def purge_done_key(component: str, run_id: str) -> str:
    """Hash guild_id -> outcome JSON of guilds finished in this purge run.

    Keyed by run: only a redelivery of the same run replays it; a new run
    of the same request inspects every guild again.
    """
    return f"privacy:v1:purge-done:{component}:{run_id}"


def purge_deliveries_key(run_id: str) -> str:
    return f"privacy:v1:purge-deliveries:{run_id}"


def privacy_consumer_key(component: str, replica_id: str) -> str:
    """Set (EX 180) by a live purge consumer on every loop iteration."""
    return f"privacy:v1:consumer:{component}:{replica_id}"


def tombstone_cleared_key(run_id: str) -> str:
    """Hash guild_id -> how the tombstone left by this run was cleared."""
    return f"privacy:v1:tombstone-cleared:{run_id}"


# Set, with a short expiry, by every worker that runs a whole forum's posts as
# channels of their own (#248). The bot routes a forum post's messages here
# only while it is set, so a worker without forum support (an older one, or a
# rollback) never gets them.
FORUM_POSTS_CAPABILITY_KEY = f"{KEY_PREFIX}:capability:forum-posts"
# Set by a worker that also runs the threads of an ordinary text or
# announcement channel as channels of their own (#529); the bot holds those
# threads off until one is up, since a worker with only the forum key would
# take them for channels it does not watch and drop them.
CHANNEL_THREADS_CAPABILITY_KEY = f"{KEY_PREFIX}:capability:channel-threads"


def dream_attempts_key(guild_id: str, cutoff: str) -> str:
    """How many times this night's dream was tried for a guild."""
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:dream-attempts:{cutoff}"


def dream_cooldown_key(guild_id: str) -> str:
    """Set after a failed attempt so the next tick leaves the guild alone."""
    return f"{KEY_PREFIX}:{guild_tag(guild_id)}:dream-cooldown"
