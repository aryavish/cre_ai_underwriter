"""Three auditors debate the report on a shared board.

The financial, market, and investment auditors post in that order.
Each opening post may address any part of the report. Each comment
turn answers the other agents' posts. The host writes the board
before the next agent is called. The senior revision reads the
three audit files, taken from each agent's last post, and the
consensus section of the board.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from pydantic_ai import Agent, NativeOutput

import config
from src.llm_client import run_agent
from src.schemas import CommentTurn, OpeningTurn

logger = logging.getLogger(__name__)

# Role name is the audit-file suffix. The path is that role's prompt.
REVIEWERS: tuple[tuple[str, Path], ...] = (
    ("financial", config.PROMPT_AGENT_REVIEW_FINANCIAL),
    ("market", config.PROMPT_AGENT_REVIEW_MARKET),
    ("investment", config.PROMPT_AGENT_REVIEW_INVESTMENT),
)
_TURNS = ("opening", "comment")

opening_agent: Agent[None, OpeningTurn] = Agent(
    None,
    output_type=NativeOutput(OpeningTurn),
    defer_model_check=True,
    name="audit-opening",
)
comment_agent: Agent[None, CommentTurn] = Agent(
    None,
    output_type=NativeOutput(CommentTurn),
    defer_model_check=True,
    name="audit-comment",
)


def _post_key(agent: str, posts: list[dict]) -> str:
    """Return the next key for this agent, such as financial_1."""
    count = sum(1 for post in posts if post["agent"] == agent)
    return f"{agent}_{count + 1}"


def _board_block(posts: list[dict]) -> str:
    """Return the board text appended to an auditor prompt."""
    body = json.dumps({"posts": posts}, indent=2)
    return f"AUDIT BOARD\n{body}\n"


def review_prompt(
    role_path: Path,
    report: str,
    data_prompt: str = "",
    om_prompt: str = "",
    posts: list[dict] | None = None,
    comment: bool = False,
) -> str:
    """Join the instructions, one role, the sources, the board, and the report.

    Empty source blocks are omitted. A comment turn uses the debate
    instructions. An opening turn uses the shared instructions.

    Args:
        role_path: Role prompt appended after the shared instructions.
        report: Finished underwriting report.
        data_prompt: CSV blocks. Empty on the memorandum path.
        om_prompt: Memorandum markdown block. Empty on the memorandum path.
        posts: Board posts already written. None sends an empty board.
        comment: When true, this is a comment turn.

    Returns:
        The full text for one auditor call.
    """
    instructions = (
        config.PROMPT_AGENT_REVIEW_DEBATE
        if comment
        else config.PROMPT_AGENT_REVIEW_COMMON
    )
    parts = [
        config.load_prompt(instructions).rstrip(),
        config.load_prompt(role_path).rstrip(),
    ]
    if data_prompt.strip():
        parts.append(data_prompt.strip())
    if om_prompt.strip():
        parts.append(om_prompt.strip())
    parts.append(_board_block([] if posts is None else posts).rstrip())
    parts.append(f"PRELIMINARY UNDERWRITING REPORT\n{report.strip()}")
    return "\n\n".join(parts) + "\n"


def _write_board(path: Path, board: dict) -> None:
    """Write the current board."""
    path.write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")
    return None


def _consensus(posts: list[dict]) -> dict:
    """Accept a claim when at least two latest stances match.

    The author of an opening claim is treated as agreeing with it.
    A comment applies its stance to every opinion on the post it
    answers. The later comment from the same agent replaces the
    earlier one.

    Args:
        posts: Board posts in turn order.

    Returns:
        ``accepted`` and ``disputed`` claims, each with the latest
        stance from each agent who took one.
    """
    comments: dict[str, list[tuple[str, str]]] = {}
    for post in posts:
        if post["turn"] != "comment":
            continue
        for comment in post["comments"]:
            comments.setdefault(comment["reply_to"], []).append(
                (post["agent"], comment["stance"])
            )
    accepted: list[dict] = []
    disputed: list[dict] = []
    for post in posts:
        if post["turn"] != "opening":
            continue
        for opinion in post["opinions"]:
            stances = {post["agent"]: "agree"}
            for agent, stance in comments.get(post["key"], []):
                stances[agent] = stance
            counts: dict[str, int] = {}
            for stance in stances.values():
                counts[stance] = counts.get(stance, 0) + 1
            top = max(counts, key=counts.get)
            record = {
                "section": opinion["section"],
                "claim": opinion["claim"],
                "stances": stances,
            }
            if counts[top] >= 2:
                record["stance"] = top
                accepted.append(record)
            else:
                disputed.append(record)
    return {"accepted": accepted, "disputed": disputed}


def _write_audits(output_dir: Path, posts: list[dict]) -> None:
    """Write each agent's last audit for the senior revision."""
    last: dict[str, dict] = {}
    for post in posts:
        last[post["agent"]] = post["audit"]
    for agent, _role_path in REVIEWERS:
        path = output_dir / f"audit_agent_{agent}_anal.txt"
        text = json.dumps(last[agent], indent=2) + "\n"
        path.write_text(text, encoding="utf-8")
        logger.info("Wrote %s audit to %s", agent, path.name)
    return None


def run_agent_reviews(
    report: str,
    token_usage: dict,
    output_dir: Path,
    data_prompt: str = "",
    om_prompt: str = "",
) -> None:
    """Run the opening posts and the comment turns in order.

    The order is financial, market, then investment. The board is
    written after each post. A failed call fails this function after
    the normal retries.

    Args:
        report: Finished underwriting report.
        token_usage: Mutable token ledger shared by the calls.
        output_dir: Run folder for the board and the three audit files.
        data_prompt: Extracted-table block. Empty for the full-PDF path.
        om_prompt: Memorandum block. Empty for the full-PDF path.
    """
    posts: list[dict] = []
    board_path = output_dir / config.AUDIT_BOARD_NAME
    for turn in _TURNS:
        comment = turn == "comment"
        agent = comment_agent if comment else opening_agent
        for role, role_path in REVIEWERS:
            prompt = review_prompt(
                role_path,
                report,
                data_prompt,
                om_prompt,
                posts,
                comment,
            )
            label = f"agent {role}" + (" comment" if comment else "")
            result = run_agent(agent, prompt, token_usage, label)
            payload = result.output
            post = {
                "key": _post_key(role, posts),
                "turn": turn,
                "agent": role,
                "opinions": [
                    item.model_dump() for item in payload.opinions
                ] if not comment else [],
                "comments": [
                    item.model_dump() for item in payload.comments
                ] if comment else [],
                "audit": payload.audit.model_dump(),
            }
            posts.append(post)
            _write_board(
                board_path,
                {
                    "posts": posts,
                    "consensus": {"accepted": [], "disputed": []},
                },
            )
            logger.info("Audit board %s post by %s", turn, role)
    consensus = _consensus(posts)
    _write_board(board_path, {"posts": posts, "consensus": consensus})
    logger.info(
        "Audit board consensus accepted %s disputed %s",
        len(consensus["accepted"]),
        len(consensus["disputed"]),
    )
    _write_audits(output_dir, posts)
    return None
