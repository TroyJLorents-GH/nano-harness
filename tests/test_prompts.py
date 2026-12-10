import re

from nano.prompts import SYSTEM_PROMPT, count_tokens_approx


def test_system_prompt_detaches_servers_into_their_own_session():
    # The timeout path kills the shell's whole process group; a server the
    # task asked for must not be collateral of a later hung command.
    assert "setsid" in SYSTEM_PROMPT


def test_system_prompt_explains_the_elapsed_stamp():
    # The stamp on tool results is useless unless the model is told what it
    # is and that the budget is finite.
    assert "[elapsed" in SYSTEM_PROMPT
    assert "budget" in SYSTEM_PROMPT


def test_system_prompt_under_1000_tokens():
    assert count_tokens_approx(SYSTEM_PROMPT) < 1000, (
        f"system prompt = ~{count_tokens_approx(SYSTEM_PROMPT)} tokens, "
        f"hard cap is 1000 (spec §3.5)"
    )


def test_system_prompt_mentions_three_tools():
    s = SYSTEM_PROMPT.lower()
    assert "bash" in s
    assert "read_file" in s
    assert "edit_file" in s


def test_system_prompt_no_filler_phrases():
    forbidden = ["you are an expert", "i'd be happy", "as an ai"]
    s = SYSTEM_PROMPT.lower()
    for phrase in forbidden:
        assert phrase not in s, f"filler phrase present: {phrase!r}"


def test_system_prompt_forbids_tool_calls_as_scratchpad():
    # Measured: after a "do not narrate" rule landed, a reasoning-heavy task
    # moved its thinking into `echo "..."` / `cat > /tmp/notes.txt` bash calls
    # (23 of 71 calls in one trial), each a full round trip, and that trial
    # was force-zeroed 10s over its budget. Reasoning belongs in message text.
    s = SYSTEM_PROMPT.lower()
    assert "echo" in s and "think" in s
