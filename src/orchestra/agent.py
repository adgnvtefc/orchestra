"""The agent loop: call the model, run any tool calls, feed results back, repeat.

With Claude (a model named "claude:<model>") the loop is one step long: Claude calls its tools
during the model call instead of handing them back (providers/claude_cli.py), and each one is
run and recorded from there by the same _run_tool. Its reply has no tool calls left, so it is
the answer.
"""

import time
from functools import partial

from orchestra import compaction, records
from orchestra.calls import chat
from orchestra.session import Session
from orchestra.tools import Toolset
from orchestra.tracer import Tracer


# Reply.message leaves the model's reasoning out of the conversation (a cache optimization).
# Anthropic's native API requires thinking blocks to be sent back: revisit with a second provider.
def run_agent(task: str, session: Session, config: dict, toolset: Toolset, tracer: Tracer) -> str:
    """Run one turn: add `task` to the session, loop until the model answers without
    calling a tool, or max_steps runs out.

    `session` owns the conversation: earlier turns are already in it (its system prompt
    is message 0), and everything this turn adds goes through session.append(), which
    also saves it. `config` comes from config.load_agent_config; `toolset` holds only
    the tools this agent's config lists; `tracer` records the turn. The agent is handed
    everything it needs and never goes looking for settings itself. (Reaching the model
    is chat()'s business, and the provider's: the loop never sees a client.)

    Return the model's final text answer ("" if it was cut off: the turn's outcome is then
    "cut_off"). Nothing is printed here: everything that
    happens is reported to the tracer, and interfaces show it by listening to that.
    """
    # The agent file's optional `max_tokens` caps each model call: a model that thinks without end is
    # stopped there, and the turn ends as "cut_off" instead of running for minutes.
    max_steps = config["max_steps"]
    tools = toolset.schemas()  # same list every turn, which keeps the prompt cache hitting

    # turn_start now. turn_end comes from tracer.finish() below, or, if this function
    # raises, from the `with Tracer(...)` block of whoever created the tracer.
    tracer.start(task, config, approver=toolset.policy.name, sandbox=toolset.context.sandbox.name)

    # The conversation IS the agent's memory. Every turn we send all of it: the system
    # prompt, every earlier turn, and now this task. Once it has grown past half the model's
    # window, compaction.view() sends a shorter form in its place (compaction.py has the rule).
    session.append({"role": "user", "content": task})

    for step in range(1, max_steps + 1):
        # One model call, made and recorded by chat(): the full request and response go to
        # the session's app's log. The trace only notes which record it was.
        # run_tool and web matter to Claude only: it runs its tools during this call (_run_during),
        # and `web` (the agent file's `web: true`) says whether it may also search the web itself.
        reply = chat(app=session.app, model=config["model"], messages=compaction.view(session),
                     temperature=config["temperature"], max_tokens=config.get("max_tokens"), tools=tools,
                     session=session.id, symphony=session.symphony,
                     ephemeral=session.ephemeral,
                     run_tool=partial(_run_during, toolset, session, tracer, step), web=config.get("web"))
        tracer.model_call(step, reply)

        # Append the assistant turn, tool_calls and their ids included, so the tool results
        # we add next have something to point back to. (Reply.message leaves reasoning out.)
        # With Claude, the tools already ran: reply.messages holds those calls and results too,
        # and then the answer, so the next turn shows it what it read.
        # Cut off by max_tokens with no tool asked for: what came back can be the model's unfinished
        # thinking (docs/for-apps.md). It's never handed on as the answer, and never becomes part
        # of the conversation; the record of the call still holds it.
        if reply.finish_reason == "length" and not reply.tool_calls:
            tracer.finish("cut_off")
            return ""
        for message in reply.messages:
            session.append(message)

        # the model needs to make tool calls for there to be indicated a final response
        if not reply.tool_calls:
            answer = reply.content or ""
            _compact_if_long(session, config, reply, tracer, step)
            tracer.finish("answered")
            return answer

        # The model may request several tools in one turn; each needs exactly one reply.
        for call in reply.tool_calls:
            result, record_id = _run_tool(toolset, call, session, parent=reply.id)
            tracer.tool_run(step, record_id, call, result)
            # give tool full context id
            session.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        _compact_if_long(session, config, reply, tracer, step)

    answer = f"Stopped after {max_steps} steps without a final answer."
    tracer.finish("max_steps")
    return answer


def _compact_if_long(session: Session, config: dict, reply, tracer: Tracer, step: int) -> None:
    """After a step's messages are in the session: if that model call used more than half its
    model's window, compact the session, so the next call is sent the shorter form. A compaction
    that fails never costs the turn its answer: the trace says so, and the next call tries again."""
    try:
        did = compaction.after_call(session, config["model"], reply.usage["prompt"] + reply.usage["completion"])
    except Exception as error:  # the summary call failed, or the provider couldn't be asked for the window
        did = {"failed": f"{type(error).__name__}: {error}"}
    if did:
        tracer.compaction(step, did)


def _run_during(toolset: Toolset, session: Session, tracer: Tracer, step: int, call: dict, parent: str | None) -> str:  # noqa: PLR0913 (what one tool run is recorded with)
    """Run a tool the model called in the middle of its model call, and report it to the tracer.
    Only Claude does this: chat() calls this for each tool it wants, with the model call's record
    id as `parent`, while the loop above is still waiting for that call's reply. So in the trace
    these tool runs come before the model call they belong to. Returns the result, for the model.
    """
    result, record_id = _run_tool(toolset, call, session, parent=parent)
    tracer.tool_run(step, record_id, call, result)
    return result


def _run_tool(toolset: Toolset, call: dict, session: Session, parent: str | None) -> tuple[str, str]:
    """Run one tool call and record it. Returns (result, the record's id).

    The tool record holds what only running it produced: who approved it, the result, and
    how long it took. Its name and arguments are in the model call that asked for it
    (`parent`), found by `tool_call_id`, so they aren't copied here.
    """
    record = records.start("tool", app=session.app, session=session.id, parent=parent, symphony=session.symphony)
    started = time.monotonic()
    # executes the tool; the toolset refuses tools this agent wasn't given (never raises)
    run = toolset.execute(call["function"]["name"], call["function"]["arguments"])
    record.update(seconds=_since(started), tool_call_id=call["id"], approval=run.approval, result=run.result)
    if not session.ephemeral:  # an ephemeral session's tool runs are no more recorded than its model calls
        records.save(record)
    return run.result, record["id"]


def _since(started: float) -> float:
    """Seconds since `started` (a time.monotonic() value), rounded for readable traces."""
    return round(time.monotonic() - started, 3)
