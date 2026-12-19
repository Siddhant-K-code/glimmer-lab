# Parser plugin for vLLM 0.35 + vllm-project/vllm#75696: the stock Muse Glimmer parsers, except that Glimmer's
# `to=commentary` messages (the one-line note it writes before a tool call) are returned as content instead of being
# dropped:
#
#   vllm serve ... --tool-parser-plugin ~/lab/box/muse_glimmer_notes.py --tool-call-parser muse_glimmer_notes \
#                  --reasoning-parser muse_glimmer
#
# The reasoning-parser half is a patch applied when this file is imported, not a separately registered parser: with
# DFlash, the worker process rebuilds the config and looks the reasoning parser up by name, and only the API server
# imports parser plugins, so a new name fails to start. The tool-parser plugin is imported only by the API server, which
# is where responses are parsed; the worker uses the reasoning parser only for its marker token ids, which are stock.
#
# Where the stock parsers lose the note:
# - Non-streaming. With a tool call in the turn, the reasoning parser forwards everything but the reasoning to the
#   tool parser. MuseGlimmerToolParser narrows MuseToolParser's recipient lists to
#   _content_recipients = (None, "user") and _non_tool_recipients = ("self", "user"), so `to=commentary` is classed
#   as a tool channel, holds no <atem:invoke>, and is neither a call nor content.
# - Streaming (what Claude Code uses). The reasoning parser owns the stream until a tool channel holds ATEM, and in
#   Glimmer mode its _classify_bodies emits only `to=user` bodies as content. At the handoff it passes the tool parser
#   the text from the tool header on, scoped to the current <|start|>assistant segment, so the commentary message
#   before it never reaches the tool parser either.
#
# The chat template renders an assistant message's content next to its tool calls as `to=commentary`, so with these
# parsers the note goes back into the history where the model put it. Nothing else changes: reasoning, tool-call
# parsing, phase switching and the handoff are stock.

from vllm.reasoning.muse_glimmer_reasoning_parser import MuseGlimmerReasoningParser
from vllm.tool_parsers.abstract_tool_parser import ToolParserManager
from vllm.tool_parsers.muse_glimmer_tool_parser import MuseGlimmerToolParser

_COMMENTARY = "to=commentary<|message|>"
_USER = "to=user<|message|>"


@ToolParserManager.register_module("muse_glimmer_notes")
class MuseGlimmerNotesToolParser(MuseGlimmerToolParser):
    _content_recipients = (None, "user", "commentary")
    _non_tool_recipients = ("self", "user", "commentary")


_stock_classify_bodies = MuseGlimmerReasoningParser._classify_bodies.__func__


def _classify_bodies_with_commentary(cls, text: str) -> tuple[str, str]:
    # Classify a commentary body exactly as the stock parser classifies a `to=user` body (same terminators, same guard
    # against tool XML echoed into it). Only the returned bodies are used, so renaming the header is safe.
    return _stock_classify_bodies(cls, text.replace(_COMMENTARY, _USER))


# Only MuseGlimmerReasoningParser is patched; MuseReasoningParser (Muse Spark) already treats commentary as content.
MuseGlimmerReasoningParser._classify_bodies = classmethod(_classify_bodies_with_commentary)
