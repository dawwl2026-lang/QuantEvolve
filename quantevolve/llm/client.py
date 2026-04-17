"""LLM client — calls Claude via the `claude` CLI (Max Pro subscription).

No API key needed. Uses `claude -p --output-format json` for non-interactive
single-shot calls, piping the prompt via stdin to avoid shell escaping issues.
"""

import json
import re
import subprocess
import tempfile
from typing import Dict, List, Optional

from loguru import logger

from quantevolve.config import LLMConfig


class LLMClient:
    """Calls Claude through the Claude Code CLI."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self._call_count = 0

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[str] = None,
    ) -> str:
        """Send a prompt to Claude CLI and return the response text.

        Messages are flattened: system messages become --system-prompt,
        all user/assistant messages are concatenated as the prompt.
        """
        system_parts = []
        prompt_parts = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                system_parts.append(content)
            elif role == "user":
                prompt_parts.append(content)
            elif role == "assistant":
                prompt_parts.append(f"[Previous assistant response]:\n{content}")

        system_prompt = "\n\n".join(system_parts) if system_parts else None

        if response_format == "json":
            json_instruction = "\n\nIMPORTANT: Respond with a valid JSON object only. No markdown fences, no explanation outside the JSON."
            if system_prompt:
                system_prompt += json_instruction
            else:
                system_prompt = json_instruction.strip()

        user_prompt = "\n\n".join(prompt_parts)

        return self._call_claude(user_prompt, system_prompt)

    def chat_json(self, messages: List[Dict[str, str]], **kwargs) -> Dict:
        """Chat and parse response as JSON."""
        text = self.chat(messages, response_format="json", **kwargs)
        return _extract_json(text)

    def generate_with_system(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
        """Convenience: system + user message."""
        return self.chat([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ], **kwargs)

    def generate_json_with_system(self, system_prompt: str, user_prompt: str, **kwargs) -> Dict:
        """Convenience: system + user message, parsed as JSON."""
        return self.chat_json([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ], **kwargs)

    def _call_claude(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Execute a single claude CLI call with retry logic.

        Robust I/O strategy (V4 fix):
          - User prompt is sent via stdin to avoid ARG_MAX limits and quoting issues
          - System prompt goes through --system-prompt-file (also avoids ARG_MAX)
          - --bare mode skips auto-memory/CLAUDE.md discovery (which can crash with rc=1
            when LLM context grows large during long evolution runs)
        """
        import os as _os
        self._call_count += 1
        call_id = self._call_count

        # NOTE: Cannot use --bare because it disables OAuth (Max Pro subscription
        # auth). Must rely on stdin/file passing to avoid ARG_MAX issues.
        cmd = [
            self.config.claude_cli,
            "-p",
            "--output-format", "json",
            "--model", self.config.model,
            "--no-session-persistence",
        ]

        sys_prompt_file = None
        try:
            if system_prompt:
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".sys.txt", delete=False, encoding="utf-8",
                ) as f:
                    f.write(system_prompt)
                    sys_prompt_file = f.name
                cmd.extend(["--system-prompt-file", sys_prompt_file])

            logger.debug(
                f"[LLM #{call_id}] Calling claude ({self.config.model}), "
                f"prompt={len(prompt)} chars, "
                f"system={len(system_prompt) if system_prompt else 0} chars"
            )

            max_retries = 5  # Increased from 3 to handle Claude API hiccups
            last_error = None

            for attempt in range(max_retries):
                try:
                    proc = subprocess.run(
                        cmd,
                        input=prompt,  # User prompt via stdin
                        capture_output=True,
                        text=True,
                        timeout=self.config.timeout,
                    )
                except subprocess.TimeoutExpired:
                    last_error = f"Timeout after {self.config.timeout}s"
                    if attempt < max_retries - 1:
                        logger.warning(
                            f"[LLM #{call_id}] Timeout, retry {attempt+2}/{max_retries}"
                        )
                        import time as _t; _t.sleep((attempt + 1) * 10)
                        continue
                    raise

                if proc.returncode != 0:
                    stderr_tail = proc.stderr.strip()[-300:] if proc.stderr else ""
                    last_error = stderr_tail or f"rc={proc.returncode}"
                    if attempt < max_retries - 1:
                        # Exponential backoff: 15, 30, 60, 120s
                        wait = 15 * (2 ** attempt)
                        logger.warning(
                            f"[LLM #{call_id}] Attempt {attempt+1}/{max_retries} failed "
                            f"(rc={proc.returncode}): {last_error[:200]}, retry in {wait}s"
                        )
                        import time as _t; _t.sleep(wait)
                        continue
                    raise RuntimeError(
                        f"claude CLI failed after {max_retries} attempts: {last_error}"
                    )

                # Try to parse JSON output
                try:
                    output = json.loads(proc.stdout)
                except json.JSONDecodeError:
                    logger.warning(f"[LLM #{call_id}] Non-JSON CLI output")
                    return proc.stdout.strip()

                if output.get("is_error"):
                    error_msg = output.get("result", "Unknown error")
                    if attempt < max_retries - 1:
                        import time as _t; _t.sleep((attempt + 1) * 10)
                        continue
                    raise RuntimeError(f"Claude error: {error_msg}")

                response_text = output.get("result", "")
                cost = output.get("total_cost_usd", 0)
                duration = output.get("duration_ms", 0) / 1000
                logger.debug(
                    f"[LLM #{call_id}] Done in {duration:.1f}s, "
                    f"cost=${cost:.4f}, {len(response_text)} chars"
                )
                return response_text

            raise RuntimeError(f"LLM failed after {max_retries} retries: {last_error}")

        finally:
            if sys_prompt_file:
                try:
                    _os.unlink(sys_prompt_file)
                except OSError:
                    pass


def _extract_json(text: str) -> Dict:
    """Extract JSON from text that may contain markdown fences or extra text."""
    text = text.strip()

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting from code fence (greedy to catch full block)
    json_match = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Find the outermost balanced { ... } block
    start = text.find("{")
    if start >= 0:
        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(text)):
            c = text[i]
            if escape:
                escape = False
                continue
            if c == "\\":
                escape = True
                continue
            if c == '"' and not escape:
                in_string = not in_string
                continue
            if in_string:
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i+1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break

    # Last resort: try to fix common issues (truncated strings, etc.)
    # Find { and try progressively shorter substrings
    if start >= 0:
        raw = text[start:]
        # Try to fix unclosed strings by appending }
        for suffix in ['"}', '"]}', '"}]}', '"}}', '""}}', '"}}}']:
            try:
                return json.loads(raw + suffix)
            except json.JSONDecodeError:
                continue

        # Aggressive truncation recovery: walk back to last complete key-value pair
        # and try to close the JSON. Useful for very long diagnostic outputs.
        for cutoff in range(len(raw) - 1, max(0, len(raw) - 5000), -1):
            if raw[cutoff] in (",", "}", '"'):
                # Try ending JSON cleanly here
                for end_suffix in ["}", '"}', '"}}']:
                    candidate = raw[:cutoff].rstrip(",").rstrip() + end_suffix
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        continue

    raise ValueError(f"Could not extract JSON from response:\n{text[:500]}")
