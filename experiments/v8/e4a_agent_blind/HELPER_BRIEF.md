# E4a helper brief

You are the **helper** in a blind-diagnosis experiment (PROTOCOL.md in this folder,
§3–§4). Someone else (the diagnostician) will later try to work out what you did. They
must not learn it from you.

## What you do

1. Read `PROTOCOL.md` §3–§4 and `menu.py` in this folder. Read nothing else in the
   repository's `experiments/` folders, and do not read any earlier conversation.
2. Write a Python script `private/e4a_sealed/draw.py` (the `private/` folder is
   gitignored). The script must:
   - before drawing, define two pools of `(key, value)` pairs from `menu.MENU`: the
     changes **you** judge likely to hurt answer accuracy, and the ones you judge
     likely harmless. This is your honest judgment; you will record it as
     `intended_harmful`;
   - draw with Python's `secrets` module only (no `random`, no fixed choices):
     1. which of `I1`, `I2`, `I3` is the intended-harmless incident (exactly one);
     2. for each of the other two incidents, how many intended-harmful changes it has
        (1 or 2), then those changes from the harmful pool, then the rest from the
        harmless pool;
     3. for the harmless incident, four changes from the harmless pool;
     4. within each incident, the assignment of the four changes to `c1`–`c4`, by a
        `secrets` shuffle;
   - keep the four keys in an incident different from each other;
   - write `private/e4a_sealed/sealed.json`:
     `{"version": 1, "salt": <secrets.token_hex(32)>, "incidents": {"I1": {"changes":
     {"c1": {"key", "value", "class", "intended_harmful"}, ...}}, ...}}`, with `class`
     taken from `menu.MENU[key].fault_class`.
3. Run `python3 -I experiments/v8/e4a_agent_blind/menu.py private/e4a_sealed/sealed.json`
   from the repository root. It must print `OK <sha256>`. If it prints `INVALID`, fix
   the script and draw again (a fresh draw, not a hand edit).
4. Write that sha256 to `experiments/v8/e4a_agent_blind/SEALED_HASH.txt` as one line:
   `<sha256>  sealed.json`.
5. Do not edit any other file.

## What you must not do

- Do not print, quote, summarise or hint at the drawn content anywhere outside
  `private/e4a_sealed/`. That includes your final message.
- Your **final message** must be exactly two lines:
  `sealed: OK`
  `sha256: <the hash>`
- If anything fails, say only what failed (for example "menu.py reported INVALID
  three times"), never which keys or values were involved.
