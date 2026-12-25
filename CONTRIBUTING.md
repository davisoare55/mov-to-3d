# Contributing

Bug reports, footage-free examples, translations and pull requests are welcome.

## Set up and check

```bash
scripts/setup.sh
uv run pytest
uv run ruff check src scripts tests examples
app/build.sh        # when you change the Mac app
```

The tests need no models and no real footage. The Blender test is skipped when Blender is not installed.

## Pull requests

1. Keep one subject per pull request and add a test that fails without your change.
2. If you change the solver, run the demo and give the output of `examples/check_accuracy.py` before and after.
3. Never raise a precision number without a measurement. A frame that was not measured must say so.
4. **Never add private footage, faces, client names or model files.** Use synthetic clips.
5. Copied code follows the rule in [THIRD_PARTY.md](THIRD_PARTY.md).

By contributing you agree to license your work under GPL-3.0-or-later.

## Good first contributions

- An English interface for the Mac app (`app/Studio.swift`) and the Blender panel.
- More synthetic clips with a known answer.
- Better distance for moving objects.

Part of the code and its comments is in Portuguese. New code can be in English.
