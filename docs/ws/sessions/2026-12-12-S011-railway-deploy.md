# S011 (2026-12-12): Railway deploy of the demo

## Done
- Demo live at https://robust-har-production.up.railway.app; link and cold-start note in README and report.
- `app/Dockerfile.railway`; `space` task copies it; Space front-matter: Gradio 6.33.0, Python 3.12.
- Local check under a 512 MB cap: peak about 186 MiB.

## Decisions
- ADR-010 amended: Railway instead of Hugging Face (paid plan required there).

## Open items
- `infer.py` rejects a CSV without a header line (predicts 0 and warns); accept headerless files.
- From one machine, the domain's edge IP dropped about half of TCP connections; check the link from another network.
- Wake-up time of the sleeping service not measured.

## Next
- Headerless CSV support (separate PR).
