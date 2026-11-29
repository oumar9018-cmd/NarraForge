# Contributing to NARRAFORGE

Thank you for helping build **NARRAFORGE**!

## Engineering Principles
1. **Deterministic First:** Every math, physics, procedural noise, and rendering change must be bit-reproducible for a given seed and `FrameState`.
2. **Profile Before Optimizing:** Run `python benchmarks/run_benchmarks.py` before and after performance PRs and include measured `ms/frame` and `peak_rss_mb` numbers.
3. **Zero Core AI Lock-In:** The core rendering and animation engine must always operate 100% offline without Anthropic Claude or any remote service.
4. **License Hygiene:** Any new dependency must be permissive or cleanly isolated and recorded in `LICENSES_AUDIT.md`.

## Local Setup
```bash
git clone https://github.com/<your-username>/narraforge.git
cd narraforge
pip install -e .
narraforge build-native
python -m unittest discover -s tests -v
```
