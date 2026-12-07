.PHONY: setup check-setup format check types test test-one verify ci pr

# One-time setup after cloning: install uv (if needed) and register the committed git hooks.
setup:
	@if ! command -v uv >/dev/null 2>&1; then \
		echo "❌ 'uv' is not installed. Install: https://docs.astral.sh/uv/getting-started/installation/"; \
		exit 1; \
	fi
	git config core.hooksPath .githooks
	@echo "✅ Git hooks configured (.githooks/pre-commit active)"

# Verify that one-time setup has been completed (hooks configured + uv present).
check-setup:
	@if ! command -v uv >/dev/null 2>&1; then \
		echo "❌ 'uv' is not installed. Run: make setup"; \
		exit 1; \
	fi
	@if [ "$$(git config core.hooksPath)" != ".githooks" ]; then \
		echo "❌ Git hooks not configured. Run: make setup"; \
		exit 1; \
	fi
	@echo "✅ Development setup OK (uv present, hooks configured)"

# Auto-format all Python source files.
format:
	uv run ruff format claude_discord/ claude_teams/ tests/

# Lint check (no auto-fix) — same as CI.
check:
	uv run ruff format --check claude_discord/ claude_teams/ tests/
	uv run ruff check claude_discord/ claude_teams/ tests/

# Type check — CI runs this too, and a clean ruff run does not imply it.
types:
	uv run pyright claude_discord/

# Run the full test suite in parallel (~1 minute instead of ~4).
test:
	uv run pytest tests/ -q -n auto

# Run one file, or one test: make test-one f=tests/test_folder_search.py
#                            make test-one f="tests/test_x.py::test_y"
test-one:
	uv run pytest $(f) -q

# The one command to run before committing: format, lint, types, tests.
verify: check types test

# Full CI simulation: format check + lint + types + tests.
ci: verify

# Push current branch and open a PR (used after local dev testing is done).
pr:
	@BRANCH=$$(git rev-parse --abbrev-ref HEAD); \
	git push -u origin "$$BRANCH"; \
	gh pr create --fill --web