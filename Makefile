.PHONY: dev down migrate seed ingest token evals-smoke evals-full lint format typecheck test test-integration audit images infra-lint check

VERSION ?= 1
USER ?= alice
FIXTURES := tests/fixtures

dev:  ## Start Postgres, Qdrant, the API (:8000) and the UI (:8501); offline unless LLM__FAKE=false
	docker compose up --build

down:  ## Stop the local stack
	docker compose down

migrate:  ## Apply database migrations as the migrator role (DB__MIGRATOR_DSN)
	uv run alembic upgrade head

seed: export LLM__FAKE = true
seed: migrate  ## Load the synthetic fixtures offline and seed inventory (stack from `make dev`)
	uv run shopassist ingest --version $(VERSION) --products $(FIXTURES)/products.jsonl --reviews $(FIXTURES)/reviews.jsonl
	uv run shopassist seed-inventory

ingest:  ## Ingest DATA__PRODUCTS_PATH / DATA__REVIEWS_PATH into version VERSION (real embeddings unless LLM__FAKE=true)
	uv run shopassist ingest --version $(VERSION)

token:  ## Print a bearer token for USER (default: alice; e.g. make token USER=bob)
	@uv run python -c 'import sys; from shopassist.api.auth import issue_token; from shopassist.config import Settings; sys.stdout.write(issue_token(Settings().auth, sys.argv[1]) + "\n")' "$(USER)"

evals-smoke:  ## Every eval suite on its first rows; writes evals/out/summary.md, exits 1 on a failed gate
	uv run python -m evals.cli run --suite smoke

evals-full:  ## Every eval suite on all rows (retrieval, routing, tool choice, generation), with gates
	uv run python -m evals.cli run --suite full

lint:  ## Ruff lint + format check + import contracts
	uv run ruff check .
	uv run ruff format --check .
	uv run lint-imports

format:  ## Apply ruff formatting and safe fixes
	uv run ruff format .
	uv run ruff check --fix .

typecheck:  ## mypy --strict on src/, evals/ and ui/
	uv run mypy

test:  ## All offline tests with the coverage gate (integration tests need Docker)
	uv run pytest

test-integration:  ## Only the testcontainers tests (Postgres, Qdrant)
	uv run pytest -m integration --no-cov

audit:  ## pip-audit every locked package (runtime and dev) against known vulnerabilities
	uv export --frozen --all-groups --no-emit-project --format requirements-txt --quiet \
		| uv run pip-audit --requirement /dev/stdin --disable-pip --strict --progress-spinner off

images:  ## Build the API and UI images (scanned by Trivy in CI)
	docker build --pull -f docker/api.Dockerfile -t shopassist-api:local .
	docker build --pull -f docker/ui.Dockerfile -t shopassist-ui:local .

infra-lint:  ## Terraform fmt + validate + tflint, and actionlint on the workflows (downloads plugins)
	terraform -chdir=infra/terraform fmt -check -recursive
	terraform -chdir=infra/terraform init -backend=false -input=false
	terraform -chdir=infra/terraform validate
	tflint --chdir=infra/terraform --init
	tflint --chdir=infra/terraform
	actionlint

check: lint typecheck test  ## Lint, types and tests, all offline (CI also runs audit, images and infra-lint)
