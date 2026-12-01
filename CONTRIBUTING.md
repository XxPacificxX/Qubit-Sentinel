# Contributing

Create an isolated virtual environment and run these checks from the repository root.

~~~bash
python -m pip install -e ".[qec,noise,stim,benchmark,dev]"
python -m pytest --cov=qailab --cov-report=term-missing
python -m ruff check .
python -m mypy src/qailab
python -m build
python -m pre_commit install
~~~

Use synthetic fixtures for scanner tests, seeded simulation for research tests, and fake clients for provider integration tests. Document benchmark settings, environment, and limitations. Keep data, reports with source references, and checkpoints out of commits. When updating a workflow, verify runner and dependency support for the matrix platforms.
