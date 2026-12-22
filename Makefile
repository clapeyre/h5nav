# Makefile for h5nav (Rust + maturin)

build:
	cargo build --release

wheel:
	maturin build --release --out dist

develop:
	maturin develop

test:
	cargo test
	uv run --with pytest --with numpy --with h5py pytest tests

lint:
	cargo fmt --check
	cargo clippy --all-targets -- -D warnings

clean:
	rm -rf target dist build *.egg-info .pytest_cache

.PHONY: build wheel develop test lint clean
