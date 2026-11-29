"""Run after installing the distribution, from any working directory."""
from geolip.prime_lens.benchmark import run_one

if __name__ == "__main__":
    summary, _ = run_one("quadratic", 7, "lens", 1.0)
    print(summary)