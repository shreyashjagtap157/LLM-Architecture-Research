"""Gate 1 reproducibility harness for the Aegis-LLM programme.

Before any architecture work, this package has to answer one question: can a CI
runner train a small language model and reproduce the same loss curve twice from
the same seed? Design constraints, in order: deterministic, cheap on a 2-vCPU
runner, and honest about what a green run does and does not prove.
"""

__version__ = "0.1.0"
