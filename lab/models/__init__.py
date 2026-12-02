"""Model implementations for the laboratory.

Each model is a self-contained torch.nn.Module with property tests covering
causality, parameter matching against controls, state reset and determinism.
Models are dataset-independent: they operate on synthetic token ids.
"""
