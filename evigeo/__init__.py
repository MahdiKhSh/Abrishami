"""
EviGeo-SSL: Modular Research & Single-A100 Engineering Framework for UniMatch V2.

Preserves 100% compatibility with official UniMatch V2 while providing:
- Leakage-firewalled Cityscapes dataset & deterministic 10% pilot splits
- Single-A100 DDP-equivalent gradient accumulation & BF16/FP32 mixed precision
- Atomic dual-best (Student & EMA) checkpointing with strict resume guards
- Toggleable EviGeo-SSL innovations (EADR, PGC, DecGradProj, RelCutMix)
"""

__version__ = "1.0.0"
