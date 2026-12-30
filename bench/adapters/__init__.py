"""适配层（L2）。新增通信方式只需在此添加一个 Adapter 实现。"""

from .base import Adapter, Caps, get_adapter

__all__ = ["Adapter", "Caps", "get_adapter"]