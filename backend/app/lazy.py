"""Потокобезопасная ленивая инициализация тяжёлых ресурсов.

Заменяет повторяющийся паттерн double-checked locking вокруг моделей
(InsightFace, EmotionCNN), которые грузятся один раз и переиспользуются.
"""
import threading
from typing import Callable, Generic, Optional, TypeVar

T = TypeVar("T")


class Lazy(Generic[T]):
    def __init__(self, factory: Callable[[], Optional[T]]):
        self._factory = factory
        self._value: Optional[T] = None
        self._lock = threading.Lock()

    def get(self) -> Optional[T]:
        # Если фабрика вернула None (например, ресурс не загрузился) —
        # повторяем попытку при следующем обращении.
        if self._value is None:
            with self._lock:
                if self._value is None:
                    self._value = self._factory()
        return self._value
