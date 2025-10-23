"""
Базовый класс для моделей сегментации.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional
import numpy as np
import torch


class BaseSegmenter(ABC):
    """
    Абстрактный базовый класс для всех моделей сегментации.
    
    Определяет интерфейс, который должны реализовать все модели.
    """
    
    # Переопределяется в подклассах
    display_name: str = "Базовая модель сегментации"
    organ_key: str = "undefined"  # ключ органа: lung, liver, etc.
    
    def __init__(self, use_cpu: bool = False, **kwargs):
        """
        Инициализация базового класса.
        
        Args:
            use_cpu: Принудительное использование CPU
            **kwargs: Дополнительные параметры
        """
        self.use_cpu = use_cpu
        self.device = 'cpu' if use_cpu else 'cuda'
    
    @abstractmethod
    def segment(self,
                volume: np.ndarray,
                spacing: Tuple[float, float, float],
                origin: Tuple[float, float, float],
                direction: Tuple[float, ...],
                roi_coords: Optional[Tuple[int, int, int, int, int, int]] = None,
                progress_callback: Optional[callable] = None,
                **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Выполняет сегментацию объема.
        
        Args:
            volume: 3D массив изображения
            spacing: Размер вокселя
            origin: Координаты начала
            direction: Матрица направления
            roi_coords: Опциональный ROI (z0, z1, y0, y1, x0, x1)
            progress_callback: Функция для отчета о прогрессе
            **kwargs: Дополнительные параметры
            
        Returns:
            Кортеж (mask, statistics):
            - mask: бинарная маска сегментации
            - statistics: словарь со статистикой
        """
        pass
    
    def load_model(self) -> None:
        """
        Загружает модель если требуется.
        По умолчанию ничего не делает.
        """
        pass
    
    def validate_input(self,
                      volume: np.ndarray,
                      spacing: Tuple[float, float, float]) -> None:
        """
        Проверяет корректность входных данных.
        
        Args:
            volume: 3D массив изображения
            spacing: Размер вокселя
            
        Raises:
            ValueError: Если входные данные некорректны
        """
        if not isinstance(volume, np.ndarray):
            raise ValueError("Volume должен быть numpy.ndarray")
            
        if len(volume.shape) != 3:
            raise ValueError(f"Volume должен быть 3D массивом, получен {len(volume.shape)}D")
            
        if len(spacing) != 3:
            raise ValueError(f"Spacing должен содержать 3 значения, получено {len(spacing)}")
    
    def postprocess_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Постобработка маски сегментации.
        По умолчанию конвертирует в uint8 и бинаризует.
        
        Args:
            mask: Маска сегментации
            
        Returns:
            Обработанная маска
        """
        return (mask > 0).astype(np.uint8)
    
    def supports_batch_processing(self) -> bool:
        """
        Поддерживает ли модель пакетную обработку.
        По умолчанию False.
        """
        return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Возвращает информацию о модели.
        
        Returns:
            Словарь с метаданными
        """
        return {
            'name': self.display_name,
            'organ': self.organ_key,
            'device': self.device,
            'use_cpu': self.use_cpu
        }