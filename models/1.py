"""
Базовый класс для всех моделей сегментации.
Определяет общий интерфейс и базовую функциональность.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional
import numpy as np
import torch


class BaseSegmenter(ABC):
    """
    Абстрактный базовый класс для моделей сегментации
    """
    
    display_name: str = "Base Segmenter"
    organ_key: str = "none"
    
    def __init__(self, use_cpu: bool = False, **kwargs):
        self.use_cpu = use_cpu
        self.device = 'cpu' if use_cpu else 'cuda'
    
    @abstractmethod
    def load_model(self) -> None:
        """Загружает модель в память"""
        pass
    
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
        Выполняет сегментацию объема
        
        Args:
            volume: 3D массив изображения
            spacing: Размер вокселя (x, y, z)
            origin: Начальные координаты
            direction: Матрица направления
            roi_coords: ROI координаты (z0, z1, y0, y1, x0, x1)
            progress_callback: Функция обратного вызова для отображения прогресса
            **kwargs: Дополнительные параметры
            
        Returns:
            Кортеж (маска сегментации, статистика)
        """
        pass
    
    def validate_input(self, volume: np.ndarray, spacing: Tuple[float, float, float]) -> None:
        """
        Проверяет корректность входных данных
        
        Args:
            volume: 3D массив изображения
            spacing: Размер вокселя
        
        Raises:
            ValueError: если данные некорректны
        """
        if volume.ndim != 3:
            raise ValueError(f"Ожидается 3D массив, получен {volume.ndim}D")
        if len(spacing) != 3:
            raise ValueError(f"Ожидается 3 значения spacing, получено {len(spacing)}")
        if not all(s > 0 for s in spacing):
            raise ValueError(f"Некорректные значения spacing: {spacing}")
    
    def postprocess_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Постобработка маски сегментации
        
        Args:
            mask: Исходная маска
            
        Returns:
            Обработанная бинарная маска
        """
        return (mask > 0).astype(np.uint8)
    
    def supports_batch_processing(self) -> bool:
        """Поддерживает ли модель пакетную обработку"""
        return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """Возвращает информацию о модели"""
        return {
            'display_name': self.display_name,
            'organ_key': self.organ_key,
            'device': self.device,
            'use_cpu': self.use_cpu
        }