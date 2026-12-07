"""Espacio para las funciones propias de Javier.

Aquí irán los transformadores, modelos y métricas que aporte el autor, adaptados
desde github.com/ia4legos/MachineLearning. ``plantillas.py`` contiene los huecos
a rellenar; cuando una pieza esté lista se registra con ``registrar_modelo`` /
``registrar_metrica`` o se pasa a ``pasos_propios=[...]`` del experimento.
"""

from .plantillas import MiTransformador, mi_metrica, registrar_piezas_propias

__all__ = ["MiTransformador", "mi_metrica", "registrar_piezas_propias"]
