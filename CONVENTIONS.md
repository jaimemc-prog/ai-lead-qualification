# lead-qualifier — CONVENTIONS

## Qué es este proyecto
Servicio Python para calificación automática de leads mediante IA.

## Stack
- Python 3
- FastAPI o similar (servicio HTTP)
- Variables de entorno en `.env`

## Estructura
```
python-service/
  main.py          → entry point del servicio
  .env             → variables de entorno (no commitear)
  .env.example     → plantilla de variables
  venv/            → entorno virtual Python (no commitear)
```

## Convenciones
- Toda la lógica principal en `python-service/main.py`
- Credenciales y configuración en `.env` — nunca hardcodear
- Usar `venv` para dependencias aisladas

## Archivos clave
- entry point, servicio principal: python-service/main.py
- configuracion env: python-service/.env.example
- dependencias: python-service/requirements.txt (si existe)

## No tocar sin consultar
- `python-service/.env` — credenciales de producción
- `python-service/venv/` — entorno virtual, no modificar manualmente
