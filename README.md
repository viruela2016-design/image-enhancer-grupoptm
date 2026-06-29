# GrupoPTM Image Enhancer

App interna para mejorar calidad de imágenes de propiedades usando IA (Real-ESRGAN).

## Stack
- FastAPI (Python)
- Replicate API (Real-ESRGAN, GFPGAN)
- Deploy en Railway

## Setup local

```bash
pip install -r requirements.txt
export REPLICATE_API_TOKEN=r8_xxxxxxxxxxxxxxxx
uvicorn main:app --reload
```

Abrir http://localhost:8000

## Deploy en Railway

1. Subir este repositorio a GitHub
2. En Railway: New Project → Deploy from GitHub repo
3. En Variables de entorno añadir:
   - `REPLICATE_API_TOKEN` = tu token de https://replicate.com
4. Railway detecta automáticamente el `railway.toml` y despliega

## Modos disponibles

| Modo | Modelo | Uso ideal |
|------|--------|-----------|
| Superresolución | Real-ESRGAN x4 | Fotos de teléfono, baja resolución |
| Exteriores + Personas | Real-ESRGAN x4 + face enhance | Fachadas con personas |
| Restauración | GFPGAN v1.4 | Fotos con ruido, blur, mala calidad |

## Costo estimado (Replicate)
- ~$0.02–0.05 USD por imagen
- Lote de 10 fotos ≈ $0.30–0.50 USD

## Variables de entorno requeridas

```
REPLICATE_API_TOKEN=r8_xxxxxxxxxxxx
```

Obtén tu token en: https://replicate.com/account/api-tokens
