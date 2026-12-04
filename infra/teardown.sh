#!/usr/bin/env bash
# Borra la Container App y su entorno (después de la Copa, para no gastar). No toca el recurso de Azure OpenAI.
set -euo pipefail
RG="${RG:-lumen-test-guia}"; APP="${APP:-agente-fup}"; ENVNAME="${ENVNAME:-agente-fup-env}"
az containerapp delete -g "$RG" -n "$APP" --yes
az containerapp env delete -g "$RG" -n "$ENVNAME" --yes
