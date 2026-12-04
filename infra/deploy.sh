#!/usr/bin/env bash
# Despliega el agente en Azure Container Apps desde el código (sin Docker local).
#   bash infra/deploy.sh                  # Cloud Shell: Azure construye la imagen con el Dockerfile
#   BUILD=local bash infra/deploy.sh      # Codespaces: construye con Docker y la sube a un ACR propio
# El índice (data/chroma o data/index.json) viaja DENTRO de la imagen: corre antes python -m rag.ingest.
# La llave NO se escribe a mano: se lee del recurso con az y se guarda como secreto de la app.
set -euo pipefail

RG="${RG:-lumen-test-guia}"
AOAI="${AOAI:-lumen-model-ac}"              # recurso de Azure OpenAI
APP="${APP:-agente-fup}"                    # nombre de la Container App
ENVNAME="${ENVNAME:-agente-fup-env}"
LOCATION="${LOCATION:-canadacentral}"
STORE="${VECTOR_STORE:-chroma}"

echo "==> 1/5 Revisando sesión de Azure e índice"
az account show --query name -o tsv
if [[ "$STORE" == "chroma" && ! -d data/chroma ]] || [[ "$STORE" == "json" && ! -f data/index.json ]]; then
  echo "ERROR: No hay índice para VECTOR_STORE=$STORE. Corre: python -m rag.ingest --store $STORE"; exit 1
fi
ENDPOINT=$(az cognitiveservices account show -g "$RG" -n "$AOAI" --query properties.endpoint -o tsv)
KEY=$(az cognitiveservices account keys list -g "$RG" -n "$AOAI" --query key1 -o tsv)

echo "==> 2/5 Construyendo y desplegando '$APP' (5–10 min la primera vez)"
if [[ "${BUILD:-cloud}" == "local" ]]; then
  ACR="${ACR:-acr$(echo "$APP" | tr -dc 'a-z0-9')$RANDOM}"
  az acr show -n "$ACR" -g "$RG" -o none 2>/dev/null || az acr create -n "$ACR" -g "$RG" --sku Basic --admin-enabled true -o none
  az acr login -n "$ACR"
  IMG="$ACR.azurecr.io/$APP:$(date +%Y%m%d%H%M)"
  docker build -t "$IMG" . && docker push "$IMG"
  az containerapp up -g "$RG" -n "$APP" --environment "$ENVNAME" -l "$LOCATION" \
    --image "$IMG" --registry-server "$ACR.azurecr.io" --ingress external --target-port 8000
else
  az containerapp up -g "$RG" -n "$APP" --environment "$ENVNAME" -l "$LOCATION" \
    --source . --ingress external --target-port 8000
fi

echo "==> 3/5 Guardando la llave como secreto (secretref, nunca en el código)"
az containerapp secret set -g "$RG" -n "$APP" --secrets aoai-key="$KEY" -o none

echo "==> 4/5 Variables y escala (mín. 1 réplica para la demo: sin arranque en frío ni amnesia)"
az containerapp update -g "$RG" -n "$APP" --min-replicas "${MIN_REPLICAS:-1}" --max-replicas 1 -o none \
  --set-env-vars AZURE_OPENAI_ENDPOINT="$ENDPOINT" AZURE_OPENAI_API_KEY=secretref:aoai-key \
                 CHAT_DEPLOYMENT=chat EMBEDDINGS_DEPLOYMENT=embeddings REASONING_EFFORT=minimal \
                 VECTOR_STORE="$STORE" TEAM_NAME="${TEAM_NAME:-equipo-fup}" MIN_SCORE="${MIN_SCORE:-0.30}"

URL="https://$(az containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)"
echo "==> 5/5 Probando $URL/healthz?deep=true"
sleep 10; curl -s "$URL/healthz?deep=true"; echo
echo
echo "URL:      $URL/docs"
echo "Logs:     az containerapp logs show -n $APP -g $RG --tail 20"
echo "Revisión: az containerapp revision list -n $APP -g $RG -o table   (rollback: revision activate --revision <anterior>)"
