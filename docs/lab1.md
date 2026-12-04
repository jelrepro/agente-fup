# Lab 1 · Tu primer agente (90 minutos)

**Objetivo:** un agente de consola con la personalidad de tu institución que recuerda la conversación.
**Entregable:** `pytest tests/lab1 -k base` en verde y una conversación de 3 turnos funcionando.

Antes de empezar: `python check_setup.py` en verde. Si no, levanta la mano: pasas al endpoint del instructor y sigues.

Trabajas en un solo archivo: `agent/agent.py`. Cada `TODO` dice qué hacer.

---

## Nivel BASE (45') — todos

1. **System prompt.** Abre `agent/prompts/system.md` y reemplaza los `[CORCHETES]` con tu institución y tu dominio.
   - Prueba: `pytest tests/lab1 -k system_prompt`
2. **`messages()`** debe devolver el system prompt primero y luego el historial.
3. **`ask()`**:
   1. agrega el mensaje del usuario a `self.history`;
   2. llama `self._create(stream=False)`;
   3. saca el texto de `response.choices[0].message.content`;
   4. agrega la respuesta al historial con rol `assistant` y devuélvela.
   - Prueba: `pytest tests/lab1 -k base`
4. **Habla con tu agente:** `python -m agent.chat`. Pregúntale tu nombre dos turnos después de decírselo.

**Pregunta para pensar:** ¿qué pasaría con el costo si el historial creciera sin límite?

## Nivel RETO (25') — si terminaste BASE

5. **`_track(usage)`**: guarda los tokens del último turno en `last_usage` y súmalos a `total_usage`.
6. **`_trim()`**: conserva solo los últimos `max_turns` turnos (cada turno = 2 mensajes). Llámala al final de `ask()`.
   - Prueba: `pytest tests/lab1 -k reto`
   - En el chat, `/tokens` muestra el acumulado.

## Nivel EXTRA (20') — si terminaste RETO

7. **`ask_stream()`**: igual que `ask()`, pero con `stream=True`; entrega cada pedazo con `yield` y guarda la respuesta completa al final.
   - Correr: `python -m agent.chat --stream`
8. **Temperatura.** En `_create`, si el modelo rechaza `temperature` (error 400 que la menciona), quítala, pon `self.temperature = None` y reintenta.
   - Prueba: `pytest tests/lab1 -k extra`
   - En el chat: `/temp 0.0` y `/temp 1.2` con la misma pregunta. ¿Qué cambia?

---

## Si te trabas

| Síntoma | Qué hacer |
|---|---|
| `NotImplementedError` | Te falta un `TODO` en `agent/agent.py` |
| 401 / 404 / 429 | Corre `python check_setup.py`: te dice el arreglo exacto |
| Quedé muy atrás | `git stash && git switch s1-end` y lee la solución |

**Tarea para la Sesión 2:** traer 5 a 15 documentos (PDF, Word o texto) del dominio de tu equipo, sin datos personales.
