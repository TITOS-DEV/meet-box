"""
MeetBox — Asistente inteligente de reuniones
=============================================
Graba audio del micrófono, transcribe con Whisper,
extrae tareas con GPT-4o y las envía a Slack, Jira y Google Calendar.

INSTALACIÓN:
    pip install openai sounddevice scipy slack-sdk jira
    pip install google-auth google-auth-oauthlib google-auth-httplib2
    pip install google-api-python-client python-dotenv

CONFIGURACIÓN:
    Crea un archivo .env en la misma carpeta con las variables de abajo.
    Para Google Calendar necesitas credentials.json (ver instrucciones al final).
"""

import os
import json
import time
import tempfile
import datetime
from pathlib import Path
from dotenv import load_dotenv

import sounddevice as sd
from scipy.io.wavfile import write as wav_write
from openai import OpenAI

# ─── Cargar variables de entorno ──────────────────────────────────────────────
load_dotenv()

OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY")
SLACK_TOKEN       = os.getenv("SLACK_TOKEN")
SLACK_CHANNEL     = os.getenv("SLACK_CHANNEL", "#reuniones")
JIRA_SERVER       = os.getenv("JIRA_SERVER")
JIRA_EMAIL        = os.getenv("JIRA_EMAIL")
JIRA_TOKEN        = os.getenv("JIRA_TOKEN")
JIRA_PROJECT      = os.getenv("JIRA_PROJECT", "MEET")
GOOGLE_CREDS_FILE = os.getenv("GOOGLE_CREDS_FILE", "credentials.json")
DURACION_SEGUNDOS = int(os.getenv("DURACION_SEGUNDOS", "60"))
SAMPLE_RATE       = 16000  # Hz requerido por Whisper

client = OpenAI(api_key=OPENAI_API_KEY)


# ══════════════════════════════════════════════════════════════════════════════
# 1. GRABACIÓN DE AUDIO
# ══════════════════════════════════════════════════════════════════════════════

def grabar_audio(duracion: int = DURACION_SEGUNDOS) -> str:
    """
    Graba audio del micrófono por N segundos.
    Devuelve la ruta al archivo .wav temporal.
    """
    print(f"\n🎙  Grabando {duracion} segundos... Habla sobre la reunión.")
    print("    (Presiona Ctrl+C para detener antes de tiempo)\n")

    try:
        audio = sd.rec(
            int(duracion * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16"
        )
        sd.wait()
    except KeyboardInterrupt:
        print("\n⏹  Grabación detenida manualmente.")
        sd.stop()

    # Guardar en archivo temporal
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav_write(tmp.name, SAMPLE_RATE, audio)
    print(f"✅  Audio guardado en: {tmp.name}")
    return tmp.name


# ══════════════════════════════════════════════════════════════════════════════
# 2. TRANSCRIPCIÓN CON WHISPER
# ══════════════════════════════════════════════════════════════════════════════

def transcribir_audio(ruta_audio: str) -> str:
    """
    Envía el audio a Whisper API y devuelve la transcripción en texto.
    """
    print("\n📡  Transcribiendo con Whisper...")
    with open(ruta_audio, "rb") as f:
        resultado = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            language="es"
        )
    texto = resultado.text.strip()
    print(f"\n📝  Transcripción:\n{'─'*50}\n{texto}\n{'─'*50}\n")
    return texto


# ══════════════════════════════════════════════════════════════════════════════
# 3. EXTRACCIÓN DE TAREAS CON GPT-4o
# ══════════════════════════════════════════════════════════════════════════════

PROMPT_SISTEMA = """
Eres el asistente de reuniones de MeetBox.
Tu trabajo es analizar la transcripción de una reunión y extraer:
1. Las tareas asignadas con su responsable y fecha límite.
2. Las decisiones tomadas.
3. Un resumen ejecutivo de máximo 5 líneas.

Responde ÚNICAMENTE con un objeto JSON válido con esta estructura exacta,
sin texto adicional, sin bloques de código markdown:
{
  "resumen": "Resumen ejecutivo de la reunión en 5 líneas o menos.",
  "decisiones": ["Decisión 1", "Decisión 2"],
  "tareas": [
    {
      "titulo": "Título corto de la tarea",
      "descripcion": "Descripción detallada de la tarea",
      "responsable": "Nombre de la persona responsable",
      "fecha": "YYYY-MM-DD"
    }
  ]
}

Reglas importantes:
- Si no se menciona una fecha, usa la fecha de mañana.
- Si no se menciona un responsable, usa "Por asignar".
- Las fechas siempre en formato YYYY-MM-DD.
- Si no hay tareas, devuelve "tareas": [].
- Si no hay decisiones, devuelve "decisiones": [].
"""

def extraer_tareas(transcripcion: str) -> dict:
    """
    Envía la transcripción a GPT-4o y extrae tareas, decisiones y resumen.
    """
    print("🤖  Extrayendo tareas con GPT-4o...")

    manana = (datetime.date.today() + datetime.timedelta(days=1)).isoformat()

    respuesta = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": PROMPT_SISTEMA},
            {"role": "user", "content": f"Fecha de hoy: {datetime.date.today().isoformat()}\n\nTranscripción:\n{transcripcion}"}
        ],
        temperature=0.2
    )

    contenido = respuesta.choices[0].message.content.strip()

    # Limpiar posibles bloques markdown
    contenido = contenido.replace("```json", "").replace("```", "").strip()

    try:
        datos = json.loads(contenido)
    except json.JSONDecodeError:
        print("⚠️  Error al parsear JSON. Devolviendo estructura vacía.")
        datos = {"resumen": transcripcion, "decisiones": [], "tareas": []}

    print(f"\n✅  {len(datos.get('tareas', []))} tarea(s) detectada(s)")
    print(f"✅  {len(datos.get('decisiones', []))} decisión(es) detectada(s)\n")

    for i, tarea in enumerate(datos.get("tareas", []), 1):
        print(f"   Tarea {i}: {tarea['titulo']} → {tarea['responsable']} ({tarea['fecha']})")

    return datos


# ══════════════════════════════════════════════════════════════════════════════
# 4. INTEGRACIÓN CON SLACK
# ══════════════════════════════════════════════════════════════════════════════

def enviar_a_slack(datos: dict) -> bool:
    """
    Envía el resumen y las tareas al canal de Slack configurado.
    """
    if not SLACK_TOKEN:
        print("⚠️  Slack no configurado — omitiendo.")
        return False

    try:
        from slack_sdk import WebClient
        from slack_sdk.errors import SlackApiError

        slack = WebClient(token=SLACK_TOKEN)
        tareas = datos.get("tareas", [])
        decisiones = datos.get("decisiones", [])
        resumen = datos.get("resumen", "Sin resumen.")

        # Construir el mensaje en formato Slack Block Kit
        bloques = [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": "📋 Resumen de Reunión — MeetBox"}
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Resumen:*\n{resumen}"}
            },
            {"type": "divider"}
        ]

        if decisiones:
            texto_decisiones = "\n".join([f"• {d}" for d in decisiones])
            bloques.append({
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*✅ Decisiones tomadas:*\n{texto_decisiones}"}
            })
            bloques.append({"type": "divider"})

        if tareas:
            bloques.append({
                "type": "section",
                "text": {"type": "mrkdwn", "text": "*📌 Tareas asignadas:*"}
            })
            for tarea in tareas:
                bloques.append({
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": (
                            f"*{tarea['titulo']}*\n"
                            f"👤 Responsable: {tarea['responsable']}\n"
                            f"📅 Fecha límite: {tarea['fecha']}\n"
                            f"📝 {tarea['descripcion']}"
                        )
                    }
                })
        else:
            bloques.append({
                "type": "section",
                "text": {"type": "mrkdwn", "text": "_No se detectaron tareas en esta reunión._"}
            })

        bloques.append({
            "type": "context",
            "elements": [{"type": "mrkdwn", "text": f"_Generado por MeetBox · {datetime.datetime.now().strftime('%d/%m/%Y %H:%M')}_"}]
        })

        slack.chat_postMessage(channel=SLACK_CHANNEL, blocks=bloques)
        print(f"✅  Resumen enviado a Slack ({SLACK_CHANNEL})")
        return True

    except Exception as e:
        print(f"❌  Error enviando a Slack: {e}")
        return False


# ══════════════════════════════════════════════════════════════════════════════
# 5. INTEGRACIÓN CON JIRA
# ══════════════════════════════════════════════════════════════════════════════

def crear_tickets_jira(datos: dict) -> bool:
    """
    Crea un ticket en Jira por cada tarea detectada.
    """
    if not all([JIRA_SERVER, JIRA_EMAIL, JIRA_TOKEN]):
        print("⚠️  Jira no configurado — omitiendo.")
        return False

    tareas = datos.get("tareas", [])
    if not tareas:
        print("ℹ️  Sin tareas para crear en Jira.")
        return True

    try:
        from jira import JIRA

        jira = JIRA(
            server=JIRA_SERVER,
            basic_auth=(JIRA_EMAIL, JIRA_TOKEN)
        )

        for tarea in tareas:
            issue = jira.create_issue(fields={
                "project": {"key": JIRA_PROJECT},
                "summary": tarea["titulo"],
                "description": (
                    f"{tarea['descripcion']}\n\n"
                    f"Responsable: {tarea['responsable']}\n"
                    f"Fecha límite: {tarea['fecha']}\n"
                    f"Generado automáticamente por MeetBox"
                ),
                "issuetype": {"name": "Task"},
                "duedate": tarea["fecha"]
            })
            print(f"✅  Ticket Jira creado: {issue.key} — {tarea['titulo']}")

        return True

    except Exception as e:
        print(f"❌  Error creando tickets en Jira: {e}")
        return False


# ══════════════════════════════════════════════════════════════════════════════
# 6. INTEGRACIÓN CON GOOGLE CALENDAR
# ══════════════════════════════════════════════════════════════════════════════

def crear_eventos_calendar(datos: dict) -> bool:
    """
    Crea un evento en Google Calendar por cada tarea detectada.
    Requiere credentials.json descargado de Google Cloud Console.
    """
    if not Path(GOOGLE_CREDS_FILE).exists():
        print("⚠️  Google Calendar no configurado (credentials.json no encontrado) — omitiendo.")
        print("    Instrucciones: https://developers.google.com/calendar/api/quickstart/python")
        return False

    tareas = datos.get("tareas", [])
    if not tareas:
        print("ℹ️  Sin tareas para crear en Google Calendar.")
        return True

    try:
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from google.auth.transport.requests import Request
        from googleapiclient.discovery import build

        SCOPES = ["https://www.googleapis.com/auth/calendar"]
        creds = None
        token_path = "token.json"

        # Cargar token existente o autenticar
        if Path(token_path).exists():
            creds = Credentials.from_authorized_user_file(token_path, SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(GOOGLE_CREDS_FILE, SCOPES)
                creds = flow.run_local_server(port=0)
            with open(token_path, "w") as token:
                token.write(creds.to_json())

        service = build("calendar", "v3", credentials=creds)

        for tarea in tareas:
            evento = {
                "summary": f"📌 {tarea['titulo']}",
                "description": (
                    f"{tarea['descripcion']}\n\n"
                    f"Responsable: {tarea['responsable']}\n"
                    f"Generado automáticamente por MeetBox"
                ),
                "start": {"date": tarea["fecha"], "timeZone": "America/Bogota"},
                "end":   {"date": tarea["fecha"], "timeZone": "America/Bogota"},
                "reminders": {
                    "useDefault": False,
                    "overrides": [
                        {"method": "email",  "minutes": 24 * 60},
                        {"method": "popup",  "minutes": 60}
                    ]
                }
            }

            resultado = service.events().insert(
                calendarId="primary",
                body=evento
            ).execute()

            print(f"✅  Evento Calendar creado: {tarea['titulo']} el {tarea['fecha']}")
            print(f"    🔗 {resultado.get('htmlLink')}")

        return True

    except Exception as e:
        print(f"❌  Error creando eventos en Google Calendar: {e}")
        return False


# ══════════════════════════════════════════════════════════════════════════════
# 7. MAIN — FLUJO COMPLETO
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "═"*55)
    print("          MEETBOX — Asistente de Reuniones v1.0")
    print("═"*55)

    # ── Opción: usar archivo de audio existente o grabar nuevo
    import sys
    if len(sys.argv) > 1 and Path(sys.argv[1]).exists():
        ruta_audio = sys.argv[1]
        print(f"\n📂  Usando archivo de audio: {ruta_audio}")
    else:
        print("\n¿Cuántos segundos quieres grabar?")
        print(f"(Enter para usar el default: {DURACION_SEGUNDOS}s)")
        entrada = input("Segundos: ").strip()
        duracion = int(entrada) if entrada.isdigit() else DURACION_SEGUNDOS
        ruta_audio = grabar_audio(duracion)

    # ── Pipeline de IA
    transcripcion = transcribir_audio(ruta_audio)

    if not transcripcion:
        print("❌  No se detectó audio. Intenta de nuevo.")
        return

    datos = extraer_tareas(transcripcion)

    # ── Mostrar resumen en consola
    print("\n" + "═"*55)
    print("RESUMEN DE LA REUNIÓN")
    print("═"*55)
    print(datos.get("resumen", ""))
    print()

    # ── Integraciones
    print("─"*55)
    print("ENVIANDO A INTEGRACIONES...")
    print("─"*55)

    resultados = {
        "slack":    enviar_a_slack(datos),
        "jira":     crear_tickets_jira(datos),
        "calendar": crear_eventos_calendar(datos)
    }

    # ── Resumen final
    print("\n" + "═"*55)
    print("RESULTADO FINAL")
    print("═"*55)
    for servicio, ok in resultados.items():
        estado = "✅" if ok else "⚠️ "
        print(f"  {estado}  {servicio.capitalize()}")

    print("\n🎉  MeetBox terminó. Tu reunión quedó registrada.\n")

    # Limpiar audio temporal
    if "tmp" in ruta_audio and Path(ruta_audio).exists():
        Path(ruta_audio).unlink()


if __name__ == "__main__":
    main()
