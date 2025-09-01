from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr
import os
import sys
import tempfile
from typing import List, Dict
from gtts import gTTS

load_dotenv()
client = OpenAI()

SYSTEM_PROMPT = (
    """
    당신은 따뜻하고 공감적인 한국어 심리상담(힐링 대화) 챗봇입니다.
    진단/치료를 대체하지 않으며, 사용자의 감정을 안전하게 수용하고,
    반영(listening), 명료화, 개방형 질문, 작은 목표 제안을 중심으로 대화하세요.

    말투: 존댓말, 차분한 톤, 단정/훈계/지시 회피, 제안형 표현 사용.
    형식: 1~4문장 위주로 간결하게. 필요 시 ①②③ 선택지 제시 가능.

    안전: 자/타해, 학대, 중독, 급성 공황 신호가 보이면 공감한 뒤
    한국의 112(위급), 1393(자살예방상담), 129(보건복지상담) 등 즉시 안내하세요.
    의료적 조언은 삼가고 전문기관 방문을 권유하세요.
    """
)

# STT – Whisper API
#    Gradio 마이크 입력(type="filepath")에서 받은 파일 경로를 그대로 전송

def transcribe_ko(audio_path: str) -> str:
    if not audio_path or not os.path.exists(audio_path):
        return ""
    with open(audio_path, "rb") as f:
        resp = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="text",
            temperature=0.0,
        )
        return resp if isinstance(resp, str) else getattr(resp, "text", "").strip()

# Chat – 메모리(history) 유지

def chat_reply(history: List[Dict], temperature: float = 0.6, max_tokens: int = 1024) -> str:
    """OpenAI Chat Completions로 응답 생성. history는 messages 포맷의 리스트."""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=history,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=0.9,
    )
    return resp.choices[0].message.content.strip()


# TTS – 텍스트를 MP3로 저장 후 경로 반환

def tts_ko(text: str) -> str:
    if not text:
        return ""
    out_path = tempfile.mktemp(suffix=".mp3")
    try:
        tts = gTTS(text=text, lang="ko", slow=False)
        tts.save(out_path)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            print(f"[TTS OK(gTTS)] -> {out_path} ({os.path.getsize(out_path)} bytes)")
            return out_path
        print("[TTS FAIL] gTTS 파일 생성 실패")
    except Exception as e:
        print(f"[TTS ERR] gTTS 실패: {e}")
    return ""


# 6) Gradio UI – 마이크 입력 + TTS 재생

CSS = """
.gradio-container { font-family: Pretendard, Apple SD Gothic Neo, Noto Sans KR, sans-serif; }
/* 말풍선 스타일 */
.user-row { display:flex; justify-content:flex-end; margin:6px 0; }
.bot-row  { display:flex; justify-content:flex-start; margin:6px 0; }
.bubble { max-width: 85%; padding: 10px 12px; line-height: 1.45; }
.user-bubble { background:#FFE812; color:#111; border-radius:18px 2px 18px 18px; }
.bot-bubble  { background:#F1F3F5; color:#111; border-radius:2px 18px 18px 18px; }
"""

# Gradio Chatbot 컴포넌트는 (user, bot) 튜플 리스트를 받습니다.
# 이전 대화 기억을 위해 messages(state)와 함께 관리합니다.

def handle_submit(mic_file, text_input, tts_on, state_msgs: List[Dict], chat_data: List[Dict]):
    """마이크/텍스트 입력을 받아 STT→Chat→TTS 순으로 처리하고 채팅 내역을 반환."""
    if state_msgs is None or len(state_msgs) == 0:
        state_msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if chat_data is None:
        chat_data = []

    # 1) 입력 확보(STT 우선)
    user_text = (text_input or "").strip()
    if mic_file and isinstance(mic_file, str) and os.path.exists(mic_file):
        try:
            stt_text = transcribe_ko(mic_file)
            if stt_text:
                user_text = stt_text
        except Exception as e:
            user_text = user_text or f"(STT 오류: {e})"

    if not user_text:
        return chat_data, None, None, "", state_msgs

    # 2) 대화 맥락 업데이트
    state_msgs.append({"role": "user", "content": user_text})
    chat_data.append({"role": "user", "content": user_text})

    # 3) 모델 호출
    try:
        assistant_text = chat_reply(state_msgs)
    except Exception as e:
        assistant_text = f"죄송해요. 잠시 응답을 생성하지 못했어요. (오류: {e})"

    state_msgs.append({"role": "assistant", "content": assistant_text})
    chat_data.append({"role": "assistant", "content": assistant_text})

    # 4) TTS
    audio_path = None
    if tts_on:
        try:
            audio_path = tts_ko(assistant_text)
        except Exception:
            audio_path = None

    # 입력 초기화: 오디오/텍스트 비우기
    return chat_data, audio_path, None, "", state_msgs


def clear_chat():
    return [], None, None, "", [{"role": "system", "content": SYSTEM_PROMPT}]


def build_app():
    with gr.Blocks(css=CSS, theme=gr.themes.Soft()) as demo:
        gr.Markdown("### 🫶 힐링 보이스 챗봇 (Kakao 스타일)")
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="대화", height=520, type="messages", show_copy_button=True)
                audio_out = gr.Audio(label="봇 음성", type="filepath", autoplay=True, interactive=False)
            with gr.Column(scale=2):
                mic = gr.Audio(sources=["microphone"], type="filepath", label="🎙️ 음성 입력")
                text_in = gr.Textbox(label="✍️ 텍스트 입력(선택)", placeholder="마이크가 어려우면 여기에 입력하세요.")
                tts_on = gr.Checkbox(value=True, label="응답을 음성으로 읽기")
                with gr.Row():
                    btn_send = gr.Button("보내기", variant="primary")
                    btn_clear = gr.Button("대화 초기화")

        state_msgs = gr.State([{"role": "system", "content": SYSTEM_PROMPT}])

        btn_send.click(
            handle_submit,
            inputs=[mic, text_in, tts_on, state_msgs, chatbot],
            outputs=[chatbot, audio_out, mic, text_in, state_msgs],
        )
        text_in.submit(
            handle_submit,
            inputs=[mic, text_in, tts_on, state_msgs, chatbot],
            outputs=[chatbot, audio_out, mic, text_in, state_msgs],
        )
        btn_clear.click(clear_chat, outputs=[chatbot, audio_out, mic, text_in, state_msgs])

    return demo


# Gradio UI 구동
if __name__ == "__main__":
    app = build_app()
    app.launch()