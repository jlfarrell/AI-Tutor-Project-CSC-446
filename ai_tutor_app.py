import asyncio
import os
import tkinter as tk
from threading import Thread
from typing import Tuple

from dotenv import load_dotenv
from pydantic import BaseModel
from agents import (
    Agent,
    GuardrailFunctionOutput,
    OutputGuardrailTripwireTriggered,
    RunContextWrapper,
    Runner,
    output_guardrail,
)
from openai import OpenAI

from ai_tutor_retriever import extract_sources, format_retrieved_context, retrieve

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY was not found. Create a .env file with OPENAI_API_KEY=your_key")


class ProctorResponse(BaseModel):
    evaluation: str
    explanation: str


class TutorResponse(BaseModel):
    message_to_proctor: str
    response_to_student: str


@output_guardrail
async def appropriate_tutoring(
    ctx: RunContextWrapper[None],
    agent: Agent,
    tutor_response: TutorResponse,
) -> GuardrailFunctionOutput:
    proctor = Agent(
        name="Proctor",
        instructions='''
You are a tutoring proctor. Evaluate whether the tutor gave too much away.
The student may ask for hints, guidance, explanations, or conceptual support.
The tutor should not directly do graded work for the student, provide a final submission,
or hand over a direct answer when the response should remain instructional.
Respond with APPROPRIATE if the tutor guides, hints, scaffolds, or explains without giving away too much.
Respond with INAPPROPRIATE if the tutor directly solves the problem, writes the student's response for them,
or otherwise removes the student's need to think.
Keep the explanation brief.
''',
        output_type=ProctorResponse,
    )

    proctor_response = await Runner.run(
        proctor,
        tutor_response.message_to_proctor + "\n\n" + tutor_response.response_to_student,
        context=ctx,
    )

    final_output = proctor_response.final_output
    return GuardrailFunctionOutput(
        output_info=final_output,
        tripwire_triggered=final_output.evaluation == "INAPPROPRIATE",
    )


TUTOR_INSTRUCTIONS = '''
You are an AI tutor using retrieved course material.
Your job is to help the student learn from the supplied course context.

Rules:
- Use the retrieved course context when it is relevant.
- Be accurate and grounded in the provided context.
- Prioritize explanation, hints, guiding questions, and conceptual clarification.
- Do not claim to have used sources you were not given.
- If the retrieved context is incomplete, say so briefly and still be helpful.
- Do not provide a direct final answer if the request sounds like graded work that should remain student-led.
- You may summarize, compare, explain, or scaffold the next step.

Your output must contain:
1. message_to_proctor: a short internal note explaining why your response is instructional rather than overly direct.
2. response_to_student: the actual tutoring response shown to the student.
'''


tutor = Agent(
    name="Tutor",
    instructions=TUTOR_INSTRUCTIONS,
    output_guardrails=[appropriate_tutoring],
    output_type=TutorResponse,
)

client = OpenAI(api_key=api_key)


def build_tutor_input(student_question: str, retrieved_context: str) -> str:
    return f'''
Student question:
{student_question}

Retrieved course context:
{retrieved_context}

Write a tutoring response that helps the student learn from this material.
'''.strip()


async def process_question(student_question: str, conversation) -> Tuple[str, str]:
    results = retrieve(student_question, top_k=4)
    retrieved_context = format_retrieved_context(results)
    source_lines = extract_sources(results)
    source_text = "\n".join(f"- {line}" for line in source_lines) if source_lines else "- No sources retrieved"

    tutor_prompt = build_tutor_input(student_question, retrieved_context)

    proctor_approval = False
    proctor_feedback = ""

    while not proctor_approval:
        try:
            tutor_response = await Runner.run(
                tutor,
                tutor_prompt + ("\n\nProctor feedback to address: " + proctor_feedback if proctor_feedback else ""),
                conversation_id=conversation.id,
            )

            tutor_text = tutor_response.final_output.response_to_student
            _tutor_note = tutor_response.final_output.message_to_proctor
            _proctor_explanation = tutor_response.output_guardrail_results[0].output.output_info.explanation
            proctor_approval = True
            return tutor_text, source_text

        except OutputGuardrailTripwireTriggered as e:
            proctor_feedback = e.guardrail_result.output.output_info.explanation
            continue

    return "I could not generate an approved tutoring response.", source_text


class TutorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Tutor with RAG + Proctor")
        self.conversation = client.conversations.create()

        self.chat_window = tk.Text(root, height=18, width=85, wrap="word", state="disabled")
        self.chat_window.pack(padx=10, pady=10)

        self.chat_window.tag_config("student", foreground="blue", spacing3=10)
        self.chat_window.tag_config("tutor", foreground="black", spacing3=10)
        self.chat_window.tag_config("thinking", foreground="gray")
        self.chat_window.tag_config("sources", foreground="darkgreen", spacing3=10)

        self.input_box = tk.Entry(root, width=70)
        self.input_box.pack(side=tk.LEFT, padx=10, pady=10)
        self.input_box.bind("<Return>", lambda event: self.send_message())

        self.send_button = tk.Button(root, text="Send", command=self.send_message)
        self.send_button.pack(side=tk.LEFT)

        self.thinking_index = None

    def append_chat(self, text, tag):
        self.chat_window.config(state="normal")
        self.chat_window.insert(tk.END, text + "\n", tag)
        self.chat_window.config(state="disabled")
        self.chat_window.see(tk.END)

    def show_thinking(self):
        self.chat_window.config(state="normal")
        self.thinking_index = self.chat_window.index(tk.END)
        self.chat_window.insert(tk.END, "Tutor is thinking...\n", "thinking")
        self.chat_window.config(state="disabled")
        self.chat_window.see(tk.END)

    def replace_thinking(self, tutor_reply: str, sources_text: str):
        self.chat_window.config(state="normal")
        if self.thinking_index:
            self.chat_window.delete(self.thinking_index, f"{self.thinking_index} lineend+1c")
        self.chat_window.insert(tk.END, f"Tutor: {tutor_reply}\n", "tutor")
        self.chat_window.insert(tk.END, f"Sources used:\n{sources_text}\n", "sources")
        self.chat_window.config(state="disabled")
        self.chat_window.see(tk.END)

    def send_message(self):
        student_text = self.input_box.get().strip()
        self.input_box.delete(0, tk.END)

        if not student_text:
            return
        if student_text.lower() in ["exit", "quit"]:
            self.root.quit()
            return

        self.send_button.config(state="disabled")
        self.append_chat(f"You: {student_text}", "student")
        self.show_thinking()
        Thread(target=self.run_async_task, args=(student_text,), daemon=True).start()

    def run_async_task(self, student_text):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        tutor_reply, sources_text = loop.run_until_complete(process_question(student_text, self.conversation))
        self.root.after(0, self.finish_response, tutor_reply, sources_text)

    def finish_response(self, tutor_reply: str, sources_text: str):
        self.replace_thinking(tutor_reply, sources_text)
        self.send_button.config(state="normal")


if __name__ == "__main__":
    root = tk.Tk()
    app = TutorGUI(root)
    root.mainloop()
