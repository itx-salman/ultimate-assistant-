import os
import sys
import time
import threading
import subprocess
import webbrowser
import urllib.parse

import speech_recognition as sr
import pyttsx3
from dotenv import load_dotenv

try:
    import customtkinter as ctk
    CUSTOM_TK_AVAILABLE = True
except ImportError:
    import tkinter as tk
    from tkinter import ttk
    CUSTOM_TK_AVAILABLE = False

try:
    # google-genai installs as the google.genai package
    from google import genai as genai_client
    GEMINI_SDK_AVAILABLE = True
except Exception:
    genai_client = None
    GEMINI_SDK_AVAILABLE = False

load_dotenv()

APP_TITLE = "Ultimate Assistant"
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GEMINI_MODEL = "models/gemini-flash-latest"
GEMINI_MODEL_FALLBACKS = [
    "models/gemini-flash-latest",
    "models/gemini-2.0-flash",
    "models/gemini-2.0-flash-lite",
    "models/gemini-2.5-flash",
    "models/gemini-2.5-flash-lite",
    "models/gemini-3.5-flash",
    "models/text-bison-001",
    "text-bison-001",
]

class UltimateAssistantApp:
    def __init__(self):
        self.api_key = os.getenv(GEMINI_API_KEY_ENV, "").strip()
        if self.api_key:
            self.print_debug(f"Loaded GEMINI_API_KEY, length={len(self.api_key)} characters")
        else:
            self.print_debug("GEMINI_API_KEY not found in environment")
        self.is_listening = True
        self.running = True
        self.gemini_client = None
        self.gemini_available = False
        self.gemini_error_shown = False
        self.tts_engine = None
        self.is_speaking = False
        self.recognizer = None
        self.microphone = None
        self.root = None
        self.status_label = None
        self.chat_box = None
        self.listen_button = None
        self.api_status_label = None
        self._last_displayed_message = None
        self._last_assistant_text = None
        self.create_engine()
        self.setup_speech_recognition()
        self.check_startup_dependencies()
        self.setup_gui()
        self.speak("Hello! Ultimate Assistant is ready.")
        self.update_api_status()
        if self.listen_button is not None:
            self.listen_button.configure(text="Stop Listening")
        threading.Thread(target=self.run_assistant_loop, daemon=True).start()

    def check_startup_dependencies(self):
        """Run quick startup dependency checks:
        - verify Gemini SDK import/initialization
        - verify API key exists
        - verify microphone can be accessed
        - run a short ambient noise calibrate to ensure SR works
        """
        # Gemini SDK / client init
        if not GEMINI_SDK_AVAILABLE:
            self.print_debug("Gemini SDK (google-genai) is not installed.")
            self.gemini_available = False
        else:
            # Prefer the modern genai.Client(...) constructor if available
            try:
                client_obj = None
                # Quick diagnostic of the installed genai module
                try:
                    self.print_debug(f"genai module members: {sorted([n for n in dir(genai_client) if not n.startswith('_')])}")
                except Exception:
                    pass

                if hasattr(genai_client, "Client"):
                    try:
                        if self.api_key:
                            client_obj = genai_client.Client(api_key=self.api_key)
                        else:
                            # try no-key init; some SDK variants allow env-based key
                            client_obj = genai_client.Client()
                        self.print_debug("Constructed genai.Client()")
                    except Exception as e:
                        self.print_debug(f"genai.Client(...) initialization failed: {e}")
                        client_obj = None

                # Fallbacks for other possible constructors
                if client_obj is None:
                    for name in ("GeminiClient", "GenAIClient", "GenerativeClient", "Client"):
                        if hasattr(genai_client, name):
                            try:
                                cls = getattr(genai_client, name)
                                if self.api_key:
                                    client_obj = cls(api_key=self.api_key)
                                else:
                                    client_obj = cls()
                                self.print_debug(f"Constructed {name}()")
                                break
                            except Exception as e:
                                self.print_debug(f"{name}() init failed: {e}")

                if client_obj is None:
                    self.print_debug("Could not construct Gemini client.")
                    self.gemini_available = False
                else:
                    self.gemini_client = client_obj
                    # diagnostic: show client members for debugging mismatched interfaces
                    try:
                        members = sorted([n for n in dir(self.gemini_client) if not n.startswith('_')])
                        self.print_debug(f"Gemini client members: {members}")
                    except Exception:
                        pass
                    self.gemini_available = True
                    self.print_debug("Gemini client initialized.")
            except Exception as exc:
                self.print_debug(f"Gemini SDK initialization failed: {exc}")
                self.gemini_available = False

        # API key check
        if not self.api_key:
            self.print_debug("GEMINI_API_KEY environment variable is not set.")

        # Microphone / speech recognition quick test
        if not self.microphone:
            try:
                self.microphone = sr.Microphone()
                self.print_debug("Microphone became available during startup check.")
            except Exception as exc:
                self.microphone = None
                self.print_debug(f"Startup microphone check failed: {exc}")

        # Try a short ambient calibration to confirm SR can initialize without blocking long
        if self.microphone:
            try:
                with self.microphone as source:
                    # longer calibration to improve recognition in noisy environments
                    self.recognizer.adjust_for_ambient_noise(source, duration=1.8)
                self.print_debug("Ambient noise calibration succeeded.")
            except Exception as exc:
                self.print_debug(f"Ambient calibration failed: {exc}")

    def create_engine(self):
        try:
            self.tts_engine = pyttsx3.init(driverName='sapi5')
            self.tts_engine.setProperty("rate", 170)
            self.tts_engine.setProperty("volume", 1.0)
            # Select a default voice explicitly for Windows
            try:
                voices = self.tts_engine.getProperty('voices')
                if voices:
                    self.print_debug(f"Available TTS voices: {[voice.name for voice in voices]}")
                    self.tts_engine.setProperty('voice', voices[0].id)
                    self.print_debug(f"Selected TTS voice: {voices[0].name}")
            except Exception as exc:
                self.print_debug(f"Failed to enumerate/select TTS voice: {exc}")
            self.print_debug("Text-to-speech engine initialized.")
        except Exception as exc:
            self.tts_engine = None
            self.print_debug(f"Failed to initialize TTS engine: {exc}")

    def setup_speech_recognition(self):
        self.recognizer = sr.Recognizer()
        # start with a moderate energy threshold and allow dynamic adjustment
        self.recognizer.energy_threshold = 200
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.5
        self.recognizer.non_speaking_duration = 0.4
        try:
            self.microphone = sr.Microphone()
            self.print_debug("Microphone initialized.")
        except Exception as exc:
            self.microphone = None
            self.print_debug(f"Could not access microphone: {exc}")

    def setup_gui(self):
        if CUSTOM_TK_AVAILABLE:
            ctk.set_appearance_mode("dark")
            ctk.set_default_color_theme("dark-blue")
            self.root = ctk.CTk()
            self.root.title(APP_TITLE)
            self.root.geometry("520x600")
            self.root.resizable(False, False)
            self.build_customtk_gui()
        else:
            self.root = tk.Tk()
            self.root.title(APP_TITLE)
            self.root.geometry("520x600")
            self.root.configure(bg="#1e1e1e")
            self.root.resizable(False, False)
            self.build_tkinter_gui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def build_customtk_gui(self):
        header = ctk.CTkLabel(self.root, text=APP_TITLE, font=("Segoe UI", 22, "bold"))
        header.pack(pady=(20, 10))

        self.api_status_label = ctk.CTkLabel(self.root, text="Gemini not configured", font=("Segoe UI", 11))
        self.api_status_label.pack(pady=(0, 10))

        self.status_label = ctk.CTkLabel(self.root, text="Ready", font=("Segoe UI", 12))
        self.status_label.pack(pady=(0, 15))

        self.chat_box = ctk.CTkTextbox(self.root, width=480, height=360, corner_radius=12, fg_color="#2b2b2b", border_width=1)
        self.chat_box.pack(padx=10, pady=(0, 15))
        self.chat_box.configure(state="disabled")

        button_frame = ctk.CTkFrame(self.root, corner_radius=12, fg_color="#2b2b2b")
        button_frame.pack(fill="x", padx=10, pady=(0, 15))

        self.listen_button = ctk.CTkButton(button_frame, text="Start Listening", command=self.toggle_listening, width=240, corner_radius=12)
        self.listen_button.grid(row=0, column=0, padx=8, pady=10)

        exit_button = ctk.CTkButton(button_frame, text="Exit", command=self.on_close, fg_color="#c90000", hover_color="#ff0000", width=180, corner_radius=12)
        exit_button.grid(row=0, column=1, padx=8, pady=10)

        description = ctk.CTkLabel(self.root, text="Say commands like: open youtube, search google for..., what time is it, stop.", wraplength=500, font=("Segoe UI", 10), justify="center")
        description.pack(padx=10)

    def build_tkinter_gui(self):
        frame = tk.Frame(self.root, bg="#1e1e1e")
        frame.pack(fill="both", expand=True, padx=12, pady=12)

        header = tk.Label(frame, text=APP_TITLE, bg="#1e1e1e", fg="#ffffff", font=("Segoe UI", 22, "bold"))
        header.pack(pady=(10, 8))

        self.api_status_label = tk.Label(frame, text="Gemini not configured", bg="#1e1e1e", fg="#cccccc", font=("Segoe UI", 10))
        self.api_status_label.pack(pady=(0, 10))

        self.status_label = tk.Label(frame, text="Ready", bg="#1e1e1e", fg="#ffffff", font=("Segoe UI", 12))
        self.status_label.pack(pady=(0, 10))

        self.chat_box = tk.Text(frame, width=60, height=20, bg="#2b2b2b", fg="#f0f0f0", insertbackground="#ffffff", relief="flat")
        self.chat_box.pack(pady=(0, 12))
        self.chat_box.configure(state="disabled")

        button_frame = tk.Frame(frame, bg="#1e1e1e")
        button_frame.pack(pady=(0, 10))

        self.listen_button = tk.Button(button_frame, text="Start Listening", command=self.toggle_listening, width=12, bg="#3c3c3c", fg="#f8f8f2", activebackground="#505050", relief="flat")
        self.listen_button.grid(row=0, column=0, padx=6, pady=6)

        exit_button = tk.Button(button_frame, text="Exit", command=self.on_close, width=12, bg="#c90000", fg="#ffffff", activebackground="#ff0000", relief="flat")
        exit_button.grid(row=0, column=1, padx=6, pady=6)

        description = tk.Label(frame, text="Say commands like: open youtube, search google for..., what time is it, stop.", bg="#1e1e1e", fg="#cccccc", font=("Segoe UI", 10), wraplength=500, justify="center")
        description.pack(padx=10)

    def run(self):
        self.root.mainloop()

    def on_close(self):
        self.running = False
        self.is_listening = False
        self.speak("Goodbye. Closing Ultimate Assistant.")
        if self.root:
            self.root.quit()

    def toggle_listening(self):
        self.is_listening = not self.is_listening
        if self.is_listening:
            self.listen_button.configure(text="Stop Listening")
            self.update_status("Listening...")
            threading.Thread(target=self.run_assistant_loop, daemon=True).start()
        else:
            self.listen_button.configure(text="Start Listening")
            self.update_status("Paused")

    def run_assistant_loop(self):
        if not self.microphone:
            self.speak("No microphone is available. Please connect a microphone and restart the assistant.")
            self.update_status("No microphone")
            return

        while self.running and self.is_listening:
            self.update_status("Listening...")
            recognized_text = self.listen()
            if not self.running or not self.is_listening:
                break
            if not recognized_text:
                continue
            self.display_chat_message("You", recognized_text)
            command_handled = self.handle_command(recognized_text)
            if command_handled is False:
                break
            if command_handled is True:
                continue
            self.update_status("Sending to Gemini...")
            answer = self.ask_gemini(recognized_text)
            # ask_gemini returns a readable fallback message when unavailable
            if answer:
                self.display_chat_message("Assistant", answer)
                self.speak_full_response(answer)
            time.sleep(0.5)

    def listen(self):
        try:
            with self.microphone as source:
                # short recalibration to adapt to ambient noise before each listen
                try:
                    self.recognizer.adjust_for_ambient_noise(source, duration=0.6)
                except Exception as e:
                    self.print_debug(f"Ambient recalibration error: {e}")
                self.update_status("Recognizing...")
                audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=10)
            try:
                recognized = self.recognizer.recognize_google(audio)
                self.print_debug(f"Recognized speech: {recognized}")
                return recognized.strip()
            except sr.UnknownValueError:
                self.print_debug("Speech was unintelligible to the recognizer.")
                self.speak("I didn't hear that clearly. Please try again.")
                return None
            except sr.RequestError as exc:
                self.print_debug(f"Speech recognition request failed: {exc}")
                self.speak("The speech service is unavailable right now.")
                return None
        except sr.WaitTimeoutError:
            self.print_debug("Listening timed out.")
            return None
        except Exception as exc:
            self.print_debug(f"Listen error: {exc}")
            return None

    def speak(self, text):
        if not text:
            return
        self.update_status("Speaking...")
        self.display_chat_message("Assistant", text)
        print(f"Assistant: {text}")
        try:
            if self.tts_engine:
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            else:
                engine = pyttsx3.init(driverName='sapi5')
                engine.setProperty("rate", 170)
                engine.setProperty("volume", 1.0)
                voices = engine.getProperty('voices')
                if voices:
                    engine.setProperty('voice', voices[0].id)
                engine.say(text)
                engine.runAndWait()
        except Exception as exc:
            self.print_debug(f"TTS error: {exc}")
        finally:
            self.update_status("Ready")

    def handle_command(self, user_text):
        command = user_text.strip().lower()

        if command in ["stop", "exit", "goodbye"]:
            self.speak("Goodbye. I am stopping now.")
            self.running = False
            self.is_listening = False
            self.update_status("Stopped")
            return False

        if command.startswith("open youtube"):
            return self.open_url("https://www.youtube.com", "YouTube")
        if command.startswith("open google"):
            return self.open_url("https://www.google.com", "Google")
        if command.startswith("open github"):
            return self.open_url("https://www.github.com", "GitHub")
        if command.startswith("open gmail"):
            return self.open_url("https://mail.google.com", "Gmail")
        if command.startswith("search google for "):
            query = command.replace("search google for ", "", 1)
            return self.open_url(f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}", f"Google search for {query}")
        if command.startswith("search youtube for "):
            query = command.replace("search youtube for ", "", 1)
            return self.open_url(f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(query)}", f"YouTube search for {query}")
        if command.startswith("open notepad"):
            return self.launch_app(["notepad.exe"], "Notepad")
        if command.startswith("open calculator"):
            return self.launch_app(["calc.exe"], "Calculator")
        if command.startswith("open paint"):
            return self.launch_app(["mspaint.exe"], "Paint")
        if command.startswith("open chrome"):
            return self.launch_app(["cmd", "/c", "start", "chrome"], "Chrome")
        if command.startswith("open edge"):
            return self.launch_app(["cmd", "/c", "start", "msedge"], "Edge")
        if command.startswith("open vscode") or command.startswith("open visual studio code"):
            return self.launch_app(["cmd", "/c", "start", "code"], "Visual Studio Code")
        if "what time is it" in command or command.startswith("what time"):
            current_time = time.strftime("%I:%M %p")
            self.speak(f"The time is {current_time}")
            return True
        if "today" in command and "date" in command:
            current_date = time.strftime("%A, %B %d, %Y")
            self.speak(f"Today is {current_date}")
            return True
        if command == "what is today" or command == "what is today's date" or command == "what is todays date":
            current_date = time.strftime("%A, %B %d, %Y")
            self.speak(f"Today is {current_date}")
            return True

        return None

    def open_url(self, url, label):
        try:
            self.speak(f"Opening {label}.")
            webbrowser.open(url)
            return True
        except Exception as exc:
            self.print_debug(f"Failed to open URL {url}: {exc}")
            self.speak(f"I could not open {label}.")
            return True

    def launch_app(self, command, label):
        try:
            subprocess.Popen(command, shell=False)
            self.speak(f"Opening {label}.")
            return True
        except Exception as exc:
            self.print_debug(f"Failed to launch {label}: {exc}")
            try:
                subprocess.Popen("start " + command[-1], shell=True)
                self.speak(f"Opening {label}.")
                return True
            except Exception as inner_exc:
                self.print_debug(f"Secondary launch failed for {label}: {inner_exc}")
                self.speak(f"I could not open {label}.")
                return True

    def ask_gemini(self, user_text):
        # Handle missing SDK or API key once and return readable fallback text
        if not GEMINI_SDK_AVAILABLE:
            if not self.gemini_error_shown:
                self.gemini_error_shown = True
                self.print_debug("google-genai SDK is not installed.")
                self.update_status("Error")
                self.speak("Gemini Python SDK is missing. Please install google-genai.")
            return "Gemini SDK is missing."

        if not self.api_key:
            if not self.gemini_error_shown:
                self.gemini_error_shown = True
                self.print_debug("GEMINI_API_KEY is missing.")
                self.update_status("Error")
                self.speak("Gemini API key is not configured. Please set GEMINI_API_KEY in your environment.")
            return "Gemini API key is missing."

        if not self.gemini_available or not self.gemini_client:
            self.print_debug("Gemini client not available after startup checks.")
            return "Gemini is not available right now."

        # Try to call the SDK using common google.genai interfaces and fallback models
        try:
            client = self.gemini_client
            last_exception = None
            for model in GEMINI_MODEL_FALLBACKS:
                if not model:
                    continue
                self.print_debug(f"Trying Gemini model: {model}")
                response = None

                if hasattr(client, "chats") and hasattr(client.chats, "create"):
                    try:
                        chat = client.chats.create(model=model)
                        response = chat.send_message(user_text)
                    except Exception as e:
                        last_exception = e
                        self.print_debug(f"chat.send_message failed for {model}: {e}")
                        response = None

                if response is None and hasattr(client, "models") and hasattr(client.models, "generate_content"):
                    try:
                        response = client.models.generate_content(model=model, contents=[user_text])
                    except Exception as e:
                        last_exception = e
                        self.print_debug(f"models.generate_content failed for {model}: {e}")
                        response = None

                if response is None and hasattr(client, "responses") and hasattr(client.responses, "create"):
                    try:
                        response = client.responses.create(model=model, input=user_text)
                    except Exception as e:
                        last_exception = e
                        self.print_debug(f"responses.create fallback failed for {model}: {e}")
                        response = None

                if response is not None:
                    answer = self.parse_gemini_response(response)
                    if answer:
                        self.print_debug(f"Gemini succeeded with model {model}")
                        return answer
                    self.print_debug(f"Gemini returned empty response for model {model}")

                if last_exception is not None:
                    error_text = str(last_exception).lower()
                    if any(term in error_text for term in [
                        "unavailable",
                        "high demand",
                        "try again later",
                        "resource_exhausted",
                        "quota",
                        "rate limit",
                        "rate-limit",
                    ]):
                        self.print_debug(f"Model {model} unavailable or rate-limited, trying next fallback.")
                        continue
                    if "not found" in error_text or "404" in error_text:
                        self.print_debug(f"Model {model} unsupported for this endpoint, trying next fallback.")
                        continue
                    # if fatal or non-transient, stop trying other models
                    break

            if last_exception:
                self.print_debug(f"Gemini request failed after fallbacks: {last_exception}")
            return "Gemini is not available right now."
        except Exception as exc:
            self.print_debug(f"Gemini request failed: {exc}")
            return "Gemini is not available right now."

    def parse_gemini_response(self, response):
        if response is None:
            return None
        try:
            # Try several common response shapes
            # 1) response.output (string, list, or dict)
            if hasattr(response, "output"):
                out = response.output
                if isinstance(out, str):
                    return out
                if isinstance(out, list) and out:
                    first = out[0]
                    if isinstance(first, dict):
                        cont = first.get("content") or first.get("text")
                        if isinstance(cont, list) and cont:
                            item = cont[0]
                            if isinstance(item, dict) and "text" in item:
                                return item["text"]
                            if isinstance(item, str):
                                return item
                        if isinstance(cont, str):
                            return cont
                if isinstance(out, dict):
                    for key in ("text", "content"):
                        if key in out and isinstance(out[key], str):
                            return out[key]

            # 2) response.generations or response.candidates
            if hasattr(response, "generations"):
                gens = response.generations
                if isinstance(gens, list) and gens:
                    first = gens[0]
                    if isinstance(first, dict):
                        if "text" in first:
                            return first["text"]
                        if "content" in first and isinstance(first["content"], str):
                            return first["content"]

            # 3) dict-like responses
            if isinstance(response, dict):
                out = response.get("output") or response.get("response") or response.get("result")
                if isinstance(out, str):
                    return out
                if isinstance(out, dict):
                    for key in ("text", "content"):
                        if key in out and isinstance(out[key], str):
                            return out[key]

            # 4) candidates (common for models/chats responses)
            if hasattr(response, "candidates") and response.candidates:
                cand = response.candidates[0]
                # content may be structured; try common access patterns
                content = getattr(cand, "content", None) or (cand.get("content") if isinstance(cand, dict) else None)
                # content may have 'parts' or be a list
                if content:
                    # if content has parts attribute
                    if hasattr(content, "parts"):
                        parts = content.parts
                        texts = []
                        for p in parts:
                            if hasattr(p, "text"):
                                texts.append(p.text)
                            elif isinstance(p, dict) and "text" in p:
                                texts.append(p["text"])
                            elif isinstance(p, str):
                                texts.append(p)
                        if texts:
                            return "".join(texts)
                    # if content is list/dict
                    if isinstance(content, list) and content:
                        first = content[0]
                        if isinstance(first, dict) and "text" in first:
                            return first["text"]
                        if isinstance(first, str):
                            return first
                    if isinstance(content, str):
                        return content

            # 5) fallback to string representation
            try:
                return str(response)
            except Exception:
                return None
        except Exception as exc:
            self.print_debug(f"Failed to parse Gemini response: {exc}")
            return None

    def display_chat_message(self, speaker, message):
        if not self.chat_box:
            return
        if not message:
            return
        formatted = f"{speaker}: {message}\n\n"
        # prevent duplicate consecutive messages
        if formatted == self._last_displayed_message:
            return
        self._last_displayed_message = formatted
        if speaker.lower() == "assistant":
            # store raw last assistant text for save/play or test
            try:
                self._last_assistant_text = message
            except Exception:
                self._last_assistant_text = None
        # insert text
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", formatted)
        self.chat_box.see("end")
        self.chat_box.configure(state="disabled")

    def speak_full_response(self, text):
        if not text:
            return
        self.is_speaking = True
        self.update_status("Speaking...")
        try:
            # Keep one clear blocking TTS path for Gemini answers
            engine = pyttsx3.init(driverName='sapi5')
            engine.setProperty('rate', 170)
            engine.setProperty('volume', 1.0)
            voices = engine.getProperty('voices')
            if voices:
                engine.setProperty('voice', voices[0].id)
            # Split long answers into sentence-sized chunks for safety,
            # but speak them in order with one blocking runAndWait call.
            import re
            parts = re.split(r'(?<=[.!?])\s+', text.strip())
            if not parts:
                parts = [text]
            for part in parts:
                if part:
                    engine.say(part)
            engine.runAndWait()
        except Exception as exc:
            self.print_debug(f"Full-response TTS error: {exc}")
        finally:
            self.is_speaking = False
            self.update_status("Ready")

    def update_status(self, status_text):
        if self.status_label:
            if CUSTOM_TK_AVAILABLE:
                self.status_label.configure(text=status_text)
            else:
                self.status_label.configure(text=status_text)
        self.print_debug(f"Status: {status_text}")

    def update_api_status(self):
        if not GEMINI_SDK_AVAILABLE:
            status = "Gemini SDK missing"
        elif not self.api_key:
            status = "Gemini API key missing"
        elif not self.gemini_available:
            status = "Gemini init failed"
        else:
            status = "Gemini ready"
        if self.api_status_label:
            self.api_status_label.configure(text=status)

    def print_debug(self, message):
        print(f"[DEBUG] {message}")


if __name__ == "__main__":
    app = UltimateAssistantApp()
    app.run()
