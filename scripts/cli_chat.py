#!/usr/bin/env python3
"""
Xcel RAG — Terminal Chat Interface
Interactive command-line client for the Xcel GenAI Microservice.

Connects to `POST /api/v1/generate` to provide grounded multi-modal RAG responses
(PDF + CSV) with citations, conversation history, and local Ollama inference.
"""

import os
import sys
import uuid
import argparse
from typing import List, Dict, Any, Optional

# Attempt to load python-dotenv if installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import httpx

# ANSI Color Codes for Terminal Styling
class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    ITALIC = "\033[3m"
    UNDERLINE = "\033[4m"

    # Foreground colors
    BLACK = "\033[30m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"

    # Bright foreground
    BRIGHT_CYAN = "\033[96m"
    BRIGHT_GREEN = "\033[92m"
    BRIGHT_YELLOW = "\033[93m"
    BRIGHT_BLUE = "\033[94m"
    BRIGHT_MAGENTA = "\033[95m"

# Disable colors if terminal does not support them or NO_COLOR is set
if not sys.stdout.isatty() or os.getenv("NO_COLOR"):
    for attr in dir(Colors):
        if not attr.startswith("__"):
            setattr(Colors, attr, "")


class XcelTerminalChat:
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        scope: str = "hybrid",
        top_k: int = 8,
        timeout: float = 60.0
    ):
        resolved_url = base_url or os.getenv("XCEL_API_URL") or os.getenv("BACKEND_URL") or "http://localhost:8001"
        self.base_url = resolved_url.rstrip("/")
        self.api_key = api_key or os.getenv("GENAI_SERVICE_KEY") or os.getenv("XCEL_API_KEY") or os.getenv("SERVICE_API_KEY")
        self.scope = scope
        self.top_k = top_k
        self.timeout = timeout

        self.conversation_id: str = f"conv_{uuid.uuid4().hex[:12]}"
        self.conversation_history: List[Dict[str, str]] = []

    def get_headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        if self.api_key:
            headers["X-Service-Auth"] = self.api_key
            headers["X-API-Key"] = self.api_key
        return headers

    def check_health(self) -> Optional[Dict[str, Any]]:
        """Verify microservice connectivity and retrieve system status."""
        health_url = f"{self.base_url}/api/v1/health"
        try:
            with httpx.Client(timeout=5.0) as client:
                res = client.get(health_url, headers=self.get_headers())
                if res.status_code == 200:
                    return res.json()
        except Exception:
            return None
        return None

    def print_banner(self):
        print(f"{Colors.BRIGHT_CYAN}{Colors.BOLD}")
        print("=" * 68)
        print("         XCEL RAG — LOCAL GENAI TERMINAL CHAT CLIENT")
        print("=" * 68)
        print(f"{Colors.RESET}")
        print(f" {Colors.DIM}Microservice Target:{Colors.RESET}  {Colors.BOLD}{self.base_url}{Colors.RESET}")
        print(f" {Colors.DIM}Retrieval Scope:{Colors.RESET}      {Colors.CYAN}{self.scope}{Colors.RESET} (top_k={self.top_k})")
        print(f" {Colors.DIM}Conversation ID:{Colors.RESET}      {Colors.YELLOW}{self.conversation_id}{Colors.RESET}")

        # Verify health
        health = self.check_health()
        if health:
            model = health.get("configured_model", "qwen2.5:7b")
            ollama_ok = health.get("ollama_connected", False)
            docs_count = health.get("total_documents", 0)
            vs_stats = health.get("vector_store", {}).get("stats", {})
            csv_count = vs_stats.get("csv_records", 0)
            pdf_count = vs_stats.get("pdf_documents", 0)

            ollama_status = f"{Colors.GREEN}Connected{Colors.RESET}" if ollama_ok else f"{Colors.RED}Disconnected{Colors.RESET}"
            print(f" {Colors.DIM}Backend Status:{Colors.RESET}       {Colors.GREEN}Online (v{health.get('version', '2.0.0')}){Colors.RESET}")
            print(f" {Colors.DIM}Ollama LLM:{Colors.RESET}           {Colors.BOLD}{model}{Colors.RESET} [{ollama_status}]")
            print(f" {Colors.DIM}Indexed Knowledge:{Colors.RESET}    {Colors.WHITE}{docs_count} documents ({csv_count:,} CSV records, {pdf_count} PDF chunks){Colors.RESET}")
        else:
            print(f" {Colors.DIM}Backend Status:{Colors.RESET}       {Colors.YELLOW}Offline / Unreachable{Colors.RESET}")
            print(f" {Colors.RED}Warning: Could not reach {self.base_url}. Ensure the server is started:{Colors.RESET}")
            print(f"          {Colors.DIM}PYTHONPATH=backend uvicorn app.main:app --port 8001{Colors.RESET}")

        print(f"{Colors.DIM}" + "-" * 68 + f"{Colors.RESET}")
        print(f" Type {Colors.BOLD}/help{Colors.RESET} for commands or {Colors.BOLD}/exit{Colors.RESET} to quit.")
        print(f"{Colors.DIM}" + "=" * 68 + f"{Colors.RESET}\n")

    def print_help(self):
        print(f"\n{Colors.BOLD}Available Commands:{Colors.RESET}")
        print(f"  {Colors.CYAN}/help{Colors.RESET}                 Show this help manual")
        print(f"  {Colors.CYAN}/clear{Colors.RESET}                Clear conversation history and reset session ID")
        print(f"  {Colors.CYAN}/status{Colors.RESET}               Check microservice health and knowledge base statistics")
        print(f"  {Colors.CYAN}/scope [hybrid|pdf|csv]{Colors.RESET} Change retrieval scope filter")
        print(f"  {Colors.CYAN}/history{Colors.RESET}              View conversation turns recorded in the current session")
        print(f"  {Colors.CYAN}/exit{Colors.RESET} or {Colors.CYAN}/quit{Colors.RESET}         Exit the chat client\n")

    def print_status(self):
        print(f"\n{Colors.DIM}Checking service health at {self.base_url}...{Colors.RESET}")
        health = self.check_health()
        if not health:
            print(f"{Colors.RED}❌ Backend service is unreachable at {self.base_url}{Colors.RESET}")
            print(f"   Start the backend with: {Colors.DIM}PYTHONPATH=backend uvicorn app.main:app --port 8000{Colors.RESET}\n")
            return

        print(f"{Colors.GREEN}✓ Service Online:{Colors.RESET} {health.get('service')} (version {health.get('version')})")
        print(f"  - Active LLM Provider:  {health.get('llm_provider')} ({health.get('configured_model')})")
        print(f"  - Ollama Daemon:        {'Connected' if health.get('ollama_connected') else 'DISCONNECTED'}")
        print(f"  - Embedding Model:      {health.get('embedding_model')}")
        print(f"  - Service Auth Enabled: {health.get('auth_enabled')}")
        print(f"  - Registered Documents: {health.get('total_documents')}")
        vs_stats = health.get('vector_store', {}).get('stats', {})
        for col, count in vs_stats.items():
            print(f"    * {col}: {count:,} items")
        print(f"  - Session Turns:        {len(self.conversation_history) // 2}\n")

    def clear_history(self):
        self.conversation_history.clear()
        self.conversation_id = f"conv_{uuid.uuid4().hex[:12]}"
        print(f"{Colors.GREEN}✓ Conversation history cleared. New session initialized: {self.conversation_id}{Colors.RESET}\n")

    def show_history(self):
        if not self.conversation_history:
            print(f"{Colors.DIM}Conversation history is currently empty.{Colors.RESET}\n")
            return

        print(f"\n{Colors.BOLD}Current Conversation History ({self.conversation_id}):{Colors.RESET}")
        for idx, turn in enumerate(self.conversation_history, start=1):
            role_badge = f"{Colors.CYAN}User{Colors.RESET}" if turn["role"] == "user" else f"{Colors.BRIGHT_GREEN}Assistant{Colors.RESET}"
            content_preview = turn["content"][:120].replace("\n", " ")
            if len(turn["content"]) > 120:
                content_preview += "..."
            print(f"  [{idx}] {role_badge}: {content_preview}")
        print()

    def send_message(self, user_message: str):
        endpoint = f"{self.base_url}/api/v1/generate"
        req_id = f"req_{uuid.uuid4().hex[:12]}"

        payload = {
            "request_id": req_id,
            "conversation_id": self.conversation_id,
            "message": user_message,
            "conversation_history": list(self.conversation_history),
            "top_k": self.top_k,
            "scope": self.scope
        }

        print(f"\n{Colors.DIM}Thinking and retrieving knowledge...{Colors.RESET}", end="\r", flush=True)

        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.post(endpoint, json=payload, headers=self.get_headers())
                # Clear the thinking line
                print(" " * 50, end="\r", flush=True)

                if res.status_code == 200:
                    data = res.json()
                    self._display_response(data, user_message)
                else:
                    self._handle_http_error(res)

        except httpx.ConnectError:
            print(" " * 50, end="\r", flush=True)
            print(f"{Colors.RED}❌ Connection Error: Unable to reach {self.base_url}{Colors.RESET}")
            print(f"   Please verify that the FastAPI backend is running.")
            print(f"   {Colors.DIM}Command: PYTHONPATH=backend uvicorn app.main:app --host 0.0.0.0 --port 8001{Colors.RESET}\n")
        except httpx.TimeoutException:
            print(" " * 50, end="\r", flush=True)
            print(f"{Colors.RED}⏱️  Timeout Error: The model request exceeded {self.timeout}s.{Colors.RESET}")
            print(f"   The local Ollama model may be initializing or handling a heavy context.\n")
        except Exception as e:
            print(" " * 50, end="\r", flush=True)
            print(f"{Colors.RED}❌ Unexpected Client Error: {str(e)}{Colors.RESET}\n")

    def _display_response(self, data: Dict[str, Any], user_message: str):
        answer = data.get("content") or data.get("response") or data.get("answer") or "No answer synthesized."
        sources = data.get("sources") or []
        usage = data.get("usage") or {}
        model = data.get("model_version") or data.get("model", "qwen2.5:7b")
        ret_meta = data.get("retrieval_metadata") or {}
        latency_ms = ret_meta.get("latency_ms", 0)

        # 1. Print Assistant Header & Answer
        print(f"{Colors.BRIGHT_GREEN}{Colors.BOLD}Assistant ({model}):{Colors.RESET}")
        print(f"{answer.strip()}\n")

        # 2. Print Citations if present
        if sources:
            print(f"{Colors.BOLD}{Colors.CYAN}Sources & Citations:{Colors.RESET}")
            for idx, src in enumerate(sources, start=1):
                stype = src.get("source_type", "doc").upper()
                fname = src.get("file_name", "unknown")
                score = src.get("score")
                score_str = f"{round(score * 100, 1)}%" if score is not None else "N/A"

                details = []
                if src.get("page"):
                    details.append(f"Page {src['page']}")
                if src.get("row"):
                    details.append(f"Row {src['row']}")
                details_str = f" ({', '.join(details)})" if details else ""

                type_badge = f"{Colors.YELLOW}[{stype}]{Colors.RESET}" if stype == "CSV" else f"{Colors.BLUE}[{stype}]{Colors.RESET}"
                print(f"  {idx}. {type_badge} {Colors.BOLD}{fname}{Colors.RESET}{details_str} — {Colors.DIM}Match: {score_str}{Colors.RESET}")

                snippet = src.get("snippet", "").strip().replace("\n", " ")
                if snippet:
                    if len(snippet) > 130:
                        snippet = snippet[:127] + "..."
                    print(f"     {Colors.DIM}\"{snippet}\"{Colors.RESET}")
            print()

        # 3. Print Token Usage and Latency metrics
        in_tok = usage.get("input_tokens", 0)
        out_tok = usage.get("output_tokens", 0)
        latency_str = f"{latency_ms / 1000:.2f}s" if latency_ms else "N/A"
        print(f"{Colors.DIM}Stats: {in_tok} prompt tokens | {out_tok} completion tokens | Latency: {latency_str}{Colors.RESET}")
        print(f"{Colors.DIM}" + "-" * 68 + f"{Colors.RESET}\n")

        # 4. Record to session conversation history
        self.conversation_history.append({"role": "user", "content": user_message})
        self.conversation_history.append({"role": "assistant", "content": answer})

    def _handle_http_error(self, res: httpx.Response):
        status = res.status_code
        try:
            err_json = res.json()
            err_detail = err_json.get("error", {})
            if isinstance(err_detail, dict):
                code = err_detail.get("code", "ERROR")
                message = err_detail.get("message", res.text)
            else:
                code = err_json.get("detail", {}).get("code", "ERROR") if isinstance(err_json.get("detail"), dict) else "ERROR"
                message = err_json.get("detail", {}).get("message", res.text) if isinstance(err_json.get("detail"), dict) else str(err_json.get("detail", res.text))
        except Exception:
            code = f"HTTP_{status}"
            message = res.text

        print(f"{Colors.RED}❌ Server Error [{status} - {code}]:{Colors.RESET}")
        print(f"   {message}\n")

        if status == 401:
            print(f"   {Colors.YELLOW}Hint: Set XCEL_API_KEY or SERVICE_API_KEY if server authentication is enabled.{Colors.RESET}\n")
        elif status == 502:
            print(f"   {Colors.YELLOW}Hint: Ensure Ollama is running locally with `ollama serve` and model `qwen2.5:7b` is pulled.{Colors.RESET}\n")

    def run(self):
        self.print_banner()

        while True:
            try:
                prompt_label = f"{Colors.BRIGHT_CYAN}{Colors.BOLD}You{Colors.RESET} > "
                user_input = input(prompt_label).strip()

                if not user_input:
                    continue

                # Handle slash commands
                if user_input.startswith("/"):
                    cmd_parts = user_input.split(maxsplit=1)
                    cmd = cmd_parts[0].lower()
                    arg = cmd_parts[1].strip() if len(cmd_parts) > 1 else ""

                    if cmd in ["/exit", "/quit", "/q"]:
                        print(f"{Colors.DIM}Exiting Xcel Chat. Goodbye!{Colors.RESET}")
                        break
                    elif cmd in ["/help", "/h", "/?"]:
                        self.print_help()
                    elif cmd in ["/clear", "/reset", "/c"]:
                        self.clear_history()
                    elif cmd in ["/status", "/info"]:
                        self.print_status()
                    elif cmd in ["/history", "/hist"]:
                        self.show_history()
                    elif cmd in ["/scope"]:
                        if arg.lower() in ["hybrid", "pdf", "csv"]:
                            self.scope = arg.lower()
                            print(f"{Colors.GREEN}✓ Retrieval scope set to: {self.scope}{Colors.RESET}\n")
                        else:
                            print(f"{Colors.RED}Invalid scope '{arg}'. Choose from: hybrid, pdf, csv{Colors.RESET}\n")
                    else:
                        print(f"{Colors.RED}Unknown command: {cmd}. Type /help for assistance.{Colors.RESET}\n")
                    continue

                # Normal question
                self.send_message(user_input)

            except (KeyboardInterrupt, EOFError):
                print(f"\n{Colors.DIM}Session interrupted. Exiting...{Colors.RESET}")
                break


def main():
    parser = argparse.ArgumentParser(
        description="Xcel RAG — Terminal Chat Interface",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--url",
        default=os.getenv("XCEL_API_URL") or os.getenv("BACKEND_URL") or "http://localhost:8001",
        help="FastAPI backend URL (or set XCEL_API_URL / BACKEND_URL)"
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("XCEL_API_KEY") or os.getenv("SERVICE_API_KEY"),
        help="Internal service authentication key (or set XCEL_API_KEY / SERVICE_API_KEY)"
    )
    parser.add_argument(
        "--scope",
        default="hybrid",
        choices=["hybrid", "pdf", "csv"],
        help="Default retrieval scope filter"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Number of context chunks to retrieve"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Request timeout in seconds"
    )

    args = parser.parse_args()

    client = XcelTerminalChat(
        base_url=args.url,
        api_key=args.api_key,
        scope=args.scope,
        top_k=args.top_k,
        timeout=args.timeout
    )
    client.run()


if __name__ == "__main__":
    main()
