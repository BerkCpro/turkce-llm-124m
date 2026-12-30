"""KV-Cache + Repetition Penalty + Güvenli Tool Calling Inference Motoru."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from src.chat_format import DEFAULT_SYSTEM_PROMPT, build_inference_prompt_ids, get_special_ids
from src.checkpoint import load_checkpoint
from src.model import ModelConfig, TurkishGPT
from src.tools import TOOL_CALL_RE, execute_tool


@dataclass
class GenerationResult:
    reply: str
    raw_trace: str
    tool_events: list[dict[str, str]]
    generated_tokens: int


class TurkishChatEngine:
    """Eğitilmiş (Base veya SFT) TurkishGPT modeli üzerinde KV-cache + tool calling yürütür."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        tokenizer_path: Path | str = "tokenizer/tokenizer.json",
        model_config_path: Path | str = "configs/model_124m.json",
        device: str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.sp = get_special_ids(self.tokenizer)

        ckpt_path = Path(checkpoint_path)
        payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        if "model_config" in payload:
            self.cfg = ModelConfig(**payload["model_config"])
        else:
            self.cfg = ModelConfig.from_json(model_config_path)

        self.model = TurkishGPT(self.cfg).to(self.device)
        load_checkpoint(ckpt_path, self.model, device=self.device, restore_rng=False)
        if dtype is not None:
            self.model = self.model.to(dtype=dtype)
        self.model.eval()

    @torch.no_grad()
    def complete_base(
        self,
        prompt: str,
        max_new_tokens: int = 96,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
    ) -> str:
        """Base model metin tamamlama modu."""
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=[self.sp["<|eos|>"], self.sp["<|end|>"]],
            use_kv_cache=True,
        )
        return self.tokenizer.decode(out[0].tolist(), skip_special_tokens=True)

    @torch.no_grad()
    def chat(
        self,
        history: list[dict[str, str]],
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_new_tokens: int = 160,
        temperature: float = 0.6,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        enable_tools: bool = True,
        max_tool_steps: int = 2,
    ) -> GenerationResult:
        """SFT sohbet modu; `<tool>...</tool>` yakalarsa güvenli AST runtime'ı çalıştırıp devam eder."""
        prompt_ids = build_inference_prompt_ids(self.tokenizer, history, system_prompt=system_prompt)
        # Uzun sohbetlerde max_seq_len sınırı aşılmasın diye baştan kırp
        max_prompt = self.cfg.max_seq_len - max_new_tokens - 32
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]

        current_ids = list(prompt_ids)
        tool_events: list[dict[str, str]] = []
        total_gen = 0
        raw_parts: list[str] = []

        stop_ids = [self.sp["<|end|>"], self.sp["<|eos|>"]]
        if enable_tools:
            stop_ids.append(self.sp["</tool>"])

        for _ in range(max_tool_steps + 1):
            remaining = max_new_tokens - total_gen
            if remaining <= 0:
                break

            idx = torch.tensor([current_ids], dtype=torch.long, device=self.device)
            out = self.model.generate(
                idx,
                max_new_tokens=remaining,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop_token_ids=stop_ids,
                use_kv_cache=True,
            )
            new_ids = out[0].tolist()[len(current_ids) :]
            total_gen += len(new_ids)
            current_ids.extend(new_ids)
            chunk_text = self.tokenizer.decode(new_ids, skip_special_tokens=False)
            raw_parts.append(chunk_text)

            if enable_tools and new_ids and new_ids[-1] == self.sp["</tool>"]:
                m = TOOL_CALL_RE.search(chunk_text)
                if m:
                    call_expr = m.group(1).strip()
                    result_str = execute_tool(call_expr)
                    tool_events.append({"call": call_expr, "result": result_str})
                    injected = f"<result>{result_str}</result>"
                    raw_parts.append(injected)
                    current_ids.extend(self.tokenizer.encode(injected, add_special_tokens=False).ids)
                    continue
            break

        raw_trace = "".join(raw_parts)
        # Kullanıcıya gösterilecek temiz cevap (son <result> sonrası veya tüm metin)
        clean_reply = raw_trace
        if "</result>" in clean_reply:
            clean_reply = clean_reply.split("</result>")[-1]
        for tok in ("<|end|>", "<|eos|>", "<|pad|>", "<|bos|>", "<|assistant|>"):
            clean_reply = clean_reply.replace(tok, "")
        clean_reply = clean_reply.strip()

        return GenerationResult(
            reply=clean_reply,
            raw_trace=raw_trace,
            tool_events=tool_events,
            generated_tokens=total_gen,
        )
