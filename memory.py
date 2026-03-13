"""
memory.py — 基于 Markdown 草稿本的辩论内存管理

记录每轮辩论交锋点，供大模型发言前读取上下文。
"""

import asyncio
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ArgumentRecord:
    """图尔敏模型的一条论点记录"""
    round_num: int
    speaker: str          # 发言方：我方/对方 + 辩手编号
    claim: str            # 主张
    data: str             # 数据证据
    warrant: str          # 推理令牌
    rebuttal_point: str   # 可攻击的反驳点
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    is_refuted: bool = False  # 是否已被我方驳斥


class DebateMemory:
    """
    辩论内存管理器。
    
    使用 Markdown 草稿本格式存储交锋记录，
    每次 Agent 发言前调用 get_context_prompt() 注入到系统提示中。
    """

    def __init__(self, topic: str, our_side: str):
        self.topic = topic
        self.our_side = our_side
        self.opponent_side = "反方" if our_side == "正方" else "正方"
        self.records: list[ArgumentRecord] = []
        self.current_round = 0
        self.unfinished_point: Optional[str] = None  # 被打断时未说完的逻辑
        self._lock = asyncio.Lock()

    async def add_record(self, record: ArgumentRecord) -> None:
        """线程安全地添加一条论点记录"""
        async with self._lock:
            self.records.append(record)

    async def save_unfinished_point(self, interrupted_text: str) -> None:
        """保存被打断时未说完的论点，供下轮找回"""
        async with self._lock:
            self.unfinished_point = interrupted_text

    async def clear_unfinished_point(self) -> Optional[str]:
        """取出并清空未完成论点"""
        async with self._lock:
            point = self.unfinished_point
            self.unfinished_point = None
            return point

    def _render_markdown(self) -> str:
        """将内存渲染为 Markdown 草稿本格式"""
        lines = [
            f"# 辩论草稿本",
            f"**辩题：** {self.topic}",
            f"**我方立场：** {self.our_side}",
            f"**当前轮次：** 第 {self.current_round} 轮",
            "",
            "---",
            "",
        ]

        if self.unfinished_point:
            lines += [
                "## ⚠️ 上轮被打断的未完成论点（优先找回！）",
                f"> {self.unfinished_point}",
                "",
            ]

        if not self.records:
            lines.append("*（暂无交锋记录）*")
            return "\n".join(lines)

        # 按轮次分组展示
        rounds: dict[int, list[ArgumentRecord]] = {}
        for r in self.records:
            rounds.setdefault(r.round_num, []).append(r)

        for round_num, recs in sorted(rounds.items()):
            lines.append(f"## 第 {round_num} 轮交锋")
            for rec in recs:
                status = "✅ 已驳斥" if rec.is_refuted else "⏳ 待回应"
                lines += [
                    f"### [{rec.timestamp}] {rec.speaker} {status}",
                    f"- **主张：** {rec.claim}",
                    f"- **数据：** {rec.data}",
                    f"- **令牌：** {rec.warrant}",
                    f"- **可攻击点：** {rec.rebuttal_point}",
                    "",
                ]

        return "\n".join(lines)

    async def get_context_prompt(self) -> str:
        """
        生成注入到 LLM 系统提示中的上下文字符串。
        每次 Agent 发言前调用。
        """
        async with self._lock:
            scratchpad = self._render_markdown()

        return f"""
## 你的辩论内部草稿本（仅你可见，用于辅助决策）

{scratchpad}

---
**指令：** 在生成本轮发言前，请先：
1. 检查是否有"被打断的未完成论点"需要找回
2. 识别对方尚未被驳斥的论点（标记为 ⏳）
3. 基于以上信息生成你的回应，不要重复已经驳斥过的点
"""

    async def mark_as_refuted(self, claim_keyword: str) -> None:
        """将包含关键词的论点标记为已驳斥"""
        async with self._lock:
            for rec in self.records:
                if claim_keyword in rec.claim and not rec.is_refuted:
                    rec.is_refuted = True
                    break

    def increment_round(self) -> int:
        self.current_round += 1
        return self.current_round

    def export_markdown(self) -> str:
        """导出完整的 Markdown 草稿本内容"""
        return self._render_markdown()
