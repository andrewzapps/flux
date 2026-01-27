from dataclasses import dataclass, field
from typing import Dict, Literal
import time


@dataclass
class TraceEvent:
    type: Literal["plan", "action", "validate", "retry", "final"]
    message: str
    metadata: Dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    
    def __post_init__(self):
        if len(self.message) > 200:
            self.message = self.message[:197] + "..."


def render_trace(event: TraceEvent) -> str:
    type_prefix = {
        "plan": "[plan]",
        "action": "[action]",
        "validate": "[ok]",
        "retry": "[retry]",
        "final": "[done]"
    }
    
    prefix = type_prefix.get(event.type, "")
    msg = f"{prefix} {event.message}".strip()
    
    if event.metadata:
        parts = []
        for key, value in sorted(event.metadata.items()):
            if isinstance(value, (int, float, str)):
                parts.append(f"{key}={value}")
        if parts:
            msg += f" ({', '.join(parts)})"
    
    return msg
