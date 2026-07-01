"""
daeg/psyche.py — DAEG PSYCHE

PsycheDAEG: третий уровень DAEG-фреймворка.

Математическая модель психики как динамического поля,
интегрированная с DAEG RESONANT.

Три уровня одной системы:
    Уровень 1 — DAEG PURE/HYBRID   — механика (обновление весов)
    Уровень 2 — DAEG RESONANT      — контекст (память входов)
    Уровень 3 — DAEG PSYCHE        — сознание (динамика состояния)

Соответствие:
    PsycheHypernetwork.Ψ      ↔  веса модели θ
    PsycheHypernetwork.S      ↔  входной батч x_t
    PsycheHypernetwork.C      ↔  confidence в DAEG
    PsycheHypernetwork.Ê      ↔  STATE_DAMPING (непрерывный)
    PsycheHypernetwork.R_t    ↔  k(x_t, x_ref) · g_daeg
    PsycheHypernetwork.M̂     ↔  DAEGMemory

Copyright 2026 Павлов Кирилл Леонидович
"""

from __future__ import annotations

import math
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


# ══════════════════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class PsycheConfig:
    """
    Конфигурация модели психики.

    Параметры
    ----------
    dim : int
        Размерность пространства состояний (когнитивные + эмоциональные + телесные).
    dt : float
        Шаг дискретного времени.
    omega : float
        Частота базового осциллятора (гармонический потенциал).
    gamma : float
        Сила нелинейного самовзаимодействия.
    eta : float
        Скорость обновления памяти (EMA коэффициент).
    tau_memory : float
        Постоянная времени памяти (глубина следов).
    rho : float
        Коэффициент резонанса (интенсивность удержания).
    lambda_res : float
        Сила возврата к опорному состоянию.
    sigma : float
        Ширина гауссова ядра сходства.
    noise_scale : float
        Масштаб стохастического шума (свобода системы).
    daeg_integration : bool
        Если True — g_daeg из DAEG pipeline масштабирует резонанс.
    """
    dim:             int   = 10
    dt:              float = 0.1
    omega:           float = 0.5
    gamma:           float = 1.0
    eta:             float = 0.05
    tau_memory:      float = 10.0
    rho:             float = 0.1
    lambda_res:      float = 0.5
    sigma:           float = 0.8
    noise_scale:     float = 0.02
    daeg_integration: bool = True


# ══════════════════════════════════════════════════════════════════════════════
# ЯДРО: PSYCHE HYPERNETWORK
# ══════════════════════════════════════════════════════════════════════════════

class PsycheHypernetwork:
    """
    Психика как гиперсеть с сознанием, ощущениями и мыслями.

    Полная система уравнений:
        (1) Ψ_{t+1} = Û_t Ψ_t + ξ_t + R_t
        (2) Ê_t     = α·A_t + β·V_t + γ·D_t
        (3) M̂_{t+1} = (1-η)·M̂_t + η·|Ψ_t⟩⟨Ψ_t|
        (4) C_t     = ‖Ψ_t‖² - 1
        (5) Ощущение_t = ⟨S_t|Ψ_t⟩ · e^{iφ(A_t)}
        (6) Мысль_t  = Ψ_t ⊗ M_t ⊙ P_t
    """

    def __init__(self, config: PsycheConfig):
        self.cfg  = config
        self.dim  = config.dim

        # Состояние Ψ (когнитивное + эмоциональное + телесное)
        self.state    = np.random.randn(self.dim) * 0.1
        self.state    = np.clip(self.state, -1, 1)
        self.ref_state = self.state.copy()

        # Память M̂
        self.memory = deque(maxlen=100)
        self.memory.append(self.state.copy())

        # История
        self.history              = []
        self.consciousness_history = []
        self.emotion_history       = []

        self.step_count = 0

        # Телеметрия для интеграции с DAEG
        self.last_g_daeg:    float = 1.0
        self.last_kernel:    float = 1.0
        self.last_hamiltonian: float = 0.0

    # ── Гамильтониан ──────────────────────────────────────────────────────────
    def _hamiltonian(self) -> float:
        """
        Эффективный гамильтониан H = H_0 + V.

        H_0 = 0.5·‖∇Ψ‖² + 0.5·ω²·‖Ψ‖²  (гармонический осциллятор)
        V   = γ · Σ Ψ_i³                  (нелинейность)
        """
        s  = self.state
        H0 = (0.5 * np.sum(np.gradient(s) ** 2)
              + 0.5 * self.cfg.omega ** 2 * np.sum(s ** 2))
        V  = self.cfg.gamma * np.sum(s ** 3)
        return float(H0 + V)

    # ── Эмоция ────────────────────────────────────────────────────────────────
    def _emotion(self) -> Dict[str, float]:
        """
        Трёхмерное эмоциональное пространство (A, V, D).

        A — валентность  (приятно / неприятно)
        V — возбуждение  (интенсивность)
        D — драйв        (побуждение к действию)

        Базовые эмоции:
            A>0, V>0, D>0 → радость
            A<0, V>0, D>0 → гнев
            A<0, V<0, D<0 → апатия
            A<0, V>0, D<0 → страх
        """
        s = self.state
        A = float(np.tanh(np.dot(s, np.ones_like(s)) / self.dim))
        V = float(np.linalg.norm(s) / np.sqrt(self.dim))
        D = float(np.tanh(np.linalg.norm(s - self.ref_state)))
        return {"valence": A, "arousal": V, "drive": D}

    # ── Сознание ──────────────────────────────────────────────────────────────
    def _consciousness(self) -> float:
        """
        C = ‖Ψ‖² - 1

        C > 0 : состояние выделено (осознанность)
        C ≈ 0 : растворено в фоне (поток, медитация)
        C < 0 : подавлено (стресс, усталость)
        """
        return float(np.linalg.norm(self.state) ** 2 - 1.0)

    # ── Резонанс ──────────────────────────────────────────────────────────────
    def _resonance(self, g_daeg: float = 1.0) -> np.ndarray:
        """
        R_t = ρ · λ · g_daeg · k(Ψ_t, Ψ_ref) · (Ψ_ref - Ψ_t)

        g_daeg — скаляр из DAEG pipeline (если интегрирован).
        k      — гауссово ядро сходства состояний.
        """
        diff    = self.ref_state - self.state
        dist_sq = float(np.linalg.norm(self.state - self.ref_state) ** 2)
        kernel  = math.exp(-dist_sq / (2.0 * self.cfg.sigma ** 2))
        self.last_kernel = kernel
        return self.cfg.rho * self.cfg.lambda_res * g_daeg * kernel * diff

    # ── Один шаг эволюции ─────────────────────────────────────────────────────
    def step(
        self,
        stimulus:  Optional[np.ndarray] = None,
        g_daeg:    float = 1.0,
    ) -> Dict:
        """
        Один шаг эволюции психики.

        Параметры
        ----------
        stimulus : np.ndarray, optional
            Внешний сигнал S_t (размерность dim).
        g_daeg : float
            Скаляр DAEG pipeline. При интеграции с ResonantDAEG
            передавать optimizer.g_daeg после каждого шага.
        """
        self.step_count += 1
        self.last_g_daeg = g_daeg

        # 1. Ощущение: S · Ψ · e^{iφ}
        if stimulus is not None:
            proj    = np.dot(stimulus, self.state)
            feeling = proj * math.cos(float(np.linalg.norm(self.state)))
            self.state += self.cfg.dt * 0.5 * feeling * stimulus / (self.dim + 1e-8)

        # 2. Гамильтониан + эволюция
        H = self._hamiltonian()
        self.last_hamiltonian = H
        gradient = np.gradient(self.state)
        noise    = np.random.randn(self.dim) * self.cfg.noise_scale
        self.state += self.cfg.dt * (gradient + noise)

        # 3. Резонанс (с g_daeg если включена интеграция)
        _g = g_daeg if self.cfg.daeg_integration else 1.0
        self.state += self.cfg.dt * self._resonance(_g)

        # 4. Ограничение
        self.state = np.clip(self.state, -2, 2)

        # 5. Эмоция
        emotion = self._emotion()
        self.emotion_history.append(emotion)

        # 6. Сознание
        consciousness = self._consciousness()
        self.consciousness_history.append(consciousness)

        # 7. Память + обновление опоры
        self.memory.append(self.state.copy())
        self.ref_state = ((1 - self.cfg.eta) * self.ref_state
                          + self.cfg.eta * self.state)

        # 8. Мысль: Ψ ⊗ M ⊙ P
        if len(self.memory) > 10:
            mem_array  = np.array(self.memory)[-10:]
            memory_avg = np.mean(mem_array, axis=0)
            thought    = self.state * memory_avg
        else:
            thought = self.state.copy()

        # 9. История
        record = {
            'state':         self.state.copy(),
            'thought':       thought,
            'consciousness': consciousness,
            'emotion':       emotion,
            'hamiltonian':   H,
            'g_daeg':        g_daeg,
            'kernel':        self.last_kernel,
        }
        self.history.append(record)

        return record

    # ── DAEG совместимость ────────────────────────────────────────────────────
    def daeg_confidence(self) -> float:
        """
        Перевести сознание C в confidence для DAEG pipeline.

        C > 0 → confidence высокая
        C < 0 → confidence низкая
        """
        C = self._consciousness()
        return float(max(0.01, min(1.0, 0.5 + 0.5 * math.tanh(C))))

    def daeg_state_signal(self) -> str:
        """
        Перевести трёхмерную эмоцию в DAEG-состояние.

        Соответствие:
            радость  → PRIDE
            гнев     → OVER
            апатия   → FOOL
            страх    → UNCERT
            спокойствие → BALANCE
        """
        e = self._emotion()
        A, V, D = e['valence'], e['arousal'], e['drive']
        if A > 0.3 and V > 0.4 and D > 0.3:
            return "PRIDE"
        if A < -0.2 and V > 0.5 and D > 0.3:
            return "OVER"
        if A < -0.2 and V < 0.3 and D < 0.1:
            return "FOOL"
        if A < -0.1 and V > 0.4 and D < 0.0:
            return "UNCERT"
        if abs(A) < 0.2 and abs(D) < 0.2:
            return "BALANCE"
        return "LEARN"

    def summary(self) -> str:
        e    = self.emotion_history[-1] if self.emotion_history else {}
        C    = self.consciousness_history[-1] if self.consciousness_history else 0.0
        state_name = self.daeg_state_signal()
        return (
            f"\n=== DAEG PSYCHE — шаг {self.step_count} ===\n"
            f"Состояние: {state_name}\n"
            f"Сознание C: {C:+.4f}  "
            f"({'выделено' if C > 0 else 'растворено' if abs(C) < 0.1 else 'подавлено'})\n"
            f"Эмоция: A={e.get('valence',0):+.2f}  "
            f"V={e.get('arousal',0):.2f}  D={e.get('drive',0):+.2f}\n"
            f"Гамильтониан: {self.last_hamiltonian:.4f}\n"
            f"Ядро резонанса: {self.last_kernel:.4f}\n"
            f"g_daeg: {self.last_g_daeg:.4f}\n"
            f"Глубина памяти: {len(self.memory)}\n"
        )

    # ── Персистентность ───────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        """
        Сохранить состояние психики в JSON файл.
        Сохраняет: state, ref_state, memory (последние 20),
                   consciousness_history/emotion_history (последние 100),
                   step_count.
        """
        import json
        data = {
            'state':                 self.state.tolist(),
            'ref_state':              self.ref_state.tolist(),
            'memory':                 [m.tolist() for m in list(self.memory)[-20:]],
            'consciousness_history':  self.consciousness_history[-100:],
            'emotion_history':        self.emotion_history[-100:],
            'step_count':             self.step_count,
            'dim':                    self.dim,
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str, config: Optional['PsycheConfig'] = None) -> 'PsycheHypernetwork':
        """Загрузить состояние из JSON файла, созданного save()."""
        import json
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if config is None:
            config = PsycheConfig(dim=data['dim'])

        psyche = cls(config)
        psyche.state      = np.array(data['state'])
        psyche.ref_state  = np.array(data['ref_state'])
        psyche.memory     = deque(
            [np.array(m) for m in data['memory']], maxlen=100)
        psyche.consciousness_history = data['consciousness_history']
        psyche.emotion_history       = data['emotion_history']
        psyche.step_count            = data['step_count']
        return psyche

    # ── Визуализация (без matplotlib-зависимости) ────────────────────────────
    def plot_history(self) -> Dict:
        """
        Вернуть историю в виде словаря для визуализации сторонними средствами.
        """
        n = len(self.history)
        return {
            'steps':         list(range(1, n + 1)),
            'consciousness': [h['consciousness'] for h in self.history],
            'valence':       [h['emotion']['valence']  for h in self.history],
            'arousal':       [h['emotion']['arousal']  for h in self.history],
            'drive':         [h['emotion']['drive']    for h in self.history],
            'hamiltonian':   [h['hamiltonian']  for h in self.history],
            'g_daeg':        [h['g_daeg']       for h in self.history],
            'kernel':        [h.get('kernel', 1.0) for h in self.history],
        }


# ══════════════════════════════════════════════════════════════════════════════
# CALLBACK: интеграция психики с training loop
# ══════════════════════════════════════════════════════════════════════════════

class PsycheCallback:
    """
    Интеграция PsycheHypernetwork с training loop.
    Подключается к любому DAEG-совместимому оптимизатору.

    Использование:
        psyche    = PsycheHypernetwork(PsycheConfig(dim=10))
        optimizer = ResonantDAEG(model.parameters(), lr=1e-3)
        callback  = PsycheCallback(psyche, optimizer)

        for x, y in dataloader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step(x_current=x)
            callback.on_step_end(x, float(loss))
    """

    def __init__(self, psyche: PsycheHypernetwork, optimizer):
        self.psyche    = psyche
        self.optimizer = optimizer
        self.log: list = []

    def on_step_end(self, x_current, loss_value: float) -> Dict:
        """
        Вызывать после каждого optimizer.step().
        Передаёт g_daeg из оптимизатора в психику как контекст.
        x_current: torch.Tensor батч входов ИЛИ np.ndarray.
        """
        g_daeg = float(getattr(self.optimizer, 'g_daeg', 1.0))

        try:
            import torch
            is_tensor = isinstance(x_current, torch.Tensor)
        except ImportError:
            is_tensor = False

        if is_tensor:
            x_np = x_current.detach().cpu().float().mean(0).numpy()
        else:
            x_arr = np.array(x_current, dtype=float)
            x_np  = x_arr.mean(0) if x_arr.ndim > 1 else x_arr

        dim = self.psyche.dim
        if len(x_np) >= dim:
            stimulus = x_np[:dim]
        else:
            stimulus = np.pad(x_np, (0, dim - len(x_np)))

        result = self.psyche.step(stimulus=stimulus, g_daeg=g_daeg)

        meta_tuner_active = (
            hasattr(self.optimizer, 'meta_tuner')
            and self.optimizer.meta_tuner is not None
        )

        entry = {
            'step':               self.psyche.step_count,
            'loss':                loss_value,
            'g_daeg':               g_daeg,
            'consciousness':        result['consciousness'],
            'emotion':              result['emotion'],
            'daeg_state':           self.psyche.daeg_state_signal(),
            'meta_tuner_active':    meta_tuner_active,
        }
        self.log.append(entry)
        return entry

