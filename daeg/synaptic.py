"""
daeg/synaptic.py — SYNAPTIC TAG-AND-CAPTURE CONSOLIDATION (R&D-эскиз, v3)

НЕ вкручено в дефолты. Профиль-сначала: механизм обязан заработать на своём
стенде (континуал / забывание), прежде чем что-то заявлять наружу.

────────────────────────────────────────────────────────────────────────────
Образ Кирилла (2026-07-11): чтобы запомнить лучше, мозг не хранит ОДНУ запись —
он утолщает связь, копит много копий одного в одном узле. Как вена набухает:
мягкий "тромб", который НЕ мешает кровотоку — он фильтрует, копит то, что
повторяется, а всё остальное пропускает сквозь себя.

Биология, на которую это ложится (проверено 2026-07-11):
  * Synaptic tagging & capture. Сильный/повторный сигнал ставит на синапс
    "метку" (переключатель CaMKII). Белки закрепления памяти синтезируются в
    теле клетки и НЕ адресны — но захватывают их только помеченные синапсы.
    Слабый сигнал метку не ставит → не закрепляется. Это фильтр: копится лишь
    пережившее повтор. Поздняя фаза LTP требует белка (ограниченный ресурс).
  * Clustered plasticity / AMPA-трафикинг. Закрепление = добавление
    рецепторов и кластера шипиков в ОДНОМ узле → много избыточных копий следа.
    Надёжность из избыточности: сотрёшь одну копию — рядом остались другие.

Математика:
  tag       — быстрая EMA важности (|grad|-прокси). Перешла θ_tag → узел помечен.
  budget    — глобальный лимит закреплений (белковый пул): узлы конкурируют.
  anchors   — закреплённый узел получает K якорей на золото-разнесённых
              временах τ_k = τ₀·φ^k. Быстрые копии держат недавнее, медленные —
              старое. "Много копий в одном месте" (родня φ-памяти).
  pull      — возвращающая сила к старой копии ∝ СОГЛАСИЮ якорей (плотный
              кластер = уверенность), но с потолком. Закон мембраны: никогда
              не стена, поток всегда проходит. Непомеченный узел: pull=0.
────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import torch

from daeg._constants import PHI


class SynapticConsolidator:
    """
    Tag-and-capture консолидация для одного тензора параметров.

    Использование (эскиз, вне основного pipeline):
        cons = SynapticConsolidator(param.shape, k_anchors=3)
        # в цикле обучения, после loss.backward():
        cons.observe(param.grad)                 # обновить метку/якоря
        with torch.no_grad():
            param.add_(cons.pull(param))         # мягкий возврат к старой копии

    Параметры
    ----------
    shape : torch.Size
        Форма тензора параметров, который консолидируем.
    k_anchors : int
        Сколько избыточных копий держать в узле (кластер шипиков). default 3.
    tau0 : float
        Базовое время самого быстрого якоря. τ_k = tau0·φ^k. default 20.
    theta_tag : float
        Порог метки по быстрой EMA важности (в единицах медианы). default 1.5.
    pull_cap : float
        Потолок возвращающей силы (закон мембраны, доля от рассогласования).
        default 0.1 — поток всегда проходит.
    """

    def __init__(
        self,
        shape: torch.Size,
        k_anchors: int = 3,
        tau0: float = 20.0,
        theta_tag: float = 1.5,
        pull_cap: float = 0.1,
        device=None,
        shadow: bool = False,
        shadow_decay: float = 0.01,
    ):
        self.k = k_anchors
        self.theta_tag = theta_tag
        self.pull_cap = pull_cap

        # v6 opt-in (default OFF): synaptic SHADOW -- a slowly-decaying copy of
        # importance. A node that was important, faded, then returns does NOT
        # re-consolidate from scratch: eff_tag = max(tag, shadow*0.9) crosses
        # the threshold faster (DeepSeek 2026-07 shadow formula). Off by
        # default -> the validated synaptic behaviour is unchanged.
        self.shadow = shadow
        self.shadow_decay = shadow_decay
        self._shadow_tag = (torch.zeros(shape, device=device)
                            if shadow else None)

        # Скорости EMA якорей на золото-разнесённых временах τ_k = tau0·φ^k.
        self._alphas = [1.0 / (tau0 * PHI ** i) for i in range(k_anchors)]
        # Быстрая EMA важности (метка). device передаётся, чтобы метка и маска
        # жили на том же устройстве, что параметры (важно для GPU/Colab).
        self._tag = torch.zeros(shape, device=device)
        # Банк якорей — заполняется лениво, когда узел впервые помечен.
        self._anchors: list[torch.Tensor] | None = None
        self.consolidated = torch.zeros(shape, dtype=torch.bool, device=device)

        # v7 shadow telemetry (observability only): GRIEF would-trigger — the
        # pull magnitude suddenly spiking above phi x its own running mean
        # means the flow is dragging weights AWAY from consolidated anchors
        # (an old skill is eroding). Counts episodes; changes no behaviour.
        self.grief_events = 0
        self._pull_ema = 0.0
        self._grief_now = False

    def observe(self, grad: torch.Tensor) -> None:
        """Обновить метку и (для помеченных узлов) банк якорей по градиенту."""
        imp = grad.detach().abs()
        # Быстрая EMA важности узла.
        self._tag.mul_(0.9).add_(imp, alpha=0.1)

        # v6 shadow: slow EMA of importance; a returning pattern re-crosses the
        # consolidation threshold from its shadow head-start, not from zero.
        if self.shadow:
            self._shadow_tag.mul_(1 - self.shadow_decay).add_(
                self._tag, alpha=self.shadow_decay)
            eff_tag = torch.maximum(self._tag, self._shadow_tag * 0.9)
        else:
            eff_tag = self._tag

        # Белковый пул общий и ограниченный -> узлы КОНКУРИРУЮТ. Метка ставится
        # там, где важность выделяется на фоне других узлов (кросс-узловая
        # медиана), а не относительно собственного прошлого. Так шум,
        # растущий вместе со всеми, метку не получает.
        ref = self._tag.median()
        newly = (eff_tag > self.theta_tag * ref) & (~self.consolidated)
        self.consolidated |= newly

    def capture(self, param: torch.Tensor) -> None:
        """
        Захват: обновить якоря помеченных узлов текущим значением веса.
        Вызывать ПОСЛЕ шага оптимизатора. Быстрые якоря догоняют новое,
        медленные держат старое — так в узле копятся разно-временные копии.
        """
        if self._anchors is None:
            self._anchors = [param.detach().clone() for _ in range(self.k)]
            return
        m = self.consolidated.float()
        for a, alpha in zip(self._anchors, self._alphas):
            # EMA только по помеченным узлам; остальные якоря не трогаем.
            a.mul_(1 - alpha * m).add_(param.detach() * (alpha * m))

    def pull(self, param: torch.Tensor) -> torch.Tensor:
        """
        Возвращающая сила к старой копии ∝ согласию якорей, с потолком.
        Непомеченные узлы → 0 (свободный поток). Тензор для param.add_(...).
        """
        if self._anchors is None:
            return torch.zeros_like(param)

        stack = torch.stack(self._anchors)                # (K, *shape)
        slow = self._anchors[-1]                          # самая старая копия
        spread = stack.std(dim=0)                         # разброс кластера
        scale = slow.abs().mean() + 1e-8
        # Согласие r∈[0,1]: плотный кластер (малый разброс) = уверенность.
        agreement = torch.clamp(1.0 - spread / scale, min=0.0)
        force = self.pull_cap * agreement * (slow - param)
        out = force * self.consolidated.float()

        # v7 GRIEF shadow: edge-count pull spikes above phi x running mean.
        mag = float(out.abs().mean())
        if self._pull_ema > 0.0 and mag > PHI * self._pull_ema:
            if not self._grief_now:
                self.grief_events += 1
                self._grief_now = True
        else:
            self._grief_now = False
        self._pull_ema = 0.9 * self._pull_ema + 0.1 * mag

        return out


if __name__ == "__main__":
    # Демо: важный повторяющийся сигнал → узел набухает (копит согласные копии)
    # и держит старое значение; неважный узел остаётся свободным.
    torch.manual_seed(0)
    p = torch.zeros(4)
    cons = SynapticConsolidator(p.shape, k_anchors=3, tau0=5.0, theta_tag=1.2)

    # Фаза 1: узлы 0,1 получают устойчивый важный сигнал → метка; 2,3 — шум.
    for _ in range(200):
        g = torch.randn(4) * 0.01
        g[0] += 0.5
        g[1] += 0.5
        p = p + 0.05 * torch.tanh(g)      # "обучение": веса 0,1 уходят вверх
        cons.observe(g)
        cons.capture(p)

    old = p.clone()
    print("после фазы 1:", p.tolist())
    print("помечены:    ", cons.consolidated.tolist())

    # Фаза 2: приходит НОВАЯ задача, тянет все веса вниз. Помеченные узлы
    # сопротивляются (набухший след держит старое), но поток проходит — не стена.
    for _ in range(100):
        g = -torch.ones(4) * 0.3
        p = p + 0.05 * torch.tanh(g)
        p = p + cons.pull(p)              # мягкий возврат к старой копии
        cons.capture(p)

    print("после фазы 2:", p.tolist())
    drift = (p - old).abs()
    print("дрейф:       ", [round(x, 3) for x in drift.tolist()])
    print("-> помеченные 0,1 дрейфуют меньше непомеченных 2,3 (память держит),")
    print("   но дрейф не ноль -- кровоток не перекрыт (закон мембраны).")
