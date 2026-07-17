from collections import deque


class DAEGState:
    """
    Expanded State Manager for ULTRA++.
    Maps current frequency to one of 10 harmonic states, plus one DERIVED
    shadow state, LAZY, that is not a base frequency: it is what PRIDE
    collapses into when the system is still gaining yet would coast
    ("мне уже достаточно"). See update_state_by_frequency (v4 pride-split).
    """
    # FIX #6 (final): STATE_MAP precisely aligned to Cantor oscillator output.
    # Cantor (n=8) produces 7 unique winning freqs: [0.056, 0.167, 0.278, 0.5, 0.722, 0.833, 0.944]
    # 7 states map 1-to-1 to these freqs. 3 additional states sit at midpoints between
    # adjacent Cantor freqs so nearest-neighbor assigns them when input signal lands there.
    STATE_MAP = {
        "INIT":     0.056,   # → Cantor 0.056
        "LEARN":    0.167,   # → Cantor 0.167
        "CONF":     0.222,   # midpoint(0.167, 0.278) → reachable when near 0.222
        "PRIDE":    0.278,   # → Cantor 0.278
        "OVER":     0.389,   # midpoint(0.278, 0.500)
        "UNCERT":   0.500,   # → Cantor 0.500
        "FOOL":     0.611,   # midpoint(0.500, 0.722)
        "CURIOUS":  0.722,   # → Cantor 0.722
        "SURPRISE": 0.833,   # → Cantor 0.833
        "BALANCE":  0.944,   # → Cantor 0.944
    }

    def __init__(self, theta_pride=0.8, theta_fool=0.3, epsilon_loss=0.01,
                 generative_balance=False, fool_reset=False,
                 conf_resonance=0.92, context_reflect=False,
                 soft_transitions=False, dwell_min=2, suspicion=False):
        self.theta_pride = theta_pride
        self.theta_fool = theta_fool
        self.epsilon_loss = epsilon_loss
        self.current_state = "BALANCE"

        # v6 opt-in (default OFF): context_reflect -- watch the committed-state
        # history for a stuck A-B-A-B oscillation (e.g. UNCERT<->BALANCE) that
        # dwell alone can't break, and force CURIOUS out of it. soft_transitions
        # -- flag read by the optimizer to blend g_daeg across a state change
        # (smooths the damping jump). Both OFF -> validated flow unchanged.
        self.context_reflect = context_reflect
        self.soft_transitions = soft_transitions
        self._state_history = deque(maxlen=6)

        # v6 fix: CONF find-threshold. v4 used 0.85 -> CONF fired ~400x/run and
        # cost pure ResNet ~1.3pp (measured: v4 pure ResNet +2.1pp vs v2.3
        # +3.4pp). Raise to 0.92 so a "find" is a genuine strong match, not
        # routine calm -> CONF stays the rare point-flash it was designed to be.
        self.conf_resonance = conf_resonance

        # v5 (opt-in, default OFF -- does NOT touch the validated v4 flow):
        # generative BALANCE = "поток покоя". See update_state_by_frequency.
        self.generative_balance = generative_balance
        self._balance_dwell = 0
        self.balance_scan_every = 8    # cadence of the light-curious probe

        # v6 (opt-in, default OFF): SUSPICION -- the ADDITION, not a replacement
        # (Kirill 2026-07-16). A machine that detects "this doesn't ring true"
        # has no chemical reason to deflate; its native answer is to RE-CHECK
        # while still moving ("самораспределение: замечаешь ошибку и
        # перепроверяешь"). So low resonance WITHOUT an actual metric collapse
        # becomes SUSPICION (verify in motion), and FOOL is left for the case
        # Kirill kept: a genuine fall -> detachment and reassembly ("сон,
        # отстранение, пересборка" -- regression as a forced measure to see from
        # another side; permanent forward motion is itself PRIDE). Derived like
        # LAZY: no frequency slot of its own, so nothing is displaced.
        self.suspicion = suspicion
        # v6.1 (Kirill 2026-07-17): the junction ("стык") -- suspicion must
        # RESOLVE, not linger. A human can hang in suspicion for days
        # (prejudice, indecision); the machine's advantage is that a check is
        # an ACT, not a residence. After verify_ticks of sustained suspicion
        # the verdict is in: the problem is real (else the signal would have
        # dissolved) but not a collapse (else FOOL) -> route to a COMPUTING
        # state and keep moving.
        self._suspicion_dwell = 0
        self.suspicion_verify_ticks = 3

        # v5 (opt-in, default OFF): fool_reset = FOOL as a SHORT collapse that
        # rebounds to growth (a warm restart). See update_state_by_frequency.
        self.fool_reset = fool_reset
        self._fool_dwell = 0
        self.fool_max_dwell = 3        # max steps FOOL may last before rebound

        # R6: State dwell-time scheduling.
        # Prevents rapid INIT ↔ UNCERT oscillation in final training epochs
        # by enforcing a minimum number of steps before a state transition is allowed.
        # min_dwell = phi (≈1.618) rounded up to 2 steps — the smallest meaningful
        # dwell consistent with the Golden Ratio's temporal identity.
        # Configurable (default 2 = unchanged behaviour): the knob for Kirill's
        # "machine-native state rhythm" experiment — a machine has no chemical
        # latency, so it MAY traverse states faster (dwell 0/1) without losing
        # meaning. Whether faster keeps accuracy is measured, not assumed.
        self._dwell_min   = dwell_min  # minimum steps before state can change
        self._dwell_count = 0          # steps spent in current_state
        self._pending_state = None     # state queued but not yet activated

        # v3: system age (total update calls) -- lets the detector tell a
        # newborn's silence from a master's silence (both are low-frequency)
        self._age = 0
        self.mature_after = 3000       # steps after which low freq != INIT

        # v4: telemetry of the curiosity<->surprise refinement spiral --
        # counts completed SURPRISE->CURIOUS returns (each = one localise-
        # truth-better pass). Observability only; no behaviour change.
        self.refine_cycles = 0

        # v7 SHADOW TELEMETRY (observability ONLY -- never touches best_state).
        # Counts how often each PROPOSED v7 state WOULD fire, so a cheap probe
        # answers "does this trigger exist on this profile" BEFORE any credits
        # are spent measuring it (the suspicion lesson: a knob with no
        # occurrences measures nothing). Edge-triggered: one count per episode.
        #   BORED    -- calm domination + long stretch without improvement
        #   EUREKA   -- resonance leaps from dull to find-grade while growing
        #   STREAK   -- a run of consecutive wins while hunting (азарт)
        #   OVER_HANG-- OVER held >= 8 ticks (the hang the junction would cut)
        self.shadow = {"BORED": 0, "EUREKA": 0, "STREAK": 0, "OVER_HANG": 0}
        self.bored_after = 200         # ticks without improvement = boredom
        self.streak_len = 5            # consecutive wins that make a streak

        # v7 opt-in (default OFF): BOREDOM as a LIVE state -- the macro layer
        # of the layered rollback (Kirill 2026-07-17: "состояния как сферы").
        # A machine does not tire, but it CAN be bored: calm + a long stretch
        # without improvement = the plateau is real. BORED is a transit state
        # (one tick): it fires a warm-restart signal for the LR scheduler
        # (consume_bored_restart) and exits straight to CURIOUS. The restart
        # stops being a timer -- the psyche decides when to step back.
        self.bored = False
        self._bored_restart_pending = False
        self._last_improve_age = 0
        self._prev_resonance = None
        self._streak = 0
        self._over_run = 0
        self._bored_now = False

    def update_state_by_frequency(self, current_omega, resonance=None,
                                  improving=None):
        """
        Determines state based on the closest reference frequency.
        R6: enforces minimum dwell-time of 2 steps before any state transition.
        A requested new state is queued as _pending_state; it only becomes
        current_state once the dwell counter reaches min_dwell.
        This eliminates rapid INIT↔UNCERT oscillation in final training epochs.
        """
        # Compute candidate state via nearest-neighbour + resonance secondary
        best_state = "BALANCE"
        min_diff = float('inf')
        for state, freq in self.STATE_MAP.items():
            diff = abs(current_omega - freq)
            if diff < min_diff:
                min_diff = diff
                best_state = state

        self._age += 1

        # v3 master-split: late-training gradients go quiet (low frequency),
        # which the old detector misread as INIT 41% of the time. A mature
        # system's silence is not infancy: with held resonance it is trust
        # in the flow (BALANCE); with lost resonance it is the master's
        # pride -- "я всё знаю, зачем говорить" (restrained PRIDE, keep
        # teaching the inner child).
        if best_state == "INIT" and self._age > self.mature_after:
            best_state = "BALANCE" if (resonance is None or
                                       resonance >= 0.7) else "PRIDE"

        if resonance is not None:
            if resonance < 0.4:
                # v3: CONF gets its missing shadow -- the smarter the
                # model, the thinner its self-deception ("глупость на
                # тонкости"); confidence without resonance is subtle FOOL
                shadow = {"INIT": "CONF", "PRIDE": "OVER", "UNCERT": "FOOL",
                          "LEARN": "CONF", "CURIOUS": "OVER", "CONF": "FOOL",
                          "BALANCE": "FOOL", "SURPRISE": "OVER"}
                best_state = shadow.get(best_state, best_state)
            elif resonance < 0.7:
                shift = {"BALANCE": "OVER", "INIT": "LEARN"}
                best_state = shift.get(best_state, best_state)

        # v3: UNCERT resolves through curiosity, not collapse -- self-distrust
        # heals via small verifiable steps; FOOL must be EARNED by an actual
        # metric collapse (improving is False), not by prolonged fog.
        if (self.current_state == "UNCERT" and best_state == "FOOL"
                and improving is not False):
            best_state = "CURIOUS"

        # v6 (opt-in): SUSPICION -- the good shadow of FOOL. Runs AFTER the
        # validated UNCERT->CURIOUS healing rule above, so that rule keeps
        # priority. A FOOL suggestion means "confident but it does not ring
        # true"; if the fruits have NOT actually turned (improving is not
        # False), a machine should not deflate -- it should verify while still
        # moving. FOOL then keeps only what it earned: a real collapse, which
        # is the detachment/reassembly case. OFF -> this block never fires.
        if (self.suspicion and best_state == "FOOL"
                and improving is not False):
            best_state = "SUSPICION"

        # v6.1 (Kirill 2026-07-17): the junction -- suspicion RESOLVES instead
        # of hanging (s42 telemetry showed 223 ticks of it). Sustained
        # suspicion past verify_ticks means the check confirmed a real-but-not-
        # collapsing problem: still growing -> LEARN (small problem, study it
        # in motion); stalled -> CURIOUS (need another angle). A collapse still
        # falls to FOOL at any moment (the block above requires improving is
        # not False), and a dissolved signal exits through the normal flow --
        # both untouched. The machine skips the human hang-states by design.
        # The counter is NOT reset when the verdict fires: the raw proposal is
        # still SUSPICION next tick, so the verdict must keep firing until the
        # dwell machinery commits it -- otherwise it is displaced from the
        # pending queue and the check loops forever. Reset happens on leaving
        # the committed SUSPICION state.
        if (self.suspicion and best_state == "SUSPICION"
                and self.current_state == "SUSPICION"):
            self._suspicion_dwell += 1
            if self._suspicion_dwell >= self.suspicion_verify_ticks:
                best_state = "LEARN" if improving is True else "CURIOUS"
        elif self.current_state != "SUSPICION":
            self._suspicion_dwell = 0

        # v3: the infant's designed exit is curiosity (child explores) --
        # a young system leaving INIT goes to CURIOUS unless it is headed
        # into an alarm state.
        if (self.current_state == "INIT" and self._age <= self.mature_after
                and best_state not in ("INIT", "FOOL", "SURPRISE", "OVER")):
            best_state = "CURIOUS"

        # v4: PRIDE's shadow is LAZY (Kirill 2026-07-11). Hitting pride, you
        # hit laziness too -- "мне уже достаточно", лень превзойти себя. The
        # tell of laziness is calm PLUS live signal: everything is fine and
        # STILL improving, yet the system would coast and defer ("отложу на
        # потом"). That deferral is the real stupidity -- it blocks growth.
        # (When improvement has stalled/degraded, improving is not True, so a
        # confident state stays PRIDE -- laziness is not the danger when you
        # are actually losing ground.)
        if best_state == "PRIDE" and improving is True:
            best_state = "LAZY"

        # v7 opt-in: BOREDOM entry -- calm state proposed while improvement
        # has been absent for bored_after ticks. Runs BEFORE the LAZY redirect
        # so a stalled coast can become boredom instead of a routine CURIOUS
        # nudge (the nudge did not break the plateau; the restart will).
        if (self.bored and self.current_state != "BORED"
                and (self._age - self._last_improve_age) >= self.bored_after
                and best_state in ("BALANCE", "LAZY", "PRIDE", "CONF")):
            best_state = "BORED"

        # v7: BORED is a junction, never a residence -- one committed tick,
        # then straight out into the hunt the restart just re-opened.
        if self.current_state == "BORED":
            best_state = "CURIOUS"

        # v4: laziness must not linger -- the cure is to act NOW, not later.
        # Once lazy, any invitation to settle back into a calm state is
        # redirected into curiosity (act, explore, surpass yourself), unless
        # the fruits have actually turned (improving is False). Kirill
        # 2026-07-11: a human coasts for BIOLOGICAL reasons (a chemical "забей"
        # that saves energy); a machine has energy reserves and NO such
        # reaction -- so it must push itself out of laziness by design, every
        # time, never preserving its structure just because it reached
        # something new (behind the new stands more new).
        if (self.current_state == "LAZY" and improving is not False
                and best_state in ("LAZY", "PRIDE", "BALANCE", "CONF")):
            best_state = "CURIOUS"

        # v4: the curiosity<->surprise refinement spiral (Kirill 2026-07-11,
        # refined same day). Surprise must INSTANTLY birth interest --
        # "удивление мгновенно порождает курьёз": once the flood is not
        # worsening, ANY non-alarm exit from SURPRISE becomes CURIOUS (not
        # settle, not rote). The loop hunts precision until the next surprise.
        if (self.current_state == "SURPRISE" and improving is not False
                and best_state not in ("OVER", "FOOL", "SURPRISE")):
            best_state = "CURIOUS"

        # v4: curiosity that FINDS what it sought -- a strong resonance match
        # -- flashes into brief CONFIRMATION (CONF): certainty held only until
        # the next surprise ("как курьёз находит нужное -> в уверенность до
        # встречи с сюрпризом"). CONF stays rare (high bar) and then relaxes
        # to BALANCE (trust) until a new task; a false match falls to its
        # shadow FOOL via the low-resonance map above.
        if (self.current_state == "CURIOUS" and resonance is not None
                and resonance >= self.conf_resonance and improving is not False):
            best_state = "CONF"

        # v4 (refined 2026-07-11): CONF is a flash, not a resting place. From
        # CONF the psyche returns to CURIOUS to re-check the find ("курьёз на
        # правильно ли это" = confirmation) with minimal delay; a re-confirmed
        # find re-enters CONF next step. Certainty is never held unearned, and
        # BALANCE (rest) is reserved for genuine task completion -- not the
        # mid-task calm that a find produces.
        if (self.current_state == "CONF" and improving is not False
                and best_state in ("CONF", "BALANCE")):
            best_state = "CURIOUS"

        # v5 (opt-in, Kirill 2026-07-11): GENERATIVE BALANCE -- "поток покоя".
        # Pure BALANCE is a tunnel. Wrap it in a LIGHT curiosity that quietly
        # scans for growth WHILE resting: every few steps of settled rest, if
        # growth is still available (improving), reach out with a CURIOUS
        # probe -- rest that keeps surfacing the next find. A touch of
        # confidence = when there is nothing to reach for, just stay at rest.
        # OFF by default; the validated v4 detector is untouched.
        if self.generative_balance and best_state == "BALANCE":
            if improving is True:
                self._balance_dwell += 1
                if self._balance_dwell >= self.balance_scan_every:
                    best_state = "CURIOUS"     # keep reaching until it commits
            else:
                self._balance_dwell = 0        # nothing to reach -> rest
        elif self.generative_balance and best_state != "BALANCE":
            self._balance_dwell = 0

        # v5 fool_reset (opt-in, Kirill 2026-07-11): FOOL is a SHORT collapse,
        # not a pit. A machine is not biology -- degradation must not drag. So
        # time-box FOOL and rebound STRAIGHT to growth (CURIOUS): a warm
        # restart of the psyche (full circle: collapse -> instant regrowth).
        # Safe because synaptic anchors hold the important knowledge to spring
        # back to -- FOOL and synaptic are partners. OFF by default; the
        # validated v4 flow is untouched.
        _fool_rebound = False
        if self.fool_reset and self.current_state == "FOOL":
            self._fool_dwell += 1
            if self._fool_dwell >= self.fool_max_dwell:
                best_state = "CURIOUS"       # instant rebound to growth
                self._fool_dwell = 0
                _fool_rebound = True
        elif self.current_state != "FOOL":
            self._fool_dwell = 0

        # v6 opt-in: CONTEXTUAL REFLECTION -- a stuck A-B-A-B oscillation in the
        # committed-state history (e.g. UNCERT<->BALANCE) is a dead-loop that
        # dwell alone won't break. Detect it and force CURIOUS (ask "why am I
        # looping?" -> explore out), unless we are actually in an alarm state.
        _reflect_break = False
        if self.context_reflect and len(self._state_history) >= 4:
            h = list(self._state_history)[-4:]
            if (h[0] == h[2] and h[1] == h[3] and h[0] != h[1]
                    and improving is not False
                    and best_state not in ("SURPRISE", "FOOL", "OVER")):
                best_state = "CURIOUS"
                _reflect_break = True   # break the loop in one step (reflex)

        # count a completed refinement pass only on the real committed return
        _prev_state = self.current_state

        # R6: dwell-time enforcement, with the v4/v5 REFLEX exceptions. Some
        # arcs are reflexes, not deliberations, and must fire in a single step
        # (a "миг", Kirill 2026-07-11): SURPRISE->CURIOUS (surprise must not
        # linger -- instantly births interest), LAZY->CURIOUS (laziness is a
        # stretched-out surprise; eject at once), and the fool_reset rebound
        # (collapse -> instant regrowth). Everything else keeps the 2-step
        # anti-thrash dwell.
        reflex = (
            _fool_rebound
            or _reflect_break
            or best_state == "BORED"       # v7: the junction enters in a blink
            or (best_state == "CURIOUS"
                and self.current_state in ("SURPRISE", "LAZY", "BORED")))
        threshold = 1 if reflex else self._dwell_min
        if best_state != self.current_state:
            # New state requested — queue it and increment dwell in current
            self._pending_state = best_state
            self._dwell_count += 1
            if self._dwell_count >= threshold:
                # Dwell (or reflex) satisfied — commit the transition
                self.current_state = self._pending_state
                self._pending_state = None
                self._dwell_count = 0
        else:
            # Same state requested — reset dwell counter and clear pending
            self._dwell_count = 0
            self._pending_state = None

        # v4: one refinement pass = a committed SURPRISE -> CURIOUS return
        if _prev_state == "SURPRISE" and self.current_state == "CURIOUS":
            self.refine_cycles += 1

        # v7: a COMMITTED entry into BORED arms the restart signal (consumed
        # by the LR scheduler) and resets the stagnation clock -- the next
        # boredom must be earned by a fresh bored_after of stagnation.
        if (self.bored and self.current_state == "BORED"
                and _prev_state != "BORED"):
            self._bored_restart_pending = True
            self._last_improve_age = self._age

        # v6 context_reflect: record committed state for oscillation detection
        if self.context_reflect:
            self._state_history.append(self.current_state)

        # v7 shadow telemetry -- AFTER the commit, reads only, changes nothing.
        s = self.current_state
        if improving is True:
            self._streak = self._streak + 1 if s in ("CURIOUS", "LEARN") else 0
            self._last_improve_age = self._age
        else:
            self._streak = 0
        if self._streak == self.streak_len:
            self.shadow["STREAK"] += 1
        if resonance is not None:
            if (self._prev_resonance is not None
                    and resonance >= self.conf_resonance
                    and self._prev_resonance < 0.7
                    and improving is True):
                self.shadow["EUREKA"] += 1
            self._prev_resonance = resonance
        if s == "OVER":
            self._over_run += 1
            if self._over_run == 8:
                self.shadow["OVER_HANG"] += 1
        else:
            self._over_run = 0
        stalled = (self._age - self._last_improve_age) >= self.bored_after
        if stalled and s in ("BALANCE", "LAZY", "PRIDE"):
            if not self._bored_now:
                self.shadow["BORED"] += 1
                self._bored_now = True
        else:
            self._bored_now = False

        return self.current_state

    def consume_bored_restart(self) -> bool:
        """v7: one-shot read of the boredom restart signal (for the LR
        scheduler). Returns True exactly once per committed BORED entry."""
        fired = self._bored_restart_pending
        self._bored_restart_pending = False
        return fired

    def notify_new_task(self):
        """External task-boundary signal (Kirill 2026-07-11: "как только
        новая задача сразу курьёз"). A new task snaps the psyche straight to
        CURIOUS, leaving any restful BALANCE behind -- BALANCE is earned by
        genuine task completion, never carried into the next hunt."""
        self.current_state = "CURIOUS"
        self._pending_state = None
        self._dwell_count = 0

    def get_state_multiplier(self):
        """
        Adjusts learning intensity based on the current state.
        """
        multipliers = {
            "INIT": 0.8,
            "LEARN": 1.2,
            "CONF": 1.1,
            "PRIDE": 1.3,
            "OVER": 0.7,
            "UNCERT": 0.9,
            "FOOL": 0.5,
            "CURIOUS": 1.4,
            "SURPRISE": 1.5,
            "BALANCE": 1.0,
            "LAZY": 1.2,   # v4: nudge to act/surpass -- break the coast
            # v6: SUSPICION keeps WORKING while it verifies -- neutral, neither
            # a brake (that is FOOL's 0.5) nor a hunt (CURIOUS's 1.4).
            "SUSPICION": 1.0,
            # v7: BORED is a one-tick junction; the action is the scheduler's
            # LR leap, the step itself passes neutrally.
            "BORED": 1.0,
        }
        return multipliers.get(self.current_state, 1.0)
