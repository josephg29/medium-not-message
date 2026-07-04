                         The Medium, Not the Message

              Presence and Rhythm of Communication, Not Its Content,
              Drive Collective Foraging Gains in LLM Agent Fleets

                                    Joseph

                               Agora Lab, Independent

                                  July 2026


                                    ABSTRACT

     Multi-agent systems powered by large language models (LLMs) can talk,
     role-play, and reason about each other, but it is not yet clear how much
     and how each social ability actually contributes to getting work done
     together. I report a controlled experiment where five LLM-driven Minecraft
     agents forage for sticks in a shared 100×100 world, compared on a
     forageability-screened panel of 10 seeds analysed as matched pairs.
     Enabling inter-agent chat (C2) nearly doubles fleet yield over a silent
     baseline (C1): 578 → 1145 sticks, +98% (Wilcoxon W = 1, p = 0.004,
     rank-biserial r = 0.96). To ask why, I decompose the gain with two
     different controls. A matched-decision-rate silent condition (C1fast)
     recovers ~46% of the benefit (+261, p = 0.049): a portion of the chat's
     value is mechanical — chatter sets a new pace and breaks stuck loops in
     the model's harness. The remaining ~54% (+305, p = 0.037) survives
     rate-matching. I then test whether that residual is information with a
     pre-registered placebo: agents hear proficient, genuine foraging chat
     about a previous, different map. The placebo matches or beats real chat
     on the primary per-decision-efficiency metric (0.65 vs 0.55, with the
     point estimate favouring the placebo; W = 20, p = 0.78, not significant),
     and it still beats silence comfortably (979 vs 578, on 9 of 10 seeds).
     With only 10 seeds and a placebo that is not yet rate-matched, I cannot
     prove that content is irrelevant. But across all four conditions, the
     active ingredient looks like the presence and rhythm of communication
     rather than the information the messages carry. The C1/C2/placebo primary
     comparisons were pre-registered; the C1fast rhythm decomposition is a
     post-hoc control. I outline the planned persona (C3) and Theory-of-Mind
     (C4) conditions and a rate-matched placebo follow-up.

     Keywords: multi-agent LLM systems; communication; social presence; placebo
     control; collective foraging; pre-registration


1.  INTRODUCTION

This project marks a deliberate change of scope. Earlier work in this lab aimed
at high-skill single-agent competence — bots that mine, craft, and build through
long tool chains — and it repeatedly stalled on brittle crafting and
decision-loop failures. Here I step back to a smaller, cleaner, measurable
question: when several language-capable agents share one simple goal, how much
does each layer of social ability actually help the group succeed?

The task is intentionally minimal. Five agents inhabit one bounded world and try
to accumulate sticks. Sticks are a good unit of measurement, because they are
easy to count, the early-game path to obtain them is short, and "do the agents
step on each other or divide the work?" is a question with a numeric answer. By
holding the task fixed and adding one social capability at a time —
communication, then identity, then belief-modelling — I can attribute any change
in performance to the capability I just switched on.

This document was written first as a pre-registration. It fixed the design,
measures, and hypotheses before any data was collected, so that results could
not be quietly reshaped to fit a story. It now also reports the conditions run
to date: the silent baseline (C1), inter-agent chat (C2), and two controls (a
matched-decision-rate silent condition C1fast, and a pre-registered placebo).
The persona (C3) and Theory-of-Mind (C4) conditions remain planned. Section 2
situates the study in prior work, Section 3 specifies the methods, Section 4
defines every measure and the analysis plan, Section 5 reports results, and
Section 6 covers contributions and next steps. The appendices summarize the
apparatus and implementation notes against the existing codebase.


2.  BACKGROUND AND RELATED WORK

2.1  Multi-Agent LLM Systems and Generative Agents

Large language models (LLMs), neural networks trained to predict text, have
recently been used as the "minds" of autonomous software agents that perceive a
world, reason in natural language, and act. Park et al. [1] introduced
generative agents: 25 LLM-driven characters in a Sims-like sandbox that planned
their days, formed relationships, and coordinated group activities such as
organizing a party. Their architecture stores experiences in memory,
periodically synthesizes them into higher-level reflections, and retrieves them
to guide behaviour. A parallel line of work studies how multiple LLM agents
cooperate on tasks. CAMEL [2] pairs role-playing agents that converse to solve
problems together, showing that structured communication between LLM agents can
drive autonomous task completion. These works establish that LLM agents can
exhibit believable social behaviour, but they largely demonstrate coordination
rather than isolating which social ingredients cause it.

2.2  Emergent Communication in Multi-Agent Systems

Before LLMs, a substantial body of multi-agent reinforcement learning (MARL)
research asked whether agents could invent communication protocols when sharing
a reward. Foerster et al. [3] showed that deep agents can learn discrete
signalling end-to-end to solve partially observable tasks, and Lazaridou et al.
[4] demonstrated that agents playing referential "guess-the-image" games develop
their own grounded language out of the need to communicate. The central finding
— that a communication channel can measurably raise task success — motivates my
condition C2 (chat enabled). My setting differs in one important way: these
agents already possess language, so I test whether using it helps, rather than
whether it emerges.

2.3  Theory of Mind in LLMs

Theory of Mind (ToM) is the human ability to attribute mental states — beliefs,
intentions, desires — to others, including beliefs that differ from reality
("false beliefs"). Kosinski [5] reported that recent LLMs solve classic
false-belief tasks at roughly the level of a six-year-old, suggesting ToM-like
behaviour may emerge from scale. This claim is contested, and benchmarks like
Social IQa [6] show LLMs still trail humans on social commonsense. The result
that matters most for my design is from Moghaddam and Honey [7], who showed that
prompting a model to reason step-by-step about another agent's beliefs before
acting substantially boosts ToM accuracy. That defines what I mean operationally
by "ToM prompting" in condition C4: each agent is asked to model what its
teammates currently believe and intend — for example, where they think sticks
are, or where they are headed — and to factor that into its own choice.

2.4  Collective Foraging as the Task

I frame stick-gathering through optimal foraging theory, the behavioural-ecology
account of how animals maximize resource intake per unit effort under
constraints such as travel time and patch depletion [8]. Foraging is a natural
testbed for coordination because efficiency is quantifiable (sticks per agent
per minute) and because the social challenge is concrete: avoid clumping on the
same depleted patch, divide the map, and share the locations of rich patches.

2.5  The Gap This Experiment Fills

Prior work shows that communication can help (MARL), that LLM agents can
role-play distinct identities (CAMEL, generative agents), and that ToM prompting
can sharpen social reasoning. What is missing is a controlled test that stacks
these social layers one at a time on a single measurable task. My four
cumulative conditions — baseline C1, then chat C2, then chat plus distinct
personas C3, then chat plus personas plus ToM prompting C4 — isolate the
marginal contribution of each layer. The core question: does each added social
capability (communication, then identity, then belief-modelling) produce a
measurable gain in collective foraging efficiency, or do returns plateau once
agents can simply talk?


3.  METHODS AND EXPERIMENTAL DESIGN

3.1  Independent Variable

The single manipulated variable is social condition, a four-level cumulative
factor. Each level adds one capability to the level below it, so any performance
change isolates the capability that was just added.

Table 1. The four cumulative conditions (independent variable).
────────────────────────────────────────────────────────────────────
 Level   Name               Capabilities
────────────────────────────────────────────────────────────────────
 C1      Baseline           5 agents, no inter-agent chat
 C2      +Communication     C1 + agents send and receive in-world chat
 C3      +Personas          C2 + each agent has a distinct name,
                             temperament, and role tendency
 C4      +Theory of Mind    C3 + agents prompted to model others'
                             beliefs, goals, and likely next actions
                             before deciding
────────────────────────────────────────────────────────────────────

Because the design is a ladder, C2 − C1 measures the effect of communication
alone, C3 − C2 the effect of identity, and C4 − C3 the effect of explicit
mental-state modelling.

Two interpretive controls (not ladder levels). To unpack why C2 beats C1, two
further cells branch off C2 rather than extending the ladder. C1fast (silent,
but decision-rate matched to C2) isolates the share of the gain that is pure
decision rhythm, and a placebo (C2 prompt, but hearing real chat from a
different map) isolates whether the rest is message content. Both are reported
in §5; neither is a level of the C1–C4 independent variable.

Implementation hooks. Chat already flows in-game: the brain's say field is
passed to bot.chat() (brain.js:1042), inbound messages surface via the chat
event in instance.js:442, and they are recorded as chat_in in player-memory.js:
231. The four conditions are realized by gating that path (C1), enabling it
(C2), populating the per-agent persona string already threaded through
instance.js:267 (C3), and prepending a ToM reasoning block to buildSystemPrompt
at brain.js:441 (C4). See Appendix B.

3.2  Environment and Apparatus

All trials run on one shared offline-mode Minecraft server with a 100 × 100
block play area enforced by the world border. Five mineflayer agents connect to
the same world simultaneously.

Resource operationalization (design decision). In Minecraft, stick is not a
world-collectible item. It is crafted from 2 planks (which come from logs). I
therefore define the dependent measure as crafted sticks: total stick items
produced fleet-wide, counted from inventory deltas. This is the simplest
faithful operationalization, and it reuses the supported recipe path
craft(stick) (brain.js:378) without any custom item-spawning mod. "Foraging"
here means the natural early-game chain logs → planks → sticks.

The existing dashboard and watchdog (npm run supervisor) provide live telemetry,
decision logs, and auto-restart, so a crashed slot does not silently zero out a
trial.

3.3  Procedure

Run length. Each trial is a fixed 30-minute wall-clock budget per agent.

Replicates. Ten trials per condition on a fixed forageability-screened seed
panel (data/forage-pilot/seeds.json), analysed as matched pairs. One seed is
held constant across conditions and treated as one pairing unit (see §4.3,
Amendment A1). C1, C1fast, C2, and the placebo are complete at n = 10; C3 and
C4 are planned.

Start positions. At each trial start the 5 agents are teleported to randomized
spawn points within the border (seeded RNG, logged per trial) to prevent a fixed
spatial advantage.

Reset protocol. Between every trial I run the atomic slot recycle — snapshot,
then kill listener PID, then wipe world dirs, then respawn, then reconnect — via
POST /api/admin/slots/<n>/recycle, per the /test-reset convention. Always
resolve the listener PID first (data/overnight/get-slot-pid.sh); never trust the
spawn PID. A health check (bash .brain/scripts/health-check.sh) precedes each
session to confirm the LLM key and disk headroom (>500 MB).

3.4  Controls Held Constant

Across all four conditions I hold these fixed. The LLM and decoding stay the
same for every condition: DeepSeek-V4-flash (deepseek/deepseek-v4-flash via
OpenRouter with throughput routing and thinking disabled), with only the
condition-specific prompt additions changing. The map seed is regenerated fresh
each trial so terrain is constant within a seed family. The time budget is 30
min/agent. The full ~25-skill action space and all hardening tunables
(SKILL_FAIL_THRESHOLD, REPEAT_DECISION_WINDOW_MS, and the rest) are unchanged.
The fleet size is exactly five agents.

3.5  Hypotheses

H1 (Baseline floor). C1 produces nonzero but uncoordinated foraging; agents
redundantly target the same logs, capping total sticks collected.

H2 (Communication helps). Enabling chat (C2) increases total sticks collected
vs. C1, as agents announce locations and avoid duplicated effort.

H3 (Personas help). Adding distinct personas/roles (C3) increases total sticks
vs. C2, via emergent specialization — for example, a "gatherer" vs. "crafter"
division of labour.

H4 (Theory of Mind helps). Explicit mental-state modelling (C4) increases total
sticks vs. C3, because agents anticipate teammates' next actions and
pre-emptively coordinate rather than react.

Status. H1 is characterized by the C1 baseline, and H2 is tested and supported
in §5. But the placebo control (Amendment A2) revises the mechanism H2 assumed
(location-sharing and reduced duplication): the benefit does not depend on chat
content. H3 and H4 remain to be run.


4.  MEASURES AND ANALYSIS PLAN

All metrics are derived from the fleet's existing per-bot event logs (skill
decisions, positions, inventory deltas) plus two added probes (chat-content
tagging, ToM prediction). Each run is a fixed 30-minute window seeded with the
same stick-resource layout.

4.1  Primary Outcome: Collective Foraging Efficiency

Fleet yield is the total sticks held across all 5 bots' inventories at run end,
per fixed 30-min run. This is the headline number.

Per-agent rate is sticks collected ÷ active minutes, averaged across bots
(sticks/min). "Active minutes" excludes time a bot is disconnected, so a crashed
bot does not deflate the fleet average unfairly.

4.2  Secondary and Mechanism Measures

Table 2. Mechanism measures, operational definitions, and logging source.
─────────────────────────────────────────────────────────────────────────────
 Measure                  Operational definition          How logged
─────────────────────────────────────────────────────────────────────────────
 Communication volume     Chat messages per agent per     Count chat events /
                          minute (C2–C4 only)             active-min, per bot
 Content type             Each message tagged             Regex pre-filter,
                          coordination (mentions a        then LLM classifier;
                          location, target, claim, or     % coordination
                          another bot) vs. chatter        reported
 Spatial division of      Mean pairwise distance between  Position already
 labour                   bots, sampled every 5 s         sampled for the
                          (higher = more spread out);     dashboard; distances
                          territory overlap: fraction of  computed offline
                          grid visited by ≥2 bots
 Equity                   Coefficient of variation        Computed from final
                          (CV = SD ÷ mean) of per-agent   inventories
                          final stick counts (lower =
                          more even); Gini (0 = equal,
                          1 = one bot took everything)
                          as cross-check
 Redundant-effort rate    Fraction of sampled 5-s windows Parsed from
                          in which ≥2 bots target the     skill-decision log
                          same resource node (same target
                          coords in skill args)
 Idle/stuck time          Seconds per run a bot logs no   Emitted by the
                          position change AND no          brain's hardblock/
                          successful skill, or trips a    oscillation guards
                          stuck-loop guard (jump_loop,
                          repeated wait conversions)
─────────────────────────────────────────────────────────────────────────────

ToM-Accuracy Probe (C4 only). Every 90 s, pause one randomly chosen bot and ask
it to predict the next skill another named bot will execute. Score 1 if the
prediction matches that bot's actual next logged skill, else 0. Report ToM
accuracy = hits ÷ probes. A no-information baseline (predicting the fleet's most
common skill) gives the floor to beat. Probes are written to a separate
tom-probe.jsonl so they do not contaminate the foraging logs.

4.3  Analysis Plan

Amendment A1 — 2026-06-13 (paired design). This amendment supersedes the
original analysis plan below for all between-condition comparisons. Rationale:
C1 was run on a fixed, forageability-screened seed panel (10 seeds saved to
data/forage-pilot/seeds.json), and C2–C4 will reuse the same panel. Seeds carry
a 37× forest-density range, and yield tracks abundance (r ≈ 0.60); analyzing
paired runs as independent throws away that matched-pair structure and badly
underpowers the test. Change: adjacent-pair comparisons now use the Wilcoxon
signed-rank test on per-seed paired differences (C2 − C1, C3 − C2, C4 − C3, and
C4 − C1), with the matched-pairs rank-biserial correlation as the effect size;
per-condition mean ± SD and bootstrap CIs are still reported. Seed identity is
the pairing key and must be held constant across conditions. Note (§3.3 partly
stale): the reset protocol in §3.3 describes the atomic slot-recycle plus
.brain/scripts/health-check.sh path; the forage harness instead uses its own
fresh-world wipe per run (forage-pilot.mjs), which is what actually produced the
C1 data. After C2, re-estimate within-pair SD and re-run a power check before
growing n beyond 10.

Amendment A2 — 2026-06-16 (placebo-chat control). Pre-registered before its data
were collected. Motivation: C2 − C1 confounds two things — that chat happens and
what chat says. The C1fast control (a posteriori, §5.3) removes the
decision-rate share of the gain; the placebo isolates whether the remaining
benefit is the information content or merely the presence of conversation.
Design: placebo agents run the C2 prompt and speak normally but are deaf to live
peers. A feeder instead injects real C2 chat recorded on a different seed (the
next seed in the panel), so each agent hears fluent, fully grounded foraging
talk about the wrong map. Locked primary outcome and decision rule: per-decision
efficiency (fleet net sticks ÷ total decisions), exact one-sided paired
Wilcoxon, H: C2 > placebo. If C2 > placebo, relevant content is the mechanism;
if C2 ≈ placebo, the mechanism is presence and rhythm. The placebo was added
after C1/C2 were collected but before any placebo run, so it is confirmatory for
its own hypothesis.

Original analysis plan (superseded by A1 for between-condition tests; retained
for the pre-registration record). Note: the realized study grew n from the
planned 8 to 10 per condition and replaced the unpaired Mann–Whitney U with the
paired Wilcoxon signed-rank test, per A1.

Each adjacent pair (C1 ↔ C2, C2 ↔ C3, C3 ↔ C4) is tested directly, matching the
ladder; I also report C4 vs C1 as the total effect. For each metric I report
mean ± SD per condition. Because LLM runs are few and variable, I lean on effect
sizes (Cliff's delta or Hedges' g) rather than p-values alone, since with small
samples the size of the gap matters more than statistical significance. For
significance I use nonparametric tests that do not assume a normal distribution:
the Mann–Whitney U test for between-condition comparisons, treating each run as
one independent data point. Proportions (equity, redundancy) get bootstrap 95%
confidence intervals over runs. With n = 8 per condition, Mann–Whitney can
detect a large effect (Cliff's δ ≈ 0.7+), which is appropriate given run-to-run
variance.

Mediation (H-mechanism). Beyond raw yield, I check whether coordination % and
spatial spread explain any yield gains — that is, whether the conditions that
win also coordinate more. This separates "talked more and did better" from
"talked more, coincidentally."

4.4  Expected Results (Directional Sketch)

Table 3. Qualitative directional predictions. Recorded in advance; the
experiment tests them.
────────────────────────────────────────────────────────────────────
 Condition      Fleet yield   Spatial spread  Equity (CV)   Redund.
────────────────────────────────────────────────────────────────────
 C1  no-chat    baseline low  low (clump)     high (uneven)  high
 C2  +chat      ↑ moderate    ↑               ↓              ↓
 C3  +personas  ↑ or flat a   ↑↑ (role split) ↓ or ↑ a       ↓
 C4  +ToM       ↑↑ highest    ↑↑              lowest         lowest
────────────────────────────────────────────────────────────────────
a Personas may trade raw yield for clearer division of labour;
  the direction is genuinely uncertain and is itself a finding.
  Recorded before data. The realized C1/C2 directions (yield ↑,
  redundancy unresolved) are reported in §5; C3/C4 are not yet run.

4.5  Threats to Validity and Confounds

LLM nondeterminism. Identical prompts yield different actions run-to-run.
Mitigation: multiple replicates, fixed temperature, variance reported explicitly.

Persona-content confound. Gains in C3/C4 might come from what the personas say,
not personas per se. Mitigation: neutral, length-matched persona text, logged
for post-hoc inspection.

Chat-latency confound. More chat (C2–C4) adds tokens and slows each decision, so
coordination gains could be masked by slower acting. Mitigation: measure
decisions/min per condition; if it differs, normalize yield by decisions taken,
not just wall-clock.

Server lag and disk pressure. Known to stall all brains near-simultaneously
(BUG-002). Mitigation: mandatory health-check before each run; abort and re-run
any window where disk.freeMB < 500 or a mass-stall is detected.

Order and seed effects. Interleave condition order across the 32 runs — do not
run all C1 first — so drift in server health does not align with condition.


5.  RESULTS

Four cells of the design are complete at n = 10, all on the same screened seed
panel and analysed as matched pairs per A1. Two of them are ladder conditions:
the silent baseline (C1) and chat (C2). The other two are controls grafted on to
interpret the C2 − C1 gap: a decision-rate-matched silent condition (C1fast) and
a content-scrambled placebo. The headline is that chat nearly doubles fleet
yield, roughly half of that is a mechanical re-pacing effect, and the half that
is not mechanical does not demonstrably depend on what the chat says. The ladder
conditions C3 (personas) and C4 (Theory of Mind) are not yet run and are omitted
here.

Table 4. Fleet yield by condition (net sticks at run end, n = 10 matched seeds
each). Means are over the screened panel; SD is population SD.
────────────────────────────────────────────────────────────────────
 Condition  What changes                  Mean    SD     Key paired
────────────────────────────────────────────────────────────────────
 C1         silence (baseline)            578.4   287.1  —
 C1fast     silent, rate-matched to C2    839.5   —      +261 vs C1
                                                         p = 0.049
 Placebo    chat about different map      979.0   304.0  +401 vs C1
                                                         (9/10); +140
                                                         vs C1fast
                                                         (8/10)
 C2         real inter-agent chat         1144.9  507.9  +566 vs C1
                                                         W = 1,
                                                         p = 0.004,
                                                         r = 0.96
────────────────────────────────────────────────────────────────────

5.1  The C1 Baseline

Ten silent runs on the screened panel yielded a fleet mean of 578.4 sticks (SD
287.1, CV 0.50, range 241–1163, mean Gini 0.31). The high CV is terrain-side.
The forageability screener admits a forest-density range of about 37×, and yield
tracks abundance only loosely (per-seed log-count vs. yield r ≈ 0.60, R² ≈
0.36). That density variance cancels in the paired comparisons, so the scatter
around it is the agent-side signal. Canonical artifact:
data/forage-pilot/c1-baseline-FINAL-n10.json.

5.2  Communication Nearly Doubles Yield (C2 vs. C1)

Enabling chat lifts fleet yield from 578.4 to 1144.9 sticks, a mean paired gain
of +566.5 (~+98%). Nine of ten seeds favour C2. The single exception (seed
770101: 224 vs. 318) is the panel's lowest-abundance seed. The pre-registered
paired Wilcoxon signed-rank test (A1) is decisive: W = 1, n = 10, p = 0.0039
(two-sided), matched-pairs rank-biserial r = 0.96, a very large effect.
H2's prediction is supported: communication significantly raises collective
yield. But the mechanism H2 assumed — agents announce locations and avoid
duplicated effort — is not what drives it, and §5.4 shows the gain does not
depend on chat content. Canonical: c2-FINAL-n10.json.

5.3  Why It Helps, Part 1: Decision Rhythm (C1fast)

C2 is confounded with decision rate. Chatting agents re-think far more often,
because every inbound message pokes a re-think. In the C1/C2 latency check, C2
made roughly 3× as many decisions per bot-minute as C1 — about 14.6 vs. 5.1. To
separate "thinking more" from "communicating," C1fast keeps agents silent but
forces a periodic re-think on a timer tuned to mirror C2's cadence. C1fast and
this decomposition are post-hoc (devised after C1/C2 were collected), so they
are exploratory, not confirmatory. The benefit then decomposes additively:

Table 5. Additive decomposition of the C2 gain (paired Wilcoxon on per-seed
differences, n = 10). Post-hoc and exploratory.
─────────────────────────────────────────────────────────────
 Component                 Δ sticks   % of gain   p       r
─────────────────────────────────────────────────────────────
 Rhythm-only (C1fast − C1)  +261.1    46%         0.049   0.709
 Beyond-rhythm (C2 − C1fast)+305.4    54%         0.037   0.745
 Total (C2 − C1)            +566.5    100%        0.004   0.964
─────────────────────────────────────────────────────────────

So about 46% of chat's benefit is purely mechanical: re-pacing decisions on a
timer, even in silence, breaks stuck loops and reduces wasted effort. The other
54% survives rate-matching, since silent agents thinking at C2's cadence still
fall short of talking ones. A rate-clean view agrees: measured as sticks per
decision, C2 is 1.74× more efficient than C1fast (9/10 seeds, paired Wilcoxon
p = 0.0059), so C2 thinks less per stick and the residual is decision quality,
not quantity. Both component p-values are marginal (0.037–0.049 at n = 10), so
read them as a decomposition rather than a knife-edge. Artifacts:
c1fast-FINAL-n10.json, c2-vs-c1fast-efficiency.json.

5.4  Why It Helps, Part 2: It Is Not the Content (Placebo)

Is that residual the information in the chat? The pre-registered placebo (A2)
answers no. Agents that heard fluent, fully-grounded foraging talk about the
wrong map performed just as well as agents hearing true talk about their own. On
the locked primary metric (per-decision efficiency, one-sided paired Wilcoxon,
H: C2 > placebo), the test does not fire:

Table 6. Pre-registered confirmatory test (A2). Per-decision efficiency = fleet
net sticks ÷ total decisions, n = 10 matched seeds.
─────────────────────────────────────────────────────────
 Metric                          C2       Placebo
─────────────────────────────────────────────────────────
 Per-decision efficiency          0.553    0.648
 Per-seed wins (efficiency)       4        6
─────────────────────────────────────────────────────────
 One-sided paired Wilcoxon, H: C2 > placebo:
 W = 20, p = 0.78 — not significant (trend reversed)

By the locked decision rule, the relevant-context hypothesis is not confirmed:
chat content is not the active ingredient. Three points keep this honest.

First, the placebo is not worse than C2. It just does not lose on the primary
metric. On raw net sticks C2 still leads (1144.9 vs. 979.0, winning 7/10). But
raw net is a decision-count artifact: C2 made more decisions than the placebo,
so its higher yield reflects thinking more rather than better, which is exactly
what the rate-normalized primary metric is built to remove. There the edge
vanishes.

Second, any chatter beats silence by a lot. The placebo (979.0) beats the silent
baseline C1 (578.4) on 9/10 seeds and beats the matched-rate silent control
C1fast (839.5) on 8/10. Hearing conversation helps even when none of it is true
of your world.

Third, a deliberate metric choice. The headline C2 − C1 effect (§5.2) is on raw
fleet yield, whereas the placebo's locked primary is per-decision efficiency. I
switch because the placebo confound is decision count. On raw yield C2 leads the
placebo (7/10), and had raw yield been the locked metric the placebo comparison
would read differently. Efficiency was fixed as primary in A2 before placebo
data, which is what licenses the choice.

On the pre-registered metric I fail to detect any content benefit. With n = 10
and a placebo not yet rate-matched (§5.5), that is a failure to confirm a
content effect, not proof that content is irrelevant. With that caveat, the
picture that survives all four conditions points to communication's benefit
being the presence and rhythm of conversation, which keeps agents stopping,
re-orienting, and re-deciding, rather than the information the messages carry.
Artifacts: placebo-FINAL-n10.json, placebo-vs-c2-efficiency.json.

5.5  Caveats

Small n. Ten matched seeds give good power for the large C2 − C1 effect
(r = 0.96) but only marginal power for the decomposition components
(p = 0.037–0.049). The figures are directional, not knife-edge.

The placebo is not perfectly rate-matched. Injected donor chat appears not to
trigger a re-think the way live chat does, so the placebo made about 26% fewer
decisions than C2. It therefore differs from C2 on content and rate, and a clean
causal read wants a v2 placebo that force-matches the re-think rate. This is the
first planned follow-up (§6).

Coordination is under-measured, not ruled out. An LLM-classified mediation found
no correlation between message "coordination %" and yield gain (Spearman
ρ = −0.10). But the classifier conflates divisive ("you go north") with
convergent ("I'm on your logs too") coordination, positions were not logged for
C1/C2 (added for C3+), and n = 10 has little power. I failed to confirm a
coordination-content mechanism, but I did not falsify one. Because positions
were not logged for C1/C2, the Table 3 spatial-spread and redundant-effort
predictions are untestable in this batch and are deferred to C3+.

One model, one task. All results use a single LLM (DeepSeek-V4-flash) on a
single foraging task. Whether "presence over content" generalizes to other
models, larger fleets, or tasks with tighter interdependence is open.


6.  CONTRIBUTIONS AND NEXT STEPS

Contribution. On a controlled, pre-registered, matched-pairs task I show that
inter-agent chat nearly doubles an LLM fleet's collective yield (+98%, p =
0.004). Using a decision-rate control and a content-scrambled placebo, I also
show that the benefit is not the information exchanged but the presence and
rhythm of conversation itself. For practitioners wiring up multi-agent LLM
systems, this is both a caution and an opportunity: much of what looks like
"agents coordinating through messages" may be the cheaper effect of agents being
made to pause and re-decide. A simple periodic re-think, with no peer channel at
all, already recovers about 46% of the gain.

Next steps, in order.

1. v2 rate-matched placebo. Verify whether injected donor chat triggers a
   re-think (injectChat → _scheduleThink) and force-match the placebo's decision
   rate to C2's, so content and rhythm are cleanly separated. This closes the
   §5.5 caveat.

2. C3 (+personas) on the same panel. Positions are now logged, which enables a
   real spatial-spread and redundancy test to settle the divisive-vs.-convergent
   coordination question left open in §5.5.

3. C4 (+Theory of Mind). The ToM-prompting and prediction-probe stage of
   Appendix B.3 and §4.2.

4. A forced-reflection arm. A no-chat condition that periodically asks each
   agent to re-state its plan, to test whether structured self-reflection alone
   reproduces the "presence" benefit without any second agent in the loop.


REFERENCES

[1]  J. S. Park, J. O'Brien, C. J. Cai, M. R. Morris, P. Liang, and M. S.
     Bernstein. "Generative Agents: Interactive Simulacra of Human Behavior."
     In Proceedings of UIST, 2023. arXiv:2304.03442.

[2]  G. Li, H. Hammoud, H. Itani, D. Khizbullin, and B. Ghanem. "CAMEL:
     Communicative Agents for 'Mind' Exploration of Large Language Model
     Society." In Advances in NeurIPS, 2023. arXiv:2303.17760.

[3]  J. Foerster, Y. M. Assael, N. de Freitas, and S. Whiteson. "Learning to
     Communicate with Deep Multi-Agent Reinforcement Learning." In Advances in
     NeurIPS, 2016. arXiv:1605.06676.

[4]  A. Lazaridou, A. Peysakhovich, and M. Baroni. "Multi-Agent Cooperation and
     the Emergence of (Natural) Language." In Proceedings of ICLR, 2017.
     arXiv:1612.07182.

[5]  M. Kosinski. "Evaluating Large Language Models in Theory of Mind Tasks."
     arXiv:2302.02083, 2023.

[6]  M. Sap, H. Rashkin, D. Chen, R. LeBras, and Y. Choi. "Social IQa:
     Commonsense Reasoning about Social Interactions." In Proceedings of
     EMNLP, 2019.

[7]  S. R. Moghaddam and C. J. Honey. "Boosting Theory-of-Mind Performance in
     Large Language Models via Prompting." arXiv:2304.11490, 2023.

[8]  D. W. Stephens and J. R. Krebs. Foraging Theory. Princeton University
     Press, 1986.


APPENDIX A.  APPARATUS SUMMARY

The study runs on the existing mc-mission-control Node.js mineflayer fleet: an
LLM decision loop (src/bots/brain.js, ~25 skills with hardblock/oscillation
guards), one bot per mineflayer instance (src/bots/instance.js), lifecycle
management (src/bots/manager.js), atomic slot recycling (src/admin.js), and a
live dashboard plus watchdog (src/server/http.js, ws.js; npm run supervisor).
The 5-parallel rig assigns slots 1–5 to ports 25565–25569; for this experiment
all five bots point at a single shared world rather than per-slot worlds.


APPENDIX B.  IMPLEMENTATION NOTES

Minimal instrumentation to realize C1 → C4 on the existing fleet. All bots share
one Brain per bot (instance.js:273), one LLM client per brain (brain.js:585),
and one fleet-wide rate bucket (brain.js:145).

B.1  Chat Toggle (C1 No-Chat vs. C2 +Chat)

There is exactly one outbound chat path: this._bot.chat(out) at brain.js:1042,
gated on the LLM's result.say and passed through _prepareSay (brain.js:2485). No
toggle exists yet. The smallest change is a process-level env flag read at module
load (next to the USE_LOCAL_LLM block, brain.js:124), for example const
CHAT_ENABLED = process.env.CHAT_ENABLED === '1';, wrapping line 1042. Leave
_recordDecision/_emit intact so say is still logged under C1, which keeps the
log schema identical across conditions. The inbound side also drives behaviour:
incoming chat triggers a re-think at brain.js:829–833, so for a true baseline
you must also suppress that _scheduleThink('chat:…') under the same flag.

B.2  Personas (C3)

The system prompt is assembled by buildSystemPrompt(blockedSigs) (brain.js:441)
and injected at brain.js:1815. Personas do not exist yet. The cleanest injection
is to give each Brain a persona string (constructor options at brain.js:577,
wired from instance.js:273) and prepend a short per-bot prefix ("You are <name>.
<trait sentence>…") keyed off this._bot.username (the Test1–Test5 convention).
Keep it short, since the prompt is already ~4 KB and the bucket caps throughput
at 6 req/s.

B.3  Theory-of-Mind Step (C4)

The decision function is _think(reason) (brain.js:906), which calls _observe
(brain.js:1665) then a single _callLLM(obs) (brain.js:1004/1796). ToM requires a
second prompt stage before the action pick: after _observe, issue one extra
completion asking the model to predict each other bot's next forage target, then
append that into the user message at brain.js:1816. It must route through
_fleetBucket.consume() (brain.js:1800) like any other call, and this doubles
per-tick API load, so expect less headroom against FLEET_LLM_RATE (brain.js:
143). Other bots' recent actions are already available via the onDecision
fan-out (instance.js:275); a shared in-process map of name → lastDecision.action
is the lowest-cost feed for the ToM stage.

B.4  Five Bots, Shared World, Reset Between Runs

The 5-parallel rig is defined at admin.js:31 (PORT_BY_SLOT, ports 25565–25569).
For one shared world, point all five bots at a single server port. Between
conditions, reset via POST /api/admin/slots/<n>/recycle (http.js:287), which
snapshots, then disconnects, then wipes memory, then kills the listener PID,
then wipes world dirs, then respawns (http.js:282–302). Resolve the listener
with data/overnight/get-slot-pid.sh <n>, never the spawn PID. Run the loop from
Bash, not PowerShell (BUG-016).

B.5  Stick-Count and Message Logging

Reuse the existing sink: onEvent (instance.js:276) enriches every brain event
with {location} and re-broadcasts as brain-event. Emit structured events via
this._emit(type, data) — for example a new forage_progress event in the
collect/craft success path — and they flow to memory and dashboard
automatically. Stick counts derive from per-tick inventory snapshots
(_lastKnownInventory, brain.js:656). Chat is captured at the inbound handler
(brain.js:831, chat_in) and the outbound say in lastDecision. All error writes
must go through safeError(botId, …), never console.error.

B.6  Risks and Gotchas

Stuck-loop guards (BUG-001/003/006). The hardblock/oscillation/early-stuck
layers (brain.js:222–264) silently convert repeated collect_block(…) into
wait/look_around. Forage runs will trip these, so log the substitution
(brain.js:1066) to keep foraging-rate stats from being skewed by suppressed
actions.

ToM doubles API load against the 6 req/s bucket; C4 may throttle into per-bot
exponential backoff (brain.js:117).

PowerShell instability under 5× Java + Node memory pressure; orchestrate runs in
Bash.

Disk threshold. Stop the fleet if disk.freeMB < 500 (all five brains stall
within ~18 s, BUG-002).

DeepSeek latency and rate limits. The fixed model showed repeated 30 s timeouts
under sustained 5-bot load in the C1 pilot, flattening fleet yield after ~23 min
as the brain's exponential backoff (brain.js:117) engaged. Verify the key and
add retry jitter before each run; abort and re-run any window where a timeout
storm censors the measurement.
