# Track 3 idea list

## Update, Dec 2 2026: the frontier is PR #377 (2580 steps, n=16, pending)
The best public result is PR #377 (open, not yet merged): PR #341's Bi-Maxwell + KFAC trainer plus an
anchor-extrapolated gradient and an fp32 master embedding, passing at 2580 with a thin margin (0.004125 vs 0.004).
It is now the default baseline. What carries over from the #46 review below:

1. **Schedule alignment still applies.** #377 is scored at 2580, but its LR cooldown ends at 2840
   (`PHASE_ADVANCE = 60` from step 1400), its Muon momentum cooldown runs 2640-2840, and its output-KFAC ends at
   2640. Raising `PHASE_ADVANCE` moves both cooldowns earlier, but also makes the step-1400 LR drop bigger
   (5% now, 10% at 120, 14% at 180, 19% at 240). A smoother version (spreading the advance over steps
   1400-1800) is a natural follow-up if a larger advance helps but the jump hurts.
2. **The anchor gradient is new and unswept** (gamma 0.45, start 2100, ramp 100). Small sweeps are cheap priors.
3. **Readout blends were hand-set per group** (0.80 / 0.55 / 1.00 / 0.50, tau 100). Re-tune after any retiming.
4. **The fp32 master trick** fixed bf16 round-away for the embedding; other bf16 tensors with large |w| late in
   training (e.g. the output head) may have the same problem. Check magnitudes before trying.
5. Its margin is thin, so a real but small gain (10-20 steps) is enough to move the frontier.

## Prior-art review of records #1-#46 (Dec 2, 2026)

Ordered by expected value per GPU dollar. Each entry: the change, the mechanism, why it's untested or
under-tested, and a rough prior. Priors are guesses to be checked by paired screens; 100 steps ~ 0.0045 loss.

## Tier 1: schedule alignment (cheap, mechanistic, under-tested)
1. **Retime the cooldown to the scoring step.** Record #46 is scored at step 2690, but `FINAL_SCHEDULE_STEPS`
   (LR power-cooldown end) is 2900, the Muon momentum cooldown runs 2700-2900 (never reached before scoring),
   and the tail-EMA window is 2400-2900. Its own README calls the momentum cooldown "probably irrelevant to
   the accepted #46 step". Try `FINAL_SCHEDULE_STEPS` in {2800, 2850} with the momentum cooldown moved to end at
   the scoring step and `TAILEMA_START/END` shifted by the same amount. History: moving t_end 2960 -> 2900 was
   itself worth about 25 steps. Prior: 0 to 40 steps; risk of over-shortening.
2. **Re-tune the tail-EMA readout after retiming** (`TAILEMA_LAMBDA` 0.5-0.7, `TAILEMA_TAU` 100-200,
   start 2300-2450). It was the single biggest lever in #46 (about 42 steps) and was tuned for the old schedule.
   Prior: 0 to 15 steps.
3. **LR power** `FINAL_LR_POWER` 1.0-1.5 together with the retimed end. Prior: 0 to 15 steps.

## Tier 2: remove dead weight (simplicity also counts for acceptance)
The #46 README lists parts not shown to help: the attention SOAP trust gate, PowerCool vs a plain
warmup-stable-decay cooldown, Rademacher/CGI gain init, depth-scaled `mlp.fc` init, and the
`attn.proj.bias` beta2 of .9965 vs .997. Ablate each (paired, 2 seeds). A removal that costs nothing is a
cleaner record script and frees room for real changes. Prior: about 0 steps each; value is simplicity.

## Tier 3: optimizer changes with a mechanism, not yet stacked on the SOAP-Muon base
4. **Better polar/orthogonalization polynomial** for Muon's Newton-Schulz step (more accurate coefficients
   or one extra iteration). Wallclock cost is irrelevant on this track. Prior: 0 to 20 steps.
5. **Embedding and output head under a matrix optimizer** (they run on Adam today). Prior: uncertain, -20 to +30.
6. **EMA-Nesterov window** (active 300-1950 today): extend it toward the cooldown or re-tune the lookahead
   scale (.3) after the retiming. Prior: 0 to 15 steps.
7. **CWD dose with RowFloor**: #46 found 0.025 optimal before any retiming; recheck 0.02-0.035. Prior: 0 to 10.

## Tier 4: ideas the lineage dropped when SOAP-Muon arrived
Contra-Muon, Soft-Muon, Aurora row-balanced polar, Circuit-Muon, fixed-anchor readout and RRE
extrapolation each helped on older bases and were removed in #44 as neutral on SOAP-Muon. Re-test only
the cheapest one or two (RRE late extrapolation, fixed-anchor readout), and only after Tier 1.

## Rules to respect
Never touch the data loader, batch size, validation set or model shape; one forward-backward per step; no
per-run early stopping on val loss; score every seed at the same step.
