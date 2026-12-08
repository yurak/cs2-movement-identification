# Feature specification

This document lists every feature in the final 108-feature set used to identify Counter-Strike 2 players from demo recordings. Definitions come from the analysis code and the manuscript. Nothing here goes beyond them.

- **Unit of observation:** (player, side, round), where side is T or CT.
- **Feature set:** 108 features in five families, plus two named subsets (see "Feature families").
- **Final run:** the de_mirage run (`2026-09-27_mirage_n136_fix`). Its feature-statistics table lists exactly these 108 columns.

Notation: `u` = game units, `u/s` = units per second, `tick` = one server state update (64 per second in the main dataset), `s` = seconds of alive time in the round.

## Feature families

| Family | Features | Movement features (49) | Shooting and aiming features (6) |
|---|---:|---:|---:|
| Keystroke dynamics | 29 | 29 | 0 |
| Micro-movement | 26 | 20 | 6 |
| Equipment handling | 14 | 0 | 0 |
| Events | 31 | 0 | 0 |
| Route geometry | 8 | 0 | 0 |
| **Total** | **108** | **49** | **6** |

Derived groups used in the manuscript:

| Group | Count | Composition |
|---|---:|---|
| Micro-movement without shooting and aiming | 20 | Micro-movement (26) minus the 6 shooting and aiming features |
| Movement features | 49 | Keystroke dynamics (29) + Micro-movement without shooting and aiming (20) |
| Shooting and aiming features | 6 | Micro-movement features tied to shots, camera rotation or scope (listed below) |

Equipment handling, Events and Route geometry belong to neither subset (the manuscript analyses them separately). The count check works out: 29 + 26 + 14 + 31 + 8 = 108 and 29 + 20 = 49.

## 1. Keystroke dynamics (29)

All 29 are movement features. Key states are per-tick binary signals (see "Key-state derivation"). A "press" is a run of consecutive ticks with the key held; its duration is run length / tickrate. `W`, `S`, `A`, `D` = forward, back, left, right; `SHIFT` = walk key; `CTRL` = crouch; `SPACE` = jump.

| Feature | Definition |
|---|---|
| `dwell_W_ms`, `dwell_S_ms`, `dwell_A_ms`, `dwell_D_ms` | Mean hold duration (ms) of a press of that key within the round; undefined if never pressed |
| `dwell_SHIFT_ms`, `dwell_CTRL_ms`, `dwell_SPACE_ms` | Same, for the walk, crouch and jump signals |
| `presses_W_per_s`, `presses_S_per_s`, `presses_A_per_s`, `presses_D_per_s` | Number of presses of the key divided by alive seconds |
| `presses_SHIFT_per_s`, `presses_CTRL_per_s`, `presses_SPACE_per_s` | Same, for walk, crouch, jump |
| `presses_total_per_s` | Sum of presses over all seven keys / alive seconds |
| `strafe_flight_ms` | Mean latency (ms) between releasing one strafe key and pressing the opposite one (A to D and D to A, averaged). Matches are searched within +/-500 ms (`FLIGHT_WIN_MS`); negative values mean the next key was pressed before the previous was released |
| `strafe_overlap_frac` | Fraction of those matched A/D transitions where the opposite key was pressed before the first was released |
| `combo_none`, `combo_W`, `combo_S`, `combo_A`, `combo_D`, `combo_WA`, `combo_WD`, `combo_SA`, `combo_SD`, `combo_AD` | Fraction of alive ticks spent in each WASD key combination (no key, single keys, and the six listed pairs). The other combinations are not exported |
| `combo_persistence` | Mean, over combinations that occur, of the probability that the next tick keeps the same combination (diagonal of the 16-state transition matrix) |
| `combo_trans_entropy` | Mean Shannon entropy (bits) of the next-combination distribution, averaged over combinations that occur |
| `combo_switch_per_s` | Number of ticks where the WASD combination changes, per second |

## 2. Micro-movement (26)

20 are movement features (marked M); 6 are shooting and aiming features (marked S).

| Feature | Set | Definition |
|---|:---:|---|
| `speed_mean` | M | Mean horizontal speed (u/s) over alive ticks |
| `speed_std` | M | Standard deviation of speed (u/s) |
| `speed_p90` | M | 90th percentile of speed (u/s) |
| `frac_still` | M | Fraction of ticks with speed < `MOVE_EPS` (5 u/s) |
| `frac_walkkey` | M | Fraction of ticks with the walk key held |
| `frac_slowmove` | M | Fraction of ticks with 5 <= speed < `WALK_MAX` (135 u/s) |
| `frac_run` | M | Fraction of ticks with speed >= `RUN_MIN` (200 u/s) |
| `accel_std` | M | Standard deviation of tick-to-tick speed change, in u/s per second |
| `counterstrafe_per_s` | M | Count of A-to-D or D-to-A key switches with a gap of at most `CS_WINDOW_MS` (125 ms, 8 ticks) between the two key-down ticks, per second. Computed on all ticks, independent of shooting |
| `strafe_switch_per_s` | M | Rising edges (key-down events) of A plus D, per second |
| `fwd_switch_per_s` | M | Rising edges of W plus S, per second |
| `diag_frac` | M | Fraction of ticks with a forward/back key and a left/right key held together |
| `key_entropy` | M | Shannon entropy (bits) of the distribution over the 16 WASD key states |
| `jump_per_s` | M | Jump signal rising edges per second |
| `frac_air` | M | Fraction of ticks airborne |
| `duck_per_s` | M | Crouch signal rising edges per second |
| `frac_ducked` | M | Fraction of ticks with crouch amount > 0.5 |
| `crouchwalk_frac` | M | Fraction of ticks with crouch amount > 0.5 and speed > 10 u/s |
| `lat_reversal_per_s` | M | Sign reversals of lateral velocity (relative to view direction, ignoring |v| <= 50 u/s), per second |
| `lat_speed_frac` | M | Fraction of ticks where the lateral speed component exceeds the forward component |
| `yaw_rate_mean` | S | Mean absolute horizontal camera (yaw) rotation rate, deg/s |
| `yaw_rate_p95` | S | 95th percentile of the yaw rotation rate, deg/s |
| `flick_per_s` | S | Ticks with yaw rate > `FLICK_DEG_S` (400 deg/s), per second |
| `frac_scoped` | S | Fraction of ticks with the scope active |
| `moving_shot_frac` | S | Fraction of bullets fired while horizontal speed > `ACC_FRAC` (0.34) times the held weapon's maximum speed (scoped maximum when scoped); NaN if no bullets |
| `shots_per_s` | S | Bullets fired per second. A bullet is an increase of the shots-fired counter while holding a firearm listed in `GUN_MAX_SPEED` (knives, grenades, C4 and shotguns excluded) |

Lateral and forward velocity are the velocity projected on the axes perpendicular and parallel to the yaw direction.

## 3. Equipment handling (14)

Not part of either subset. Weapon class comes from the active weapon name: knife, grenade, pistol, sniper (AWP, SSG 08, SCAR-20, G3SG1), C4, otherwise primary.

| Feature | Definition |
|---|---|
| `wpn_knife_frac`, `wpn_pistol_frac`, `wpn_primary_frac`, `wpn_sniper_frac`, `wpn_nade_frac` | Fraction of ticks holding a weapon of that class |
| `knife_run_frac` | Fraction of ticks with knife held and speed > 150 u/s |
| `nade_walk_frac` | Fraction of ticks with a grenade held and speed > 10 u/s |
| `switch_per_s` | Active-weapon changes per second |
| `qswitch_per_s` | Weapon changes after which the previous weapon is back in hand within 1 s (one second of ticks), per second |
| `reload_per_s` | Starts of reload (rising edge of the in-reload flag) per second |
| `reload_ammo_ratio` | Mean of ammo at reload start divided by the maximum ammo seen for that weapon in the round |
| `silencer_toggle_per_s` | Changes of the silencer flag per second |
| `zoom_toggle_per_s` | Changes of the zoom level per second |
| `sniper_zoom_frac` | Fraction of sniper-held ticks with zoom level > 0; NaN if no sniper held |

## 4. Events (31)

Not part of either subset. Two event detectors run on each (player, side, round); the 31 features are per-round aggregates. Missing values: `*_per_s` and `*_frac` features are set to 0 when no event occurred; other event features (means, delays) use the median.

**Stop event.** Speed falls from above `SPEED_HI` (150 u/s) to below `SPEED_LO` (35 u/s) within `STOP_WIN_MS` (375 ms). The technique is classified from keys in the braking window, in this order: `counterstrafe` (opposite lateral key pressed), `counter_fwd` (opposite forward/back key), `crouch_stop` (crouch held), otherwise `release`. A shot is searched for within `SHOT_WIN_MS` (375 ms) after the stop.

**Peek event.** The player stands still (speed < 35 u/s) for at least `ANCHOR_MIN_MS` (250 ms), then leaves that anchor. The apex is the first local maximum of distance from the anchor (search window `OUT_WIN_MS` 1500 ms, confirmed by `DEC_MS` 94 ms of decrease, depth > 20 u). Observation window is `PEEK_WIN_MS` (5000 ms); return means coming back within `RETURN_R` (45 u). Kinds: `traversal` (forward motion dominates, `lat_ratio` < `LAT_RATIO_MIN` = 1.0, or depth > `DEPTH_MAX` = 320 u); `commit` (no return); `jiggle` (depth < 60 u); `wide` (depth > 160 u); `narrow` (otherwise).

| Feature | Definition |
|---|---|
| `stops_per_s` | Stop events per second |
| `stop_counterstrafe_frac`, `stop_counter_fwd_frac`, `stop_crouch_stop_frac`, `stop_release_frac` | Share of stops by technique |
| `stop_ms_mean` | Mean braking duration (ms) |
| `stop_speed_before` | Mean speed (u/s) at the start of braking |
| `stop_overshoot_frac` | Share of stops where lateral velocity reverses sign within 12 ticks after the stop (only if lateral speed before > 50 u/s) |
| `stop_shot_frac` | Share of stops followed by a shot within 375 ms |
| `stop_shot_delay_ms` | Mean delay (ms) from stop to first shot, over stops with a shot |
| `stop_speed_at_shot` | Mean speed (u/s) at that shot |
| `traversals_per_s` | Traversal events per second |
| `peeks_per_s` | Peek events (traversals excluded) per second |
| `peek_jiggle_frac`, `peek_narrow_frac`, `peek_wide_frac`, `peek_commit_frac` | Share of peeks by kind |
| `peek_depth_mean`, `peek_depth_p90` | Mean and 90th percentile of peek depth (u) |
| `peek_out_ms_mean` | Mean time from anchor to apex (ms) |
| `peek_return_frac` | Share of peeks that returned to the anchor |
| `peek_peak_speed` | Mean maximum speed (u/s) during the outward move |
| `peek_walk_frac` | Mean fraction of outward ticks with walk key held |
| `peek_shift_frac` | Share of peeks with walk key held on more than half of outward ticks |
| `peek_yaw_swing` | Mean total absolute yaw change (deg) during the outward move |
| `peek_shots_mean` | Mean number of fire-button presses (rising edges) per peek |
| `peek_lat_ratio` | Mean ratio of mean lateral to mean forward speed (forward term + 1 u/s) during the outward move |
| `wide_peek_per_s` | Wide peeks per second |
| `wide_depth_mean`, `wide_peak_speed`, `wide_return_frac` | Depth (u), peak speed (u/s) and return share, over wide peeks only |

## 5. Route geometry (8)

Not part of either subset. Computed from horizontal (X, Y) positions over alive ticks; the manuscript notes this group depends on the map.

| Feature | Definition |
|---|---|
| `path_len` | Summed horizontal tick-to-tick distance (u) |
| `path_per_s` | `path_len` / alive seconds |
| `path_efficiency` | Straight-line distance first to last position / `path_len` (NaN if `path_len` <= 1) |
| `radius_gyration` | Root-mean-square distance of positions from their centroid (u) |
| `max_dist_start` | Maximum distance from the first position (u) |
| `disp_10s`, `disp_20s` | Distance from the first position at 10 s and 20 s of alive time (NaN if the round is shorter) |
| `z_range` | Max minus min vertical position (u) |

## Preprocessing

| Item | Value / behaviour |
|---|---|
| Tickrate | 64 in the main dataset. The code takes the median ticks per second of `game_time` from each demo and stores it with the data; all time windows are converted to ticks from it |
| Tick filter | Warmup and freeze-time ticks removed; only ticks where the player is alive; only T and CT players; rows without X/Y/Z dropped |
| Grouping | By player id (not nickname), side, and round number |
| Minimum alive time | Feature extraction skips rounds with fewer than 5 s alive; analysis keeps only rounds with `secs_alive` >= `MIN_SECS` = 10 s (the manuscript states the 10 s rule) |
| Speed | Horizontal speed from position difference with a 1-tick shift (`VEL_MAX` = 400 u/s marks teleports); not a native field, so tournament and platform demos share one definition |
| Missing feature values | Imputed with the feature median before analysis; constant columns are dropped |
| Normalization | The manuscript (Analysis methods) says features are z-scored within match, with mean and SD computed over all players of the map. The cross-match and channel-ablation scripts do this per `match_id`. The `analyze.py` function that fits the all-player summary instead z-scores within side when both sides are pooled (see Discrepancies) |
| Excluded signals | Cosmetic item parameters (weapon float, paint seed, item definition index) are deliberately not extracted |

Constants:

| Constant | Value | Used in |
|---|---|---|
| `TICKRATE` | 64 | default tickrate |
| `CS_WINDOW_MS` | 125 ms | counterstrafe pause limit |
| `FLICK_DEG_S` | 400 deg/s | `flick_per_s` |
| `MOVE_EPS` | 5 u/s | `frac_still`, `frac_slowmove` |
| `WALK_MAX` | 135 u/s | `frac_slowmove` |
| `RUN_MIN` | 200 u/s | `frac_run` |
| `ACC_FRAC` | 0.34 | moving-shot rule (fraction of weapon maximum speed); checked against recorded bullet inaccuracy in the manuscript |
| `GUN_MAX_SPEED` | per-weapon (normal, scoped) u/s, e.g. AK-47 (215, 215), AWP (200, 100) | `moving_shot_frac`, `shots_per_s` weapon list |
| `FLIGHT_WIN_MS` | 500 ms | `strafe_flight_ms`, `strafe_overlap_frac` |
| `MIN_SECS` | 10 s | analysis filter |
| `SPEED_HI` / `SPEED_LO` | 150 / 35 u/s | stop and peek detectors |
| `STOP_WIN_MS`, `SHOT_WIN_MS` | 375 ms | stop detector |
| `ANCHOR_MIN_MS`, `PEEK_WIN_MS`, `OUT_WIN_MS`, `DEC_MS` | 250, 5000, 1500, 94 ms | peek detector |
| `RETURN_R`, `DEPTH_JIGGLE`, `DEPTH_WIDE`, `DEPTH_MAX` | 45, 60, 160, 320 u | peek detector |
| `LAT_RATIO_MIN` | 1.0 | peek vs traversal |
| `JUMP_VZ`, `JUMP_WIN_MS` | 200 u/s, 62.5 ms | jump signal |

## Key-state derivation

As shown in the extraction code (demoparser2 properties):

| Signal | Source |
|---|---|
| W, S, A, D | Named button properties `FORWARD`, `BACK`, `LEFT`, `RIGHT`. If the demo lacks them but has the raw `buttons` mask, bits 3, 4, 9, 10 are used. If neither exists the signal is zeros |
| Fire (used only by the event detectors) | Named property `FIRE` (mask bit 0 as fallback) |
| SHIFT (walk) | `is_walking` |
| CTRL (crouch) | `duck_amount` > 0.1 (a state, not a key press) |
| SPACE (jump) | Rising edge of `is_airborne` where the maximum vertical velocity within 62.5 ms exceeds 200 u/s (filters ledges and falls) |
| Velocity | Position difference, 1-tick shift (native velocity is not available in all demos) |
| Other state fields | `is_scoped`, `shots_fired`, `active_weapon_name`, `active_weapon_ammo`, `is_in_reload`, `is_silencer_on`, `zoom_lvl`, `yaw`, `pitch`, `X`, `Y`, `Z` |

Official tournament demos lack the raw button mask, which is why all signals are derived from the lowest common set of fields. The code notes that the look-at-weapon action cannot be measured.

## Discrepancies

Counts match the manuscript exactly: 29, 26 (of which 20 without shooting and aiming, 6 shooting and aiming), 14, 31, 8; total 108; Movement features 49. The following points do not affect the counts but differ in wording or detail.

1. **Normalization unit.** The manuscript says z-scoring is within match. The final-run statistics script (`analyze.py`) z-scores within side (T/CT) when both sides are pooled; the cross-match and ablation scripts z-score within match. The final table of feature statistics was produced by the within-side variant.
2. **Minimum alive time.** The feature extractor keeps rounds of 5 s or more; the manuscript's 10 s is applied later in analysis (`MIN_SECS`).
3. **Crouch threshold.** The crouch key signal uses `duck_amount` > 0.1; `frac_ducked` and `crouchwalk_frac` use > 0.5.
4. **Manuscript list of shooting and aiming features.** The manuscript names them in prose (shot-in-motion share, shot frequency, mean and peak camera rotation rate, flick frequency, scoped share). They map to `moving_shot_frac`, `shots_per_s`, `yaw_rate_mean`, `yaw_rate_p95`, `flick_per_s`, `frac_scoped`. "Peak" rotation rate is implemented as the 95th percentile, not a maximum.
5. **Subset membership is not a stored column.** In the code the 49/6 split is defined by the list `COMBAT_COUPLED` (6 names) in the channel-ablation script, applied to `MICRO` and `KEYDYN`; the family column in the feature-statistics file only has the five families.
6. **Event features and shooting.** Some Events features (`stop_shot_*`, `peek_shots_mean`) use the fire button, which is why the manuscript excludes the Events family from the 49.
