# DexH2R dataset statistics

3965 sequences | 38 subjects | 56 objects | 497113 frames = 9.21 h at 15 fps | hands {'left': 1985, 'right': 1980} | subjects missing vs. official split: [38]

## Quality (GOOD / FIXABLE / BAD)

| | GOOD | FIXABLE | BAD |
|---|---|---|---|
| raw | 17 | 2805 | 1143 |
| refined | 2545 | 200 | 1220 |

Usable after refinement (not BAD): **2745** sequences, 6.36 h

Transitions raw -> refined: FIXABLE->GOOD 2370, BAD->BAD 963, FIXABLE->BAD 252, FIXABLE->FIXABLE 183, BAD->GOOD 163, BAD->FIXABLE 17, GOOD->GOOD 12, GOOD->BAD 5

BAD reasons, refined (a sequence can have several): tracking_jumps 483, residual_penetration 480, no_handover 219, extreme_penetration 153, refine_guard 134, too_short 133, human_robot_intersect 21, object_floats 2, robot_drops_object 1, hand_far_while_holding 1

## Splits (official DexH2R rule)

| split | seqs | subjects | objects | GOOD | FIXABLE | BAD | usable |
|---|---|---|---|---|---|---|---|
| test | 747 | 38 | 56 | 413 | 29 | 305 | 442 |
| train | 2632 | 31 | 46 | 1769 | 139 | 724 | 1908 |
| val | 586 | 34 | 51 | 363 | 32 | 191 | 395 |

| novelty | seqs | GOOD | FIXABLE | BAD |
|---|---|---|---|---|
| seen | 2632 | 1769 | 139 | 724 |
| unseen_object | 551 | 246 | 15 | 290 |
| unseen_subject | 646 | 468 | 38 | 140 |
| unseen_subject+object | 136 | 62 | 8 | 66 |

## Per-sequence distributions

| quantity | data | p10 | median | mean | p90 | max |
|---|---|---|---|---|---|---|
| reach_before_pickup_frames | raw | 4.0 | 8.0 | 7.57 | 11.0 | 51.0 |
| giver_frames (human holds alone) | raw | 69.0 | 96.0 | 100.0 | 135.0 | 287.0 |
| cohold_frames (both hold) | raw | 1.0 | 5.0 | 5.36 | 10.0 | 27.0 |
| robot_only_frames (after release) | raw | 7.0 | 11.0 | 12.36 | 20.0 | 85.0 |
| grasp_frame_frac_of_T | raw | 0.78 | 0.86 | 0.86 | 0.92 | 0.99 |
| wrist_peak_speed_m_s | raw | 0.99 | 1.31 | 1.42 | 1.83 | 8.96 |
| object_peak_speed_m_s | raw | 0.56 | 0.81 | 0.86 | 1.23 | 4.51 |
| palm_peak_speed_m_s | raw | 0.41 | 0.58 | 0.58 | 0.75 | 1.02 |
| human_pen_p90_mm (giver) | raw | 17.53 | 24.74 | 26.54 | 35.23 | 251.87 |
| robot_pen_p90_mm (robot-only) | raw | 7.68 | 15.22 | 18.03 | 27.21 | 143.84 |
| human_gap_at_grasp_cm | raw | 0.0 | 0.0 | 0.79 | 1.75 | 51.9 |
| human_robot_intersection_max_mm | raw | 0.0 | 0.0 | 0.32 | 0.0 | 18.47 |
| human_pen_p90_mm (giver) | refined | 0.99 | 1.79 | 4.23 | 3.77 | 157.36 |
| robot_pen_p90_mm (robot-only) | refined | 0.43 | 1.16 | 4.46 | 7.18 | 156.32 |
| human_gap_at_grasp_cm | refined | 0.0 | 0.0 | 0.38 | 0.26 | 12.45 |
| human_robot_intersection_max_mm | refined | 0.0 | 0.0 | 0.49 | 0.0 | 19.39 |
| length (frames) | raw | 92.0 | 120.0 | 125.38 | 165.0 | 302.0 |

## Optimiser change from the measurement

| quantity | p10 | median | p90 | max |
|---|---|---|---|---|
| wrist_shift_p95_mm | 17.3 | 32.23 | 73.69 | 439.91 |
| object_shift_p95_mm | 13.37 | 23.62 | 42.59 | 373.99 |
| object_rot_p95_deg | 5.07 | 8.32 | 14.01 | 30.68 |
| shared_object_offset_mm | 2.9 | 6.37 | 13.17 | 235.58 |
| shared_object_offset_deg | 1.65 | 3.94 | 7.97 | 18.23 |
| runtime_sec | 71.24 | 99.8 | 158.9 | 346.0 |

flagged: 134, re-run from raw: 135

## Per object (refined classes)

| object | split | n | GOOD | FIXABLE | BAD |
|---|---|---|---|---|---|
| air_duster | train | 72 | 64 | 0 | 8 |
| bathroom_cleaner | train | 68 | 49 | 3 | 16 |
| beer | train | 72 | 65 | 1 | 6 |
| big_detergent | train | 70 | 61 | 0 | 9 |
| big_milk | train | 68 | 45 | 2 | 21 |
| body_wash | train | 74 | 55 | 3 | 16 |
| bowling_game_box | train | 72 | 39 | 19 | 14 |
| box | train | 74 | 50 | 6 | 18 |
| chips | train | 72 | 59 | 0 | 13 |
| chips_ahoy_cookies | train | 75 | 60 | 1 | 14 |
| cling_wrap | train | 72 | 48 | 9 | 15 |
| coconut_cream | train | 74 | 58 | 2 | 14 |
| coconut_milk | train | 79 | 62 | 7 | 10 |
| coconut_sesame_beverage | train | 74 | 52 | 4 | 18 |
| cosmetics | train | 78 | 62 | 4 | 12 |
| crisps | train | 70 | 13 | 1 | 56 |
| cylinder | train | 70 | 59 | 4 | 7 |
| door_toy | train | 74 | 66 | 2 | 6 |
| drain_cleaner | train | 74 | 54 | 2 | 18 |
| duck_toy | train | 70 | 36 | 0 | 34 |
| elephant_watering_can | train | 68 | 54 | 6 | 8 |
| floor_essential_oil | train | 71 | 44 | 3 | 24 |
| fruit_detergent | train | 70 | 57 | 1 | 12 |
| glass_cleaner | train | 69 | 51 | 6 | 12 |
| goji_jar | test | 66 | 1 | 0 | 65 |
| great_lakes_juice | train | 68 | 48 | 2 | 18 |
| guava_blended_juice | train | 69 | 60 | 2 | 7 |
| hygroscopic_box | train | 68 | 55 | 1 | 12 |
| ice_black_tea | train | 71 | 35 | 1 | 35 |
| italian_spaghetti_bolognese | train | 70 | 31 | 11 | 28 |
| jasmine_honey_tea | train | 71 | 44 | 5 | 22 |
| jasmine_tea | train | 75 | 37 | 4 | 34 |
| kangaroo_toy | test | 73 | 3 | 2 | 68 |
| laundry_detergent | train | 71 | 56 | 2 | 13 |
| laundry_detergent_pods | train | 69 | 28 | 4 | 37 |
| mildew_remover | train | 68 | 54 | 3 | 11 |
| multi_purpose_cleaner | train | 71 | 53 | 0 | 18 |
| natural_mineral_water | train | 69 | 49 | 6 | 14 |
| non_fried_chips | train | 70 | 29 | 7 | 34 |
| oreo_big | train | 66 | 34 | 18 | 14 |
| oreo_medium | test | 72 | 53 | 7 | 12 |
| oreo_small | train | 72 | 39 | 2 | 31 |
| ovaltine_magic_cube | train | 73 | 52 | 10 | 11 |
| oyster_sauce | train | 77 | 42 | 2 | 33 |
| premium_rolled_wafer | train | 70 | 50 | 5 | 15 |
| rinse_shine_aid | train | 68 | 27 | 3 | 38 |
| saltine_cracker | train | 72 | 60 | 0 | 12 |
| small_basket | train | 66 | 26 | 3 | 37 |
| soy_sauce | train | 74 | 65 | 0 | 9 |
| sprayer | test | 52 | 33 | 0 | 19 |
| sprite | val | 68 | 51 | 5 | 12 |
| strawberry_yogurt | test | 75 | 44 | 0 | 31 |
| thunder_toy | val | 69 | 3 | 0 | 66 |
| tissue | val | 68 | 29 | 1 | 38 |
| toilet_cleaning_sprayer | val | 70 | 38 | 6 | 26 |
| yogurt | val | 74 | 53 | 2 | 19 |

## Per subject (refined classes)

| subject | split | n | GOOD | FIXABLE | BAD |
|---|---|---|---|---|---|
| 0 | train | 112 | 79 | 2 | 31 |
| 1 | train | 113 | 34 | 2 | 77 |
| 2 | train | 112 | 88 | 0 | 24 |
| 3 | test | 111 | 85 | 4 | 22 |
| 4 | test | 112 | 74 | 8 | 30 |
| 5 | train | 108 | 77 | 11 | 20 |
| 6 | train | 113 | 64 | 7 | 42 |
| 7 | val | 113 | 75 | 13 | 25 |
| 8 | train | 112 | 71 | 2 | 39 |
| 9 | train | 113 | 73 | 1 | 39 |
| 10 | val | 112 | 82 | 7 | 23 |
| 11 | train | 110 | 93 | 6 | 11 |
| 12 | train | 112 | 44 | 9 | 59 |
| 13 | train | 117 | 61 | 6 | 50 |
| 14 | train | 111 | 77 | 6 | 28 |
| 15 | train | 112 | 81 | 8 | 23 |
| 16 | train | 110 | 91 | 4 | 15 |
| 17 | test | 112 | 50 | 3 | 59 |
| 18 | train | 113 | 61 | 4 | 48 |
| 19 | train | 111 | 82 | 7 | 22 |
| 20 | train | 100 | 60 | 7 | 33 |
| 21 | test | 110 | 85 | 6 | 19 |
| 23 | train | 52 | 38 | 6 | 8 |
| 24 | train | 110 | 67 | 2 | 41 |
| 25 | val | 112 | 79 | 5 | 28 |
| 26 | train | 70 | 38 | 14 | 18 |
| 27 | train | 112 | 39 | 1 | 72 |
| 28 | train | 112 | 75 | 4 | 33 |
| 29 | train | 111 | 86 | 7 | 18 |
| 30 | train | 112 | 54 | 3 | 55 |
| 31 | train | 113 | 85 | 3 | 25 |
| 32 | train | 113 | 65 | 10 | 38 |
| 33 | train | 112 | 73 | 3 | 36 |
| 34 | train | 78 | 63 | 4 | 11 |
| 35 | train | 112 | 67 | 6 | 39 |
| 36 | train | 70 | 39 | 6 | 25 |
| 37 | train | 112 | 81 | 2 | 29 |
| 39 | train | 15 | 9 | 1 | 5 |
