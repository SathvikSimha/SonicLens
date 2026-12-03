# FSD50K Candidate Metadata Selection Summary

> **Phase:** Phase 2 — Metadata Selection & Validation (No audio downloaded, no CLAP inference)

## Overview

| Metric | Development (`dev.csv`) | Evaluation (`eval.csv`) |
|---|---:|---:|
| Total clips in CSV | 40966 | 10231 |
| Unique clip IDs | 40966 | 10231 |
| Duplicate IDs | 0 | 0 |
| Missing JSON metadata | 0 | 0 |
| Total candidate clips | 8055 | 3114 |
| Unmapped labels observed | 166 | 166 |

## Official Split Preservation (`dev.csv`)

- `train`: 36796 clips
- `val`: 4170 clips

## Candidate Clips per SonicLens Category

> Note: Clips with multiple FSD50K labels can match more than one SonicLens category.

| SonicLens Category | Dev Candidates | Eval Candidates |
|---|---:|---:|
| Human Distress | 600 | 370 |
| Emergency Signals | 1280 | 584 |
| Explosions and Impacts | 2433 | 832 |
| Water-related Events | 935 | 396 |
| Weather Events | 1087 | 347 |
| Rescue and Machinery | 1780 | 783 |

## Full Split Licence Distribution (Development)

| Licence | Clip Count |
|---|---:|
| `http://creativecommons.org/licenses/by/3.0/` | 20017 |
| `http://creativecommons.org/publicdomain/zero/1.0/` | 14959 |
| `http://creativecommons.org/licenses/by-nc/3.0/` | 4616 |
| `http://creativecommons.org/licenses/sampling+/1.0/` | 1374 |

## Full Split Licence Distribution (Evaluation)

| Licence | Clip Count |
|---|---:|
| `http://creativecommons.org/publicdomain/zero/1.0/` | 4914 |
| `http://creativecommons.org/licenses/by/3.0/` | 3489 |
| `http://creativecommons.org/licenses/by-nc/3.0/` | 1425 |
| `http://creativecommons.org/licenses/sampling+/1.0/` | 403 |

## Candidate Licence Distribution (Development — `dev_candidates.csv`)

- Total candidate clips: 8055
- Missing or unrecognised licences: 0

| Licence | Candidate Clips | Percentage |
|---|---:|---:|
| `http://creativecommons.org/licenses/by/3.0/` | 3503 | 43.49% |
| `http://creativecommons.org/publicdomain/zero/1.0/` | 3473 | 43.12% |
| `http://creativecommons.org/licenses/by-nc/3.0/` | 853 | 10.59% |
| `http://creativecommons.org/licenses/sampling+/1.0/` | 226 | 2.81% |

### Candidate Licences by Category (Development)

| SonicLens Category | Licence | Candidate Clips | Percentage |
|---|---|---:|---:|
| Human Distress | `http://creativecommons.org/licenses/by/3.0/` | 327 | 54.50% |
| Human Distress | `http://creativecommons.org/publicdomain/zero/1.0/` | 192 | 32.00% |
| Human Distress | `http://creativecommons.org/licenses/by-nc/3.0/` | 69 | 11.50% |
| Human Distress | `http://creativecommons.org/licenses/sampling+/1.0/` | 12 | 2.00% |
| Emergency Signals | `http://creativecommons.org/licenses/by/3.0/` | 557 | 43.52% |
| Emergency Signals | `http://creativecommons.org/publicdomain/zero/1.0/` | 557 | 43.52% |
| Emergency Signals | `http://creativecommons.org/licenses/by-nc/3.0/` | 118 | 9.22% |
| Emergency Signals | `http://creativecommons.org/licenses/sampling+/1.0/` | 48 | 3.75% |
| Explosions and Impacts | `http://creativecommons.org/publicdomain/zero/1.0/` | 1108 | 45.54% |
| Explosions and Impacts | `http://creativecommons.org/licenses/by/3.0/` | 1065 | 43.77% |
| Explosions and Impacts | `http://creativecommons.org/licenses/by-nc/3.0/` | 219 | 9.00% |
| Explosions and Impacts | `http://creativecommons.org/licenses/sampling+/1.0/` | 41 | 1.69% |
| Water-related Events | `http://creativecommons.org/licenses/by/3.0/` | 439 | 46.95% |
| Water-related Events | `http://creativecommons.org/publicdomain/zero/1.0/` | 364 | 38.93% |
| Water-related Events | `http://creativecommons.org/licenses/by-nc/3.0/` | 110 | 11.76% |
| Water-related Events | `http://creativecommons.org/licenses/sampling+/1.0/` | 22 | 2.35% |
| Weather Events | `http://creativecommons.org/licenses/by/3.0/` | 495 | 45.54% |
| Weather Events | `http://creativecommons.org/publicdomain/zero/1.0/` | 462 | 42.50% |
| Weather Events | `http://creativecommons.org/licenses/by-nc/3.0/` | 110 | 10.12% |
| Weather Events | `http://creativecommons.org/licenses/sampling+/1.0/` | 20 | 1.84% |
| Rescue and Machinery | `http://creativecommons.org/publicdomain/zero/1.0/` | 817 | 45.90% |
| Rescue and Machinery | `http://creativecommons.org/licenses/by/3.0/` | 644 | 36.18% |
| Rescue and Machinery | `http://creativecommons.org/licenses/by-nc/3.0/` | 234 | 13.15% |
| Rescue and Machinery | `http://creativecommons.org/licenses/sampling+/1.0/` | 85 | 4.78% |

## Candidate Licence Distribution (Evaluation — `eval_candidates.csv`)

- Total candidate clips: 3114
- Missing or unrecognised licences: 0

| Licence | Candidate Clips | Percentage |
|---|---:|---:|
| `http://creativecommons.org/publicdomain/zero/1.0/` | 1551 | 49.81% |
| `http://creativecommons.org/licenses/by/3.0/` | 1096 | 35.20% |
| `http://creativecommons.org/licenses/by-nc/3.0/` | 390 | 12.52% |
| `http://creativecommons.org/licenses/sampling+/1.0/` | 77 | 2.47% |

### Candidate Licences by Category (Evaluation)

| SonicLens Category | Licence | Candidate Clips | Percentage |
|---|---|---:|---:|
| Human Distress | `http://creativecommons.org/publicdomain/zero/1.0/` | 198 | 53.51% |
| Human Distress | `http://creativecommons.org/licenses/by/3.0/` | 126 | 34.05% |
| Human Distress | `http://creativecommons.org/licenses/by-nc/3.0/` | 38 | 10.27% |
| Human Distress | `http://creativecommons.org/licenses/sampling+/1.0/` | 8 | 2.16% |
| Emergency Signals | `http://creativecommons.org/publicdomain/zero/1.0/` | 293 | 50.17% |
| Emergency Signals | `http://creativecommons.org/licenses/by/3.0/` | 187 | 32.02% |
| Emergency Signals | `http://creativecommons.org/licenses/by-nc/3.0/` | 91 | 15.58% |
| Emergency Signals | `http://creativecommons.org/licenses/sampling+/1.0/` | 13 | 2.23% |
| Explosions and Impacts | `http://creativecommons.org/publicdomain/zero/1.0/` | 413 | 49.64% |
| Explosions and Impacts | `http://creativecommons.org/licenses/by/3.0/` | 283 | 34.01% |
| Explosions and Impacts | `http://creativecommons.org/licenses/by-nc/3.0/` | 112 | 13.46% |
| Explosions and Impacts | `http://creativecommons.org/licenses/sampling+/1.0/` | 24 | 2.88% |
| Water-related Events | `http://creativecommons.org/publicdomain/zero/1.0/` | 192 | 48.48% |
| Water-related Events | `http://creativecommons.org/licenses/by/3.0/` | 158 | 39.90% |
| Water-related Events | `http://creativecommons.org/licenses/by-nc/3.0/` | 35 | 8.84% |
| Water-related Events | `http://creativecommons.org/licenses/sampling+/1.0/` | 11 | 2.78% |
| Weather Events | `http://creativecommons.org/publicdomain/zero/1.0/` | 176 | 50.72% |
| Weather Events | `http://creativecommons.org/licenses/by/3.0/` | 142 | 40.92% |
| Weather Events | `http://creativecommons.org/licenses/by-nc/3.0/` | 27 | 7.78% |
| Weather Events | `http://creativecommons.org/licenses/sampling+/1.0/` | 2 | 0.58% |
| Rescue and Machinery | `http://creativecommons.org/publicdomain/zero/1.0/` | 375 | 47.89% |
| Rescue and Machinery | `http://creativecommons.org/licenses/by/3.0/` | 283 | 36.14% |
| Rescue and Machinery | `http://creativecommons.org/licenses/by-nc/3.0/` | 104 | 13.28% |
| Rescue and Machinery | `http://creativecommons.org/licenses/sampling+/1.0/` | 21 | 2.68% |

## Unmapped Vocabulary Labels

- Total FSD50K vocabulary labels: 200
- Mapped FSD50K labels: 34
- Unmapped FSD50K labels: 166

Unmapped labels (alphabetical):

`Accordion`, `Acoustic_guitar`, `Animal`, `Applause`, `Bark`, `Bass_drum`, `Bass_guitar`, `Bathtub_(filling_or_washing)`, `Bell`, `Bicycle`, `Bicycle_bell`, `Bird`, `Bird_vocalization_and_bird_call_and_bird_song`, `Boat_and_Water_vehicle`, `Boiling`, `Bowed_string_instrument`, `Brass_instrument`, `Breathing`, `Burping_and_eructation`, `Bus`, `Buzz`, `Camera`, `Car`, `Car_passing_by`, `Cat`, `Chatter`, `Cheering`, `Chewing_and_mastication`, `Chicken_and_rooster`, `Child_speech_and_kid_speaking`, `Chime`, `Chink_and_clink`, `Chirp_and_tweet`, `Chuckle_and_chortle`, `Church_bell`, `Clapping`, `Clock`, `Coin_(dropping)`, `Computer_keyboard`, `Conversation`, `Cough`, `Cowbell`, `Crackle`, `Crash_cymbal`, `Cricket`, `Crow`, `Crowd`, `Crumpling_and_crinkling`, `Cupboard_open_or_close`, `Cutlery_and_silverware`, `Cymbal`, `Dishes_and_pots_and_pans`, `Dog`, `Domestic_animals_and_pets`, `Domestic_sounds_and_home_sounds`, `Door`, `Doorbell`, `Drawer_open_or_close`, `Drip`, `Drum`, `Drum_kit`, `Electric_guitar`, `Fart`, `Female_singing`, `Female_speech_and_woman_speaking`, `Fill_(with_liquid)`, `Finger_snapping`, `Fire`, `Fireworks`, `Fowl`, `Frog`, `Frying_(food)`, `Giggle`, `Glass`, `Glockenspiel`, `Gong`, `Growling`, `Guitar`, `Gull_and_seagull`, `Gunshot_and_gunfire`, `Hands`, `Harmonica`, `Harp`, `Hi-hat`, `Hiss`, `Human_group_actions`, `Human_voice`, `Idling`, `Insect`, `Keyboard_(musical)`, `Keys_jangling`, `Knock`, `Laughter`, `Liquid`, `Livestock_and_farm_animals_and_working_animals`, `Male_singing`, `Male_speech_and_man_speaking`, `Mallet_percussion`, `Marimba_and_xylophone`, `Mechanical_fan`, `Mechanisms`, `Meow`, `Microwave_oven`, `Motor_vehicle_(road)`, `Motorcycle`, `Music`, `Musical_instrument`, `Organ`, `Packing_tape_and_duct_tape`, `Percussion`, `Piano`, `Plucked_string_instrument`, `Pour`, `Printer`, `Purr`, `Race_car_and_auto_racing`, `Rail_transport`, `Ratchet_and_pawl`, `Rattle`, `Rattle_(instrument)`, `Respiratory_sounds`, `Ringtone`, `Run`, `Scissors`, `Scratching_(performance_technique)`, `Screech`, `Sigh`, `Singing`, `Sink_(filling_or_washing)`, `Skateboard`, `Sliding_door`, `Snare_drum`, `Sneeze`, `Speech`, `Speech_synthesizer`, `Squeak`, `Strum`, `Subway_and_metro_and_underground`, `Tabla`, `Tambourine`, `Tap`, `Tearing`, `Telephone`, `Tick`, `Tick-tock`, `Toilet_flush`, `Traffic_noise_and_roadway_noise`, `Train`, `Trickle_and_dribble`, `Truck`, `Trumpet`, `Typewriter`, `Typing`, `Vehicle`, `Vehicle_horn_and_car_horn_and_honking`, `Walk_and_footsteps`, `Water`, `Water_tap_and_faucet`, `Whispering`, `Whoosh_and_swoosh_and_swish`, `Wild_animals`, `Wind_chime`, `Wind_instrument_and_woodwind_instrument`, `Wood`, `Writing`, `Zipper_(clothing)`

## Validation Result

- Status: **PASSED**
- Dev/Eval clip ID overlap: 0
