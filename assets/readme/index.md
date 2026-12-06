# README GIFs

Animated GIFs of the final planner on navtest for the repository README: consecutive navtest frames (0.5 s apart) of
one drive, each frame showing the front-left / front / front-right cameras with the plan projected onto the road, and a
bird's-eye view with the 64 candidates the consistency rule chooses from (the mixture's 64 best: log p + 10 log
predicted score), the chosen plan (mixture + consistency rule n 64, the best navtest rule) and the logged human.
The title gives the logged speed (the car follows the recorded drive; the model only plans) and how far the plan and
the human get in 4 s.
Model: RL-3 rl3_b0.005_ep01 with its start model's sub-score heads (p3_aux_policy_ep03); scores: the official per-scene
navtest EPDMS of the chosen plans.

Drives are chosen by fixed rules on --window consecutive navtest scenes (no hand picking; every chosen plan scores
>= --min-score, at most one drive per log, random among the qualifying windows, --seed):
  left_turn     heading change over the window >= +60 deg
  right_turn    heading change <= -45 deg (at -60 deg no window has every plan >= 0.8: 16 windows, all with a
                lower-scored frame)
  stop_and_go   speed below 0.3 m/s and above 5 m/s within the window
  busy_traffic  the most vehicles + pedestrians + bicycles within 30 m (mean over the window; top 10 %), moving > 2 m/s
Needs the test sensor image mounted (squashfuse) and the environment of bashrc. CPU only.

| GIF | first token | last token | log | EPDMS min / mean |
|---|---|---|---|---|
| `left_turn.gif` | acd37cf126fa5a59 | c0475666b2a55982 | 2021.06.03.17.06.58_veh-35_02943_03220 | 0.88 / 0.91 |
| `right_turn.gif` | 7758c231f45d51de | 645f5f6b94345fc3 | 2021.10.06.08.16.17_veh-52_01949_02501 | 0.86 / 0.90 |
| `stop_and_go.gif` | 260f5d5245015db6 | c10ed86969435545 | 2021.06.28.16.57.59_veh-26_00016_00484 | 0.86 / 0.96 |
| `busy_traffic.gif` | 6e67504ab65f5314 | e717645716555e33 | 2021.06.03.18.47.39_veh-35_00257_00492 | 0.90 / 0.94 |
