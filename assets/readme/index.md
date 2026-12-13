# README GIFs

Animated GIFs of the final planner on navtest for the repository README: consecutive navtest frames (0.5 s apart) of
one drive, each frame showing the front-left / front / front-right cameras with the plan projected onto the road, and a
bird's-eye view with the 64 candidates the consistency rule chooses from (the mixture's 64 best: log p + 10 log
predicted score), the chosen plan (mixture + consistency rule n 64, the best navtest rule) and the logged human.
The title gives the logged speed (the car follows the recorded drive; the model only plans) and how far the plan and
the human get in 4 s.
Model: RL-3 rl3_b0.005_ep01 with its start model's sub-score heads (p3_aux_policy_ep03); scores: the official per-scene
navtest EPDMS of the chosen plans.

The drives illustrate typical situations and are chosen by fixed rules, without hand picking, on --window consecutive
navtest scenes. Only windows in which every plan scores at least --min-score qualify, so the GIFs show success cases,
not a random sample; failure cases are discussed in Chapter 6 of the thesis. At most one drive is taken per log, at
random among the qualifying windows (--seed).

- left_turn: heading change over the window of at least +60 deg.
- right_turn: heading change of at most -45 deg (at -60 deg, 16 windows turn far enough, but each has a plan below
  the minimum score).
- stop_and_go: speed below 0.3 m/s and above 5 m/s within the window.
- busy_traffic: among the qualifying windows, the top 10 % by the mean number of vehicles, pedestrians and bicycles
  within 30 m, with a mean speed above 2 m/s.

Needs the test sensor image mounted (squashfuse) and the environment of bashrc. CPU only.

| GIF | first token | last token | log | EPDMS min / mean |
|---|---|---|---|---|
| `left_turn.gif` | acd37cf126fa5a59 | c0475666b2a55982 | 2021.06.03.17.06.58_veh-35_02943_03220 | 0.88 / 0.91 |
| `right_turn.gif` | 7758c231f45d51de | 645f5f6b94345fc3 | 2021.10.06.08.16.17_veh-52_01949_02501 | 0.86 / 0.90 |
| `stop_and_go.gif` | 260f5d5245015db6 | c10ed86969435545 | 2021.06.28.16.57.59_veh-26_00016_00484 | 0.86 / 0.96 |
| `busy_traffic.gif` | 6e67504ab65f5314 | e717645716555e33 | 2021.06.03.18.47.39_veh-35_00257_00492 | 0.90 / 0.94 |
