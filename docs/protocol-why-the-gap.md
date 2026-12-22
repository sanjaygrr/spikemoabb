# Why does CSP+LIF lose on PhysionetMI? (written before any score was seen, 2026-12-22)

CSP+LIF ties with CSP+LDA on BNCI2014_001 (144 trials per session, 22 channels) and loses by 0.027 AUC on PhysionetMI (about 45 trials, 64 channels). This run changes trials and channels separately, inside each dataset.

Δ is the AUC of CSP+LIF minus CSP+LDA, on the same 5 stratified folds (seed 42), with CSP refitted in every fold. Same preprocessing and settings as before, nothing tuned.

| Condition | Dataset | Trials | Channels |
|---|---|---|---|
| B-full | BNCI2014_001 | 144 | 22 |
| B-few | BNCI2014_001 | 45 (22 + 23), 10 random draws per session | 22 |
| P-full | PhysionetMI | all | 64 |
| P-motor | PhysionetMI | all | the 22 of BNCI2014_001 |
| P-random | PhysionetMI | all | 22 at random, 5 draws |

Folds, draws and sessions are averaged first, so each person counts once. Bootstrap 95% CI over people (10,000 draws).

- **Trials:** Δ(B-few) − Δ(B-full). Fewer trials open the gap if the CI is below 0.
- **Channels:** Δ(P-motor) − Δ(P-full). Fewer channels close the gap if the CI is above 0.
- **P-random** tells the number of channels apart from their position.
- If a CI contains 0, the answer for that factor is "not shown", not "no effect". With 9 people the trials test is weak. An interaction (few trials and many channels at once) can only be seen in PhysionetMI.
- **Check:** B-full and P-full must reproduce the published AUCs.
- AUCs of both pipelines are reported next to the differences, whichever way it goes.
