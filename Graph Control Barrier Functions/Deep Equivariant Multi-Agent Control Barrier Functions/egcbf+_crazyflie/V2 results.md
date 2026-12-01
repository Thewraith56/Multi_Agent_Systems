# Results(V2-velocity-reference)
The envronment: 
Wind,
obstacles (0.625 /m^3), density-randomised training with N = 8. Evaluation: box l = 4 m, 16 episodes x 512 steps,
N = 8, 32, 64, 128, 256  with and without
obstacles, identical test seeds for every method. Raw data: `combined_results.csv`


Main tables (%; obstacle-free / with obstacles):

### Safe % (agents never colliding)
| N | A | A-aug | B | C |
|---|---|---|---|---|
| 8 | 100.0 / 85.9 | 100.0 / 79.7 | 100.0 / 82.0 | 96.9 / 70.3 |
| 32 | 98.2 / 84.0 | 94.5 / 75.8 | 92.8 / 82.0 | 88.5 / 65.2 |
| 64 | 92.8 / 77.6 | 93.6 / 70.6 | 87.1 / 75.9 | 78.0 / 52.2 |
| 128 | 77.2 / 59.2 | 77.8 / 59.1 | 80.9 / 70.4 | 58.9 / 35.6 |
| 256 | 46.7 / 35.3 | 55.5 / 43.0 | 67.8 / 61.2 | 38.3 / 19.4 |

### Reach % (goal reached at any time)
| N |  A | A-aug | B | C |
|---|---|---|---|---|
| 8 | 98.4 / 89.8 | 2.3 / 0.8 | 0.0 / 0.0 | 61.7 / 28.1 |
| 32 |95.5 / 87.3 | 3.5 / 0.8 | 0.0 / 0.2 | 60.0 / 23.8 |
| 64 |  89.8 / 79.2 | 2.1 / 0.5 | 0.7 / 0.0 | 52.8 / 20.9 |
| 128 | 75.5 / 60.6 | 1.9 / 0.5 | 0.2 / 0.2 | 34.3 / 15.3 |
| 256 | 49.8 / 38.9 | 1.0 / 0.3 | 0.1 / 0.1 | 17.5 / 7.5 |

### Success % (safe AND reached)
| N | A | A-aug | B | C |
|---|---|---|---|---|
| 8 | 98.4 / 79.7 | 2.3 / 0.8 | 0.0 / 0.0 | 60.2 / 21.1 |
| 32 | 93.9 / 74.0 | 3.3 / 0.6 | 0.0 / 0.2 | 53.9 / 18.4 |
| 64 | 84.0 / 63.6 | 2.1 / 0.4 | 0.6 / 0.0 | 43.3 / 14.3 |
| 128 | 62.6 / 42.6 | 1.7 / 0.4 | 0.2 / 0.1 | 23.5 / 7.8 |
| 256 | 33.7 / 22.9 | 0.9 / 0.1 | 0.0 / 0.1 | 9.2 / 2.3 |



## Max tilt
A 18–65° (grows with N); 
A-aug 16–38°;
B 34–46°; 
C 19–48°.

## Findings



1. **EGCBF+ yaw (B) never learned to reach goals** 
 Its higher "safe %" at high N  is therefore not a win: it is safety by not
 pursuing the goal, success ≈ 0. 
 Tilt is high (34–46°), so the agents are not simply hovering. In the v1
   (interface C)  the same arm did reach goals, so this is specific to v2.
4. **GCBF+ with augmentation (A-aug) also failed liveness**  and has the highest CBF-violation rate and many floor hits.
5. **EGCBF+ SE(3) (C)** reaches goals partially (17–62% obstacle-free).
6. The learned CBFs classify safe/unsafe states equally well in all arms (99–100%) and the CBF condition holds
   on 90–99% of training samples; the arms differ in the **policy** (liveness, aggressiveness), not in the
   certificate's classification accuracy.



