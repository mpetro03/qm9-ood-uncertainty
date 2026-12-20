MAE in meV, mean over seeds, 95% bootstrap CI over test molecules.
OOD penalty = MAE(split) − MAE(random), same model.

### GAP

| Split | Model | n test | MAE [95% CI] | OOD penalty [95% CI] |
|---|---|---:|---|---|
| random | control: train mean | 12901 | 1077 [1064, 1088] | — |
| random | gbm-fp+desc | 12901 | 141 [138, 144] | — |
| random | schnet | 12901 | 54 [53, 55] | — |
| scaffold_balanced | control: train mean | 12902 | 1078 [1067, 1090] | +2 [-15, +19] |
| scaffold_balanced | gbm-fp+desc | 12902 | 183 [180, 186] | +43 [+39, +47] |
| scaffold_balanced | schnet | 12902 | 82 [81, 83] | +29 [+27, +30] |
| scaffold | control: train mean | 12902 | 1132 [1120, 1146] | +56 [+38, +74] |
| scaffold | gbm-fp+desc | 12902 | 294 [289, 300] | +154 [+148, +159] |
| scaffold | schnet | 12902 | 173 [170, 177] | +120 [+116, +124] |
| size | control: train mean | 13840 | 1600 [1586, 1613] | +523 [+506, +540] |
| size | gbm-fp+desc | 13840 | 403 [397, 409] | +262 [+256, +269] |
| size | schnet | 13840 | 59 [58, 60] | +5 [+4, +7] |

### HOMO

| Split | Model | n test | MAE [95% CI] | OOD penalty [95% CI] |
|---|---|---:|---|---|
| random | control: train mean | 12901 | 439 [432, 446] | — |
| random | gbm-fp+desc | 12901 | 99 [97, 101] | — |
| scaffold_balanced | control: train mean | 12902 | 376 [370, 381] | -63 [-73, -54] |
| scaffold_balanced | gbm-fp+desc | 12902 | 131 [129, 133] | +32 [+29, +35] |
| scaffold | control: train mean | 12902 | 433 [426, 439] | -6 [-15, +4] |
| scaffold | gbm-fp+desc | 12902 | 189 [186, 193] | +90 [+86, +94] |
| size | control: train mean | 13840 | 344 [339, 349] | -95 [-104, -87] |
| size | gbm-fp+desc | 13840 | 136 [134, 138] | +37 [+34, +40] |

### LUMO

| Split | Model | n test | MAE [95% CI] | OOD penalty [95% CI] |
|---|---|---:|---|---|
| random | control: train mean | 12901 | 1051 [1039, 1064] | — |
| random | gbm-fp+desc | 12901 | 111 [109, 114] | — |
| scaffold_balanced | control: train mean | 12902 | 1047 [1035, 1059] | -4 [-21, +12] |
| scaffold_balanced | gbm-fp+desc | 12902 | 137 [135, 139] | +26 [+22, +29] |
| scaffold | control: train mean | 12902 | 1096 [1084, 1110] | +45 [+26, +64] |
| scaffold | gbm-fp+desc | 12902 | 246 [241, 251] | +135 [+130, +140] |
| size | control: train mean | 13840 | 1537 [1527, 1547] | +485 [+470, +500] |
| size | gbm-fp+desc | 13840 | 239 [235, 244] | +128 [+124, +133] |
