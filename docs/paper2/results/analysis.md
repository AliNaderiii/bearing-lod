# Paper 2 preregistered analysis

Primary metric: `macro_f1_nd` (non-finite window = error).

## H3_primary: phyq_lsl_front - phyq_nomed — NOT supported

| condition | n | mean diff | one-sided 95% LB | non-inferior |
|---|---|---|---|---|
| clean | 34 | 1.06 | 0.78 | True |
| white|absolute|0 | 34 | -0.02 | -0.54 | True |
| white|absolute|-6 | 34 | -1.48 | -2.14 | False |
| white|absolute|-10 | 34 | -1.44 | -2.13 | False |

## H3_secondary: noquad_lsl - phyq_linear — NOT supported

| condition | n | mean diff | one-sided 95% LB | non-inferior |
|---|---|---|---|---|
| clean | 34 | -1.57 | -1.78 | False |
| white|absolute|0 | 34 | -1.06 | -1.53 | False |
| white|absolute|-6 | 34 | -0.83 | -1.53 | False |
| white|absolute|-10 | 34 | -0.34 | -1.03 | False |

## Holm family (6 contrasts, one-sided Wilcoxon)

| contrast | n | mean diff | 95% CI | p | p_Holm | reject |
|---|---|---|---|---|---|---|
| phyq_lsl_front vs phyq_nomed | sas1.0|absolute|-6 | 34 | 51.69 | [50.71, 52.23] | 1.826e-07 | 5.477e-07 | True |
| phyq_lsl_front vs phyq_nomed | sas1.5|absolute|-6 | 34 | 58.08 | [57.07, 58.78] | 1.826e-07 | 5.477e-07 | True |
| phyq_lsl_front vs phyq_nomed | classa0.1_0.01|absolute|-6 | 34 | 45.79 | [44.74, 46.44] | 1.473e-08 | 5.891e-08 | True |
| noquad_lsl vs phyq_linear | sas1.0|absolute|-6 | 34 | 46.18 | [45.07, 46.76] | 5.821e-11 | 3.492e-10 | True |
| noquad_lsl vs phyq_linear | sas1.5|absolute|-6 | 34 | 44.69 | [43.65, 45.42] | 5.821e-11 | 3.492e-10 | True |
| noquad_lsl vs phyq_linear | classa0.1_0.01|absolute|-6 | 34 | 53.80 | [52.92, 54.47] | 2.185e-07 | 5.477e-07 | True |

## H4 (Tier-A LSL arms): 0/10478580 non-finite, missing runs 0 — SUPPORTED

## H5

| family | n | gain R2 | gain R3 | ratio | 95% CI | status |
|---|---|---|---|---|---|---|
| sas1.0 | 18 | 50.50 | 58.68 | 0.86 | [0.73, 0.99] | supported |
| sas1.5 | 18 | 46.78 | 61.08 | 0.77 | [0.66, 0.87] | not supported |
| classa0.1_0.01 | 18 | 57.19 | 65.50 | 0.87 | [0.75, 0.99] | supported |
