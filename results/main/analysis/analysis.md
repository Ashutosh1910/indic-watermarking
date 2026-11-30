# Analysis: /scratch/jagatsesh/wm/indic-watermarking/dump/main

Flag: z > 3.0. strength = z / sqrt(n_scored). f = share of the passage the model wrote. CIs: 95% cluster bootstrap over pair_id, 1000 resamples. Definitions: promptset/ANALYSIS.md.

## Primary: Hindi minus English strength (same_tokens, cutoff 400)

| stream | phase | level | k | strength_hi | strength_en | gap_hi_minus_en | ci_lo | ci_hi | pairing |
|---|---|---|---|---|---|---|---|---|---|
| ctrl | control | G |  | -0.003 | -0.002 | -0.001 | -0.009 | 0.007 | paired |
| human.edit_anchors | human | human |  | -0.007 | -0.002 | -0.004 | -0.013 | 0.004 | independent |
| human.pool | human | human |  | -0.008 | 0.001 | -0.009 | -0.011 | -0.006 | independent |
| wm | ai_matched | G_title |  | 0.147 | 0.291 | -0.144 | -0.153 | -0.134 | independent |
| wm | ai_matched | O_outline |  | 0.082 | 0.299 | -0.217 | -0.225 | -0.209 | independent |
| wm | ai_prompt | G |  | 0.150 | 0.278 | -0.126 | -0.135 | -0.118 | paired |
| wm | continue | C_continue | 25 | -0.004 | 0.110 | -0.113 | -0.125 | -0.101 | independent |
| wm | continue | C_continue | 50 | -0.007 | 0.022 | -0.029 | -0.038 | -0.020 | independent |
| wm | continue | C_continue | 75 | -0.007 | 0.005 | -0.012 | -0.020 | -0.004 | independent |
| wm | edit | L1_proofread |  | -0.004 | -0.001 | -0.004 | -0.012 | 0.005 | independent |
| wm | edit | L2_polish |  | 0.012 | 0.013 | -0.002 | -0.011 | 0.007 | independent |
| wm | edit | L3_paraphrase |  | 0.041 | 0.111 | -0.070 | -0.081 | -0.059 | independent |
| wm | edit | L4_rewrite |  | 0.089 | 0.190 | -0.101 | -0.113 | -0.086 | independent |

## Calibration (human text and unwatermarked control)

Under the null z is N(0,1): mean near 0, sd near 1, small KS distance. FPR counts are small, so read the z distribution first.

| stream | language | view | cutoff | n | mean_z | sd_z | ks_distance | flagged | fpr | fpr_ci_hi | expected_fpr | mean_mask_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | en | same_tokens | 200 | 357 | -0.043 | 1.039 | 0.035 | 1 | 0.003 | 0.016 | 0.001 | 0.004 |
| ctrl | en | same_tokens | 400 | 359 | -0.038 | 1.072 | 0.055 | 1 | 0.003 | 0.016 | 0.001 | 0.009 |
| ctrl | en | same_tokens | 800 | 179 | -0.073 | 1.025 | 0.077 | 0 | 0.000 | 0.021 | 0.001 | 0.022 |
| ctrl | en | same_tokens | 1500 | 102 | -0.148 | 0.983 | 0.131 | 0 | 0.000 | 0.036 | 0.001 | 0.067 |
| ctrl | en | same_words | 100 | 359 | 0.010 | 0.982 | 0.028 | 0 | 0.000 | 0.011 | 0.001 | 0.002 |
| ctrl | en | same_words | 200 | 360 | -0.009 | 1.037 | 0.030 | 1 | 0.003 | 0.016 | 0.001 | 0.005 |
| ctrl | en | same_words | 400 | 179 | -0.146 | 1.034 | 0.097 | 0 | 0.000 | 0.021 | 0.001 | 0.012 |
| ctrl | en | same_words | 800 | 178 | -0.085 | 1.039 | 0.084 | 0 | 0.000 | 0.021 | 0.001 | 0.027 |
| ctrl | en | same_words | 1200 | 123 | -0.111 | 0.988 | 0.105 | 0 | 0.000 | 0.030 | 0.001 | 0.057 |
| ctrl | hi | same_tokens | 200 | 356 | -0.043 | 0.971 | 0.045 | 1 | 0.003 | 0.016 | 0.001 | 0.060 |
| ctrl | hi | same_tokens | 400 | 353 | -0.055 | 0.910 | 0.063 | 0 | 0.000 | 0.011 | 0.001 | 0.150 |
| ctrl | hi | same_tokens | 800 | 357 | -0.030 | 0.954 | 0.050 | 0 | 0.000 | 0.011 | 0.001 | 0.261 |
| ctrl | hi | same_tokens | 1500 | 183 | -0.056 | 0.920 | 0.062 | 1 | 0.005 | 0.030 | 0.001 | 0.384 |
| ctrl | hi | same_words | 100 | 359 | -0.037 | 0.930 | 0.073 | 0 | 0.000 | 0.011 | 0.001 | 0.169 |
| ctrl | hi | same_words | 200 | 359 | -0.039 | 0.974 | 0.063 | 1 | 0.003 | 0.016 | 0.001 | 0.285 |
| ctrl | hi | same_words | 400 | 174 | -0.012 | 0.970 | 0.041 | 1 | 0.006 | 0.032 | 0.001 | 0.424 |
| ctrl | hi | same_words | 800 | 176 | -0.056 | 0.992 | 0.074 | 1 | 0.006 | 0.031 | 0.001 | 0.586 |
| ctrl | hi | same_words | 1200 | 125 | 0.026 | 1.119 | 0.064 | 2 | 0.016 | 0.056 | 0.001 | 0.698 |
| human.edit_anchors | en | same_tokens | 200 | 535 | -0.018 | 0.972 | 0.037 | 0 | 0.000 | 0.007 | 0.001 | 0.007 |
| human.edit_anchors | en | same_tokens | 400 | 550 | -0.047 | 0.917 | 0.059 | 0 | 0.000 | 0.007 | 0.001 | 0.009 |
| human.edit_anchors | en | same_tokens | 800 | 414 | -0.086 | 1.058 | 0.062 | 0 | 0.000 | 0.009 | 0.001 | 0.012 |
| human.edit_anchors | en | same_tokens | 1500 | 204 | -0.073 | 1.000 | 0.086 | 2 | 0.010 | 0.035 | 0.001 | 0.014 |
| human.edit_anchors | en | same_words | 100 | 549 | -0.076 | 0.943 | 0.054 | 0 | 0.000 | 0.007 | 0.001 | 0.005 |
| human.edit_anchors | en | same_words | 200 | 534 | -0.009 | 0.949 | 0.037 | 0 | 0.000 | 0.007 | 0.001 | 0.008 |
| human.edit_anchors | en | same_words | 400 | 501 | -0.002 | 0.974 | 0.039 | 0 | 0.000 | 0.008 | 0.001 | 0.010 |
| human.edit_anchors | en | same_words | 800 | 293 | -0.079 | 1.003 | 0.055 | 0 | 0.000 | 0.013 | 0.001 | 0.012 |
| human.edit_anchors | en | same_words | 1200 | 206 | -0.052 | 0.970 | 0.090 | 1 | 0.005 | 0.027 | 0.001 | 0.013 |
| human.edit_anchors | hi | same_tokens | 200 | 544 | -0.137 | 0.928 | 0.090 | 0 | 0.000 | 0.007 | 0.001 | 0.051 |
| human.edit_anchors | hi | same_tokens | 400 | 558 | -0.125 | 0.926 | 0.081 | 0 | 0.000 | 0.007 | 0.001 | 0.098 |
| human.edit_anchors | hi | same_tokens | 800 | 530 | -0.195 | 0.994 | 0.082 | 0 | 0.000 | 0.007 | 0.001 | 0.144 |
| human.edit_anchors | hi | same_tokens | 1500 | 558 | -0.206 | 0.979 | 0.111 | 0 | 0.000 | 0.007 | 0.001 | 0.188 |
| human.edit_anchors | hi | same_words | 100 | 549 | -0.149 | 0.964 | 0.088 | 0 | 0.000 | 0.007 | 0.001 | 0.106 |
| human.edit_anchors | hi | same_words | 200 | 551 | -0.176 | 0.987 | 0.087 | 0 | 0.000 | 0.007 | 0.001 | 0.155 |
| human.edit_anchors | hi | same_words | 400 | 281 | -0.267 | 1.011 | 0.135 | 0 | 0.000 | 0.013 | 0.001 | 0.198 |
| human.edit_anchors | hi | same_words | 800 | 288 | -0.365 | 1.061 | 0.170 | 0 | 0.000 | 0.013 | 0.001 | 0.220 |
| human.edit_anchors | hi | same_words | 1200 | 284 | -0.393 | 1.102 | 0.170 | 0 | 0.000 | 0.013 | 0.001 | 0.227 |
| human.pool | en | same_tokens | 200 | 3730 | 0.011 | 0.996 | 0.013 | 3 | 0.001 | 0.002 | 0.001 | 0.009 |
| human.pool | en | same_tokens | 400 | 3740 | 0.015 | 0.987 | 0.013 | 1 | 0.000 | 0.002 | 0.001 | 0.011 |
| human.pool | en | same_tokens | 800 | 3257 | -0.008 | 0.998 | 0.009 | 3 | 0.001 | 0.003 | 0.001 | 0.015 |
| human.pool | en | same_tokens | 1500 | 1511 | 0.011 | 0.984 | 0.032 | 4 | 0.003 | 0.007 | 0.001 | 0.017 |
| human.pool | en | same_words | 100 | 3731 | -0.010 | 0.994 | 0.011 | 5 | 0.001 | 0.003 | 0.001 | 0.009 |
| human.pool | en | same_words | 200 | 3727 | 0.011 | 0.983 | 0.012 | 4 | 0.001 | 0.003 | 0.001 | 0.009 |
| human.pool | en | same_words | 400 | 3754 | 0.011 | 0.987 | 0.016 | 4 | 0.001 | 0.003 | 0.001 | 0.012 |
| human.pool | en | same_words | 800 | 2705 | -0.022 | 0.998 | 0.012 | 3 | 0.001 | 0.003 | 0.001 | 0.015 |
| human.pool | en | same_words | 1200 | 1515 | 0.010 | 0.989 | 0.025 | 3 | 0.002 | 0.006 | 0.001 | 0.018 |
| human.pool | hi | same_tokens | 200 | 2054 | -0.085 | 0.993 | 0.039 | 1 | 0.000 | 0.003 | 0.001 | 0.051 |
| human.pool | hi | same_tokens | 400 | 2084 | -0.143 | 0.968 | 0.069 | 2 | 0.001 | 0.003 | 0.001 | 0.094 |
| human.pool | hi | same_tokens | 800 | 2050 | -0.187 | 0.976 | 0.072 | 1 | 0.000 | 0.003 | 0.001 | 0.143 |
| human.pool | hi | same_tokens | 1500 | 2071 | -0.190 | 0.976 | 0.082 | 1 | 0.000 | 0.003 | 0.001 | 0.187 |
| human.pool | hi | same_words | 100 | 2090 | -0.166 | 0.954 | 0.070 | 2 | 0.001 | 0.003 | 0.001 | 0.104 |
| human.pool | hi | same_words | 200 | 2102 | -0.174 | 0.995 | 0.073 | 0 | 0.000 | 0.002 | 0.001 | 0.153 |
| human.pool | hi | same_words | 400 | 2124 | -0.204 | 0.997 | 0.089 | 1 | 0.000 | 0.003 | 0.001 | 0.197 |
| human.pool | hi | same_words | 800 | 2165 | -0.312 | 1.024 | 0.129 | 1 | 0.000 | 0.003 | 0.001 | 0.219 |
| human.pool | hi | same_words | 1200 | 2146 | -0.373 | 1.038 | 0.167 | 2 | 0.001 | 0.003 | 0.001 | 0.226 |

## Strength and detection per cell

| stream | phase | language | level | k | view | cutoff | n | n_clusters | detection_rate | detection_ci_lo | detection_ci_hi | mean_strength | strength_ci_lo | strength_ci_hi | gb_strength | mean_f_words | mean_mask_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | control | en | G |  | same_tokens | 200 | 357 | 357 | 0.003 | 0.000 | 0.008 | -0.003 | -0.011 | 0.005 | -0.003 | 1.000 | 0.004 |
| ctrl | control | en | G |  | same_tokens | 400 | 359 | 359 | 0.003 | 0.000 | 0.008 | -0.002 | -0.007 | 0.004 | -0.002 | 1.000 | 0.009 |
| ctrl | control | en | G |  | same_tokens | 800 | 179 | 179 | 0.000 | 0.000 | 0.000 | -0.003 | -0.008 | 0.002 | -0.003 | 1.000 | 0.022 |
| ctrl | control | en | G |  | same_tokens | 1500 | 102 | 102 | 0.000 | 0.000 | 0.000 | -0.004 | -0.009 | 0.001 | -0.003 | 1.000 | 0.067 |
| ctrl | control | en | G |  | same_words | 100 | 359 | 359 | 0.000 | 0.000 | 0.000 | 0.001 | -0.009 | 0.011 | 0.001 | 1.000 | 0.002 |
| ctrl | control | en | G |  | same_words | 200 | 360 | 360 | 0.003 | 0.000 | 0.008 | -0.001 | -0.008 | 0.007 | -0.001 | 1.000 | 0.005 |
| ctrl | control | en | G |  | same_words | 400 | 179 | 179 | 0.000 | 0.000 | 0.000 | -0.007 | -0.014 | -0.000 | -0.007 | 1.000 | 0.012 |
| ctrl | control | en | G |  | same_words | 800 | 178 | 178 | 0.000 | 0.000 | 0.000 | -0.003 | -0.008 | 0.002 | -0.003 | 1.000 | 0.027 |
| ctrl | control | en | G |  | same_words | 1200 | 123 | 123 | 0.000 | 0.000 | 0.000 | -0.003 | -0.008 | 0.002 | -0.002 | 1.000 | 0.057 |
| ctrl | control | hi | G |  | same_tokens | 200 | 356 | 356 | 0.003 | 0.000 | 0.008 | -0.005 | -0.014 | 0.003 | -0.005 | 1.000 | 0.060 |
| ctrl | control | hi | G |  | same_tokens | 400 | 353 | 353 | 0.000 | 0.000 | 0.000 | -0.003 | -0.008 | 0.003 | -0.003 | 1.000 | 0.150 |
| ctrl | control | hi | G |  | same_tokens | 800 | 357 | 357 | 0.000 | 0.000 | 0.000 | -0.001 | -0.005 | 0.003 | -0.001 | 1.000 | 0.261 |
| ctrl | control | hi | G |  | same_tokens | 1500 | 183 | 183 | 0.005 | 0.000 | 0.016 | -0.002 | -0.007 | 0.003 | -0.002 | 1.000 | 0.384 |
| ctrl | control | hi | G |  | same_words | 100 | 359 | 359 | 0.000 | 0.000 | 0.000 | -0.002 | -0.007 | 0.003 | -0.002 | 1.000 | 0.169 |
| ctrl | control | hi | G |  | same_words | 200 | 359 | 359 | 0.003 | 0.000 | 0.008 | -0.001 | -0.006 | 0.003 | -0.001 | 1.000 | 0.285 |
| ctrl | control | hi | G |  | same_words | 400 | 174 | 174 | 0.006 | 0.000 | 0.017 | -0.000 | -0.005 | 0.005 | -0.000 | 1.000 | 0.424 |
| ctrl | control | hi | G |  | same_words | 800 | 176 | 176 | 0.006 | 0.000 | 0.017 | -0.002 | -0.006 | 0.002 | -0.002 | 1.000 | 0.586 |
| ctrl | control | hi | G |  | same_words | 1200 | 125 | 125 | 0.016 | 0.000 | 0.040 | 0.001 | -0.005 | 0.006 | 0.000 | 1.000 | 0.698 |
| human.edit_anchors | human | en | human |  | same_tokens | 200 | 535 | 280 | 0.000 | 0.000 | 0.000 | -0.001 | -0.010 | 0.007 | -0.001 | 0.000 | 0.007 |
| human.edit_anchors | human | en | human |  | same_tokens | 400 | 550 | 287 | 0.000 | 0.000 | 0.000 | -0.002 | -0.008 | 0.003 | -0.002 | 0.000 | 0.009 |
| human.edit_anchors | human | en | human |  | same_tokens | 800 | 414 | 246 | 0.000 | 0.000 | 0.000 | -0.003 | -0.008 | 0.002 | -0.003 | 0.000 | 0.012 |
| human.edit_anchors | human | en | human |  | same_tokens | 1500 | 204 | 128 | 0.010 | 0.000 | 0.031 | -0.002 | -0.007 | 0.002 | -0.002 | 0.000 | 0.014 |
| human.edit_anchors | human | en | human |  | same_words | 100 | 549 | 287 | 0.000 | 0.000 | 0.000 | -0.007 | -0.019 | 0.003 | -0.007 | 0.000 | 0.005 |
| human.edit_anchors | human | en | human |  | same_words | 200 | 534 | 281 | 0.000 | 0.000 | 0.000 | -0.001 | -0.008 | 0.007 | -0.001 | 0.000 | 0.008 |
| human.edit_anchors | human | en | human |  | same_words | 400 | 501 | 285 | 0.000 | 0.000 | 0.000 | -0.000 | -0.006 | 0.005 | -0.000 | 0.000 | 0.010 |
| human.edit_anchors | human | en | human |  | same_words | 800 | 293 | 196 | 0.000 | 0.000 | 0.000 | -0.003 | -0.007 | 0.002 | -0.003 | 0.000 | 0.012 |
| human.edit_anchors | human | en | human |  | same_words | 1200 | 206 | 128 | 0.005 | 0.000 | 0.015 | -0.001 | -0.006 | 0.003 | -0.001 | 0.000 | 0.013 |
| human.edit_anchors | human | hi | human |  | same_tokens | 200 | 544 | 272 | 0.000 | 0.000 | 0.000 | -0.011 | -0.020 | -0.002 | -0.011 | 0.000 | 0.051 |
| human.edit_anchors | human | hi | human |  | same_tokens | 400 | 558 | 279 | 0.000 | 0.000 | 0.000 | -0.007 | -0.013 | -0.001 | -0.007 | 0.000 | 0.098 |
| human.edit_anchors | human | hi | human |  | same_tokens | 800 | 530 | 265 | 0.000 | 0.000 | 0.000 | -0.008 | -0.012 | -0.003 | -0.008 | 0.000 | 0.144 |
| human.edit_anchors | human | hi | human |  | same_tokens | 1500 | 558 | 279 | 0.000 | 0.000 | 0.000 | -0.006 | -0.009 | -0.003 | -0.006 | 0.000 | 0.188 |
| human.edit_anchors | human | hi | human |  | same_words | 100 | 549 | 275 | 0.000 | 0.000 | 0.000 | -0.008 | -0.013 | -0.002 | -0.007 | 0.000 | 0.106 |
| human.edit_anchors | human | hi | human |  | same_words | 200 | 551 | 282 | 0.000 | 0.000 | 0.000 | -0.007 | -0.011 | -0.002 | -0.006 | 0.000 | 0.155 |
| human.edit_anchors | human | hi | human |  | same_words | 400 | 281 | 281 | 0.000 | 0.000 | 0.000 | -0.007 | -0.010 | -0.004 | -0.007 | 0.000 | 0.198 |
| human.edit_anchors | human | hi | human |  | same_words | 800 | 288 | 288 | 0.000 | 0.000 | 0.000 | -0.007 | -0.009 | -0.005 | -0.007 | 0.000 | 0.220 |
| human.edit_anchors | human | hi | human |  | same_words | 1200 | 284 | 284 | 0.000 | 0.000 | 0.000 | -0.006 | -0.008 | -0.004 | -0.006 | 0.000 | 0.227 |
| human.pool | human | en | human |  | same_tokens | 200 | 3730 | 3730 | 0.001 | 0.000 | 0.002 | 0.001 | -0.001 | 0.003 | 0.001 | 0.000 | 0.009 |
| human.pool | human | en | human |  | same_tokens | 400 | 3740 | 3740 | 0.000 | 0.000 | 0.001 | 0.001 | -0.001 | 0.003 | 0.001 | 0.000 | 0.011 |
| human.pool | human | en | human |  | same_tokens | 800 | 3257 | 3257 | 0.001 | 0.000 | 0.002 | -0.000 | -0.002 | 0.001 | 0.000 | 0.000 | 0.015 |
| human.pool | human | en | human |  | same_tokens | 1500 | 1511 | 1511 | 0.003 | 0.000 | 0.005 | 0.000 | -0.001 | 0.002 | 0.000 | 0.000 | 0.017 |
| human.pool | human | en | human |  | same_words | 100 | 3731 | 3731 | 0.001 | 0.000 | 0.003 | -0.001 | -0.004 | 0.002 | -0.001 | 0.000 | 0.009 |
| human.pool | human | en | human |  | same_words | 200 | 3727 | 3727 | 0.001 | 0.000 | 0.002 | 0.001 | -0.001 | 0.003 | 0.001 | 0.000 | 0.009 |
| human.pool | human | en | human |  | same_words | 400 | 3754 | 3754 | 0.001 | 0.000 | 0.002 | 0.001 | -0.001 | 0.002 | 0.001 | 0.000 | 0.012 |
| human.pool | human | en | human |  | same_words | 800 | 2705 | 2705 | 0.001 | 0.000 | 0.003 | -0.001 | -0.002 | 0.001 | -0.000 | 0.000 | 0.015 |
| human.pool | human | en | human |  | same_words | 1200 | 1515 | 1515 | 0.002 | 0.000 | 0.005 | 0.000 | -0.001 | 0.002 | 0.001 | 0.000 | 0.018 |
| human.pool | human | hi | human |  | same_tokens | 200 | 2054 | 2054 | 0.000 | 0.000 | 0.001 | -0.007 | -0.010 | -0.003 | -0.025 | 0.000 | 0.051 |
| human.pool | human | hi | human |  | same_tokens | 400 | 2084 | 2084 | 0.001 | 0.000 | 0.002 | -0.008 | -0.010 | -0.006 | -0.013 | 0.000 | 0.094 |
| human.pool | human | hi | human |  | same_tokens | 800 | 2050 | 2050 | 0.000 | 0.000 | 0.001 | -0.007 | -0.009 | -0.006 | -0.000 | 0.000 | 0.143 |
| human.pool | human | hi | human |  | same_tokens | 1500 | 2071 | 2071 | 0.000 | 0.000 | 0.002 | -0.006 | -0.007 | -0.004 | -0.005 | 0.000 | 0.187 |
| human.pool | human | hi | human |  | same_words | 100 | 2090 | 2090 | 0.001 | 0.000 | 0.002 | -0.009 | -0.011 | -0.007 | -0.010 | 0.000 | 0.104 |
| human.pool | human | hi | human |  | same_words | 200 | 2102 | 2102 | 0.000 | 0.000 | 0.000 | -0.006 | -0.008 | -0.005 | 0.001 | 0.000 | 0.153 |
| human.pool | human | hi | human |  | same_words | 400 | 2124 | 2124 | 0.000 | 0.000 | 0.001 | -0.005 | -0.007 | -0.004 | -0.006 | 0.000 | 0.197 |
| human.pool | human | hi | human |  | same_words | 800 | 2165 | 2165 | 0.000 | 0.000 | 0.001 | -0.006 | -0.007 | -0.005 | -0.004 | 0.000 | 0.219 |
| human.pool | human | hi | human |  | same_words | 1200 | 2146 | 2146 | 0.001 | 0.000 | 0.002 | -0.006 | -0.006 | -0.005 | -0.005 | 0.000 | 0.226 |
| wm | ai_matched | en | G_title |  | same_tokens | 200 | 500 | 263 | 0.768 | 0.726 | 0.811 | 0.290 | 0.281 | 0.299 | 0.290 | 1.000 | 0.007 |
| wm | ai_matched | en | G_title |  | same_tokens | 400 | 503 | 269 | 0.964 | 0.946 | 0.979 | 0.291 | 0.284 | 0.298 | 0.291 | 1.000 | 0.012 |
| wm | ai_matched | en | G_title |  | same_tokens | 800 | 274 | 178 | 1.000 | 1.000 | 1.000 | 0.296 | 0.289 | 0.302 | 0.295 | 1.000 | 0.026 |
| wm | ai_matched | en | G_title |  | same_tokens | 1500 | 86 | 69 | 1.000 | 1.000 | 1.000 | 0.279 | 0.271 | 0.286 | 0.278 | 1.000 | 0.053 |
| wm | ai_matched | en | G_title |  | same_words | 100 | 514 | 270 | 0.444 | 0.399 | 0.491 | 0.285 | 0.274 | 0.296 | 0.285 | 1.000 | 0.004 |
| wm | ai_matched | en | G_title |  | same_words | 200 | 498 | 262 | 0.871 | 0.841 | 0.901 | 0.294 | 0.285 | 0.302 | 0.294 | 1.000 | 0.008 |
| wm | ai_matched | en | G_title |  | same_words | 400 | 443 | 256 | 0.991 | 0.982 | 0.998 | 0.294 | 0.288 | 0.300 | 0.294 | 1.000 | 0.015 |
| wm | ai_matched | en | G_title |  | same_words | 800 | 220 | 131 | 1.000 | 1.000 | 1.000 | 0.291 | 0.283 | 0.298 | 0.291 | 1.000 | 0.031 |
| wm | ai_matched | en | G_title |  | same_words | 1200 | 122 | 86 | 1.000 | 1.000 | 1.000 | 0.277 | 0.271 | 0.284 | 0.277 | 1.000 | 0.044 |
| wm | ai_matched | en | O_outline |  | same_tokens | 200 | 534 | 280 | 0.794 | 0.758 | 0.830 | 0.291 | 0.282 | 0.299 | 0.291 | 1.000 | 0.003 |
| wm | ai_matched | en | O_outline |  | same_tokens | 400 | 525 | 283 | 0.983 | 0.970 | 0.994 | 0.299 | 0.293 | 0.305 | 0.299 | 1.000 | 0.007 |
| wm | ai_matched | en | O_outline |  | same_tokens | 800 | 263 | 166 | 1.000 | 1.000 | 1.000 | 0.304 | 0.298 | 0.310 | 0.303 | 1.000 | 0.016 |
| wm | ai_matched | en | O_outline |  | same_tokens | 1500 | 26 | 21 | 1.000 | 1.000 | 1.000 | 0.308 | 0.295 | 0.321 | 0.303 | 1.000 | 0.037 |
| wm | ai_matched | en | O_outline |  | same_words | 100 | 546 | 287 | 0.462 | 0.419 | 0.509 | 0.281 | 0.271 | 0.290 | 0.281 | 1.000 | 0.001 |
| wm | ai_matched | en | O_outline |  | same_words | 200 | 533 | 281 | 0.878 | 0.849 | 0.905 | 0.292 | 0.284 | 0.300 | 0.292 | 1.000 | 0.004 |
| wm | ai_matched | en | O_outline |  | same_words | 400 | 425 | 250 | 0.998 | 0.993 | 1.000 | 0.304 | 0.298 | 0.310 | 0.304 | 1.000 | 0.009 |
| wm | ai_matched | en | O_outline |  | same_words | 800 | 221 | 126 | 1.000 | 1.000 | 1.000 | 0.300 | 0.294 | 0.306 | 0.299 | 1.000 | 0.020 |
| wm | ai_matched | en | O_outline |  | same_words | 1200 | 30 | 28 | 1.000 | 1.000 | 1.000 | 0.300 | 0.287 | 0.314 | 0.297 | 1.000 | 0.034 |
| wm | ai_matched | hi | G_title |  | same_tokens | 200 | 486 | 244 | 0.074 | 0.051 | 0.099 | 0.119 | 0.110 | 0.128 | 0.121 | 1.000 | 0.060 |
| wm | ai_matched | hi | G_title |  | same_tokens | 400 | 498 | 250 | 0.307 | 0.264 | 0.350 | 0.147 | 0.142 | 0.153 | 0.149 | 1.000 | 0.159 |
| wm | ai_matched | hi | G_title |  | same_tokens | 800 | 460 | 239 | 0.678 | 0.630 | 0.721 | 0.155 | 0.150 | 0.160 | 0.156 | 1.000 | 0.279 |
| wm | ai_matched | hi | G_title |  | same_tokens | 1500 | 250 | 250 | 0.948 | 0.920 | 0.976 | 0.166 | 0.161 | 0.170 | 0.166 | 1.000 | 0.402 |
| wm | ai_matched | hi | G_title |  | same_words | 100 | 496 | 250 | 0.375 | 0.333 | 0.421 | 0.150 | 0.145 | 0.155 | 0.151 | 1.000 | 0.184 |
| wm | ai_matched | hi | G_title |  | same_words | 200 | 442 | 252 | 0.765 | 0.726 | 0.802 | 0.158 | 0.153 | 0.162 | 0.159 | 1.000 | 0.306 |
| wm | ai_matched | hi | G_title |  | same_words | 400 | 251 | 251 | 0.956 | 0.928 | 0.980 | 0.166 | 0.161 | 0.170 | 0.166 | 1.000 | 0.447 |
| wm | ai_matched | hi | G_title |  | same_words | 800 | 211 | 211 | 0.976 | 0.953 | 0.995 | 0.162 | 0.157 | 0.166 | 0.163 | 1.000 | 0.617 |
| wm | ai_matched | hi | G_title |  | same_words | 1200 | 52 | 52 | 0.942 | 0.865 | 1.000 | 0.159 | 0.149 | 0.169 | 0.159 | 1.000 | 0.718 |
| wm | ai_matched | hi | O_outline |  | same_tokens | 200 | 546 | 273 | 0.026 | 0.013 | 0.038 | 0.066 | 0.058 | 0.074 | 0.066 | 1.000 | 0.062 |
| wm | ai_matched | hi | O_outline |  | same_tokens | 400 | 557 | 279 | 0.129 | 0.102 | 0.156 | 0.082 | 0.077 | 0.087 | 0.082 | 1.000 | 0.147 |
| wm | ai_matched | hi | O_outline |  | same_tokens | 800 | 471 | 265 | 0.344 | 0.308 | 0.381 | 0.100 | 0.096 | 0.105 | 0.100 | 1.000 | 0.244 |
| wm | ai_matched | hi | O_outline |  | same_tokens | 1500 | 278 | 278 | 0.849 | 0.806 | 0.888 | 0.136 | 0.131 | 0.140 | 0.136 | 1.000 | 0.365 |
| wm | ai_matched | hi | O_outline |  | same_words | 100 | 549 | 275 | 0.153 | 0.126 | 0.180 | 0.082 | 0.077 | 0.087 | 0.082 | 1.000 | 0.164 |
| wm | ai_matched | hi | O_outline |  | same_words | 200 | 442 | 281 | 0.423 | 0.382 | 0.466 | 0.108 | 0.104 | 0.113 | 0.110 | 1.000 | 0.264 |
| wm | ai_matched | hi | O_outline |  | same_words | 400 | 278 | 278 | 0.892 | 0.856 | 0.928 | 0.137 | 0.133 | 0.141 | 0.137 | 1.000 | 0.396 |
| wm | ai_matched | hi | O_outline |  | same_words | 800 | 149 | 149 | 0.980 | 0.953 | 1.000 | 0.135 | 0.130 | 0.140 | 0.135 | 1.000 | 0.528 |
| wm | ai_matched | hi | O_outline |  | same_words | 1200 | 6 | 6 | 1.000 | 1.000 | 1.000 | 0.143 | 0.128 | 0.159 | 0.145 | 1.000 | 0.633 |
| wm | ai_prompt | en | G |  | same_tokens | 200 | 359 | 359 | 0.666 | 0.616 | 0.713 | 0.273 | 0.262 | 0.284 | 0.272 | 1.000 | 0.005 |
| wm | ai_prompt | en | G |  | same_tokens | 400 | 359 | 359 | 0.919 | 0.891 | 0.947 | 0.278 | 0.270 | 0.287 | 0.278 | 1.000 | 0.010 |
| wm | ai_prompt | en | G |  | same_tokens | 800 | 178 | 178 | 1.000 | 1.000 | 1.000 | 0.304 | 0.294 | 0.313 | 0.304 | 1.000 | 0.025 |
| wm | ai_prompt | en | G |  | same_tokens | 1500 | 92 | 92 | 1.000 | 1.000 | 1.000 | 0.279 | 0.267 | 0.290 | 0.277 | 1.000 | 0.060 |
| wm | ai_prompt | en | G |  | same_words | 100 | 353 | 353 | 0.431 | 0.382 | 0.484 | 0.266 | 0.254 | 0.280 | 0.266 | 1.000 | 0.002 |
| wm | ai_prompt | en | G |  | same_words | 200 | 361 | 361 | 0.767 | 0.720 | 0.809 | 0.275 | 0.265 | 0.286 | 0.274 | 1.000 | 0.005 |
| wm | ai_prompt | en | G |  | same_words | 400 | 178 | 178 | 0.989 | 0.972 | 1.000 | 0.321 | 0.311 | 0.330 | 0.321 | 1.000 | 0.014 |
| wm | ai_prompt | en | G |  | same_words | 800 | 177 | 177 | 1.000 | 1.000 | 1.000 | 0.297 | 0.289 | 0.305 | 0.297 | 1.000 | 0.031 |
| wm | ai_prompt | en | G |  | same_words | 1200 | 127 | 127 | 1.000 | 1.000 | 1.000 | 0.278 | 0.269 | 0.287 | 0.280 | 1.000 | 0.052 |
| wm | ai_prompt | hi | G |  | same_tokens | 200 | 355 | 355 | 0.096 | 0.068 | 0.127 | 0.133 | 0.122 | 0.142 | 0.133 | 1.000 | 0.061 |
| wm | ai_prompt | hi | G |  | same_tokens | 400 | 355 | 355 | 0.321 | 0.273 | 0.369 | 0.150 | 0.144 | 0.158 | 0.150 | 1.000 | 0.144 |
| wm | ai_prompt | hi | G |  | same_tokens | 800 | 356 | 356 | 0.708 | 0.663 | 0.750 | 0.158 | 0.153 | 0.163 | 0.158 | 1.000 | 0.256 |
| wm | ai_prompt | hi | G |  | same_tokens | 1500 | 185 | 185 | 0.968 | 0.941 | 0.989 | 0.175 | 0.170 | 0.181 | 0.175 | 1.000 | 0.381 |
| wm | ai_prompt | hi | G |  | same_words | 100 | 354 | 354 | 0.381 | 0.331 | 0.432 | 0.151 | 0.145 | 0.158 | 0.152 | 1.000 | 0.165 |
| wm | ai_prompt | hi | G |  | same_words | 200 | 359 | 359 | 0.747 | 0.702 | 0.791 | 0.158 | 0.153 | 0.163 | 0.158 | 1.000 | 0.282 |
| wm | ai_prompt | hi | G |  | same_words | 400 | 173 | 173 | 0.977 | 0.954 | 0.994 | 0.175 | 0.169 | 0.181 | 0.175 | 1.000 | 0.417 |
| wm | ai_prompt | hi | G |  | same_words | 800 | 175 | 175 | 0.989 | 0.971 | 1.000 | 0.171 | 0.165 | 0.177 | 0.171 | 1.000 | 0.589 |
| wm | ai_prompt | hi | G |  | same_words | 1200 | 114 | 114 | 0.991 | 0.974 | 1.000 | 0.166 | 0.160 | 0.173 | 0.165 | 1.000 | 0.699 |
| wm | continue | en | C_continue | 25 | same_tokens | 200 | 534 | 280 | 0.015 | 0.006 | 0.028 | 0.027 | 0.017 | 0.037 | 0.027 | 0.107 | 0.016 |
| wm | continue | en | C_continue | 25 | same_tokens | 400 | 543 | 286 | 0.381 | 0.329 | 0.432 | 0.110 | 0.098 | 0.121 | 0.110 | 0.351 | 0.027 |
| wm | continue | en | C_continue | 25 | same_tokens | 800 | 318 | 205 | 0.965 | 0.944 | 0.985 | 0.205 | 0.199 | 0.212 | 0.205 | 0.589 | 0.034 |
| wm | continue | en | C_continue | 25 | same_tokens | 1500 | 85 | 65 | 1.000 | 1.000 | 1.000 | 0.223 | 0.213 | 0.232 | 0.223 | 0.751 | 0.074 |
| wm | continue | en | C_continue | 25 | same_words | 100 | 549 | 287 | 0.000 | 0.000 | 0.000 | -0.005 | -0.016 | 0.005 | -0.005 | 0.014 | 0.006 |
| wm | continue | en | C_continue | 25 | same_words | 200 | 532 | 281 | 0.056 | 0.035 | 0.080 | 0.050 | 0.040 | 0.059 | 0.050 | 0.175 | 0.022 |
| wm | continue | en | C_continue | 25 | same_words | 400 | 458 | 270 | 0.539 | 0.484 | 0.592 | 0.151 | 0.142 | 0.159 | 0.151 | 0.436 | 0.028 |
| wm | continue | en | C_continue | 25 | same_words | 800 | 243 | 146 | 0.992 | 0.979 | 1.000 | 0.218 | 0.211 | 0.224 | 0.217 | 0.636 | 0.036 |
| wm | continue | en | C_continue | 25 | same_words | 1200 | 104 | 77 | 1.000 | 1.000 | 1.000 | 0.225 | 0.217 | 0.234 | 0.225 | 0.744 | 0.076 |
| wm | continue | en | C_continue | 50 | same_tokens | 200 | 534 | 280 | 0.002 | 0.000 | 0.006 | -0.000 | -0.009 | 0.008 | -0.000 | 0.004 | 0.007 |
| wm | continue | en | C_continue | 50 | same_tokens | 400 | 535 | 285 | 0.045 | 0.027 | 0.064 | 0.022 | 0.015 | 0.030 | 0.022 | 0.097 | 0.016 |
| wm | continue | en | C_continue | 50 | same_tokens | 800 | 336 | 210 | 0.262 | 0.206 | 0.318 | 0.059 | 0.050 | 0.068 | 0.059 | 0.186 | 0.023 |
| wm | continue | en | C_continue | 50 | same_tokens | 1500 | 63 | 46 | 0.794 | 0.651 | 0.911 | 0.136 | 0.118 | 0.152 | 0.136 | 0.489 | 0.111 |
| wm | continue | en | C_continue | 50 | same_words | 100 | 549 | 287 | 0.000 | 0.000 | 0.000 | -0.007 | -0.017 | 0.003 | -0.007 | 0.001 | 0.005 |
| wm | continue | en | C_continue | 50 | same_words | 200 | 534 | 281 | 0.000 | 0.000 | 0.000 | 0.004 | -0.004 | 0.011 | 0.004 | 0.019 | 0.009 |
| wm | continue | en | C_continue | 50 | same_words | 400 | 476 | 276 | 0.078 | 0.054 | 0.101 | 0.036 | 0.029 | 0.043 | 0.036 | 0.127 | 0.018 |
| wm | continue | en | C_continue | 50 | same_words | 800 | 245 | 150 | 0.535 | 0.461 | 0.609 | 0.099 | 0.092 | 0.106 | 0.100 | 0.271 | 0.031 |
| wm | continue | en | C_continue | 50 | same_words | 1200 | 88 | 66 | 0.886 | 0.791 | 0.966 | 0.142 | 0.129 | 0.156 | 0.142 | 0.481 | 0.085 |
| wm | continue | en | C_continue | 75 | same_tokens | 200 | 534 | 280 | 0.000 | 0.000 | 0.000 | -0.001 | -0.009 | 0.008 | -0.001 | 0.001 | 0.007 |
| wm | continue | en | C_continue | 75 | same_tokens | 400 | 547 | 287 | 0.000 | 0.000 | 0.000 | 0.005 | -0.001 | 0.011 | 0.005 | 0.030 | 0.009 |
| wm | continue | en | C_continue | 75 | same_tokens | 800 | 399 | 238 | 0.070 | 0.047 | 0.094 | 0.023 | 0.018 | 0.029 | 0.023 | 0.080 | 0.016 |
| wm | continue | en | C_continue | 75 | same_tokens | 1500 | 197 | 127 | 0.604 | 0.522 | 0.683 | 0.086 | 0.081 | 0.091 | 0.086 | 0.245 | 0.020 |
| wm | continue | en | C_continue | 75 | same_words | 100 | 549 | 287 | 0.000 | 0.000 | 0.000 | -0.007 | -0.018 | 0.003 | -0.007 | 0.000 | 0.005 |
| wm | continue | en | C_continue | 75 | same_words | 200 | 534 | 281 | 0.000 | 0.000 | 0.000 | -0.000 | -0.008 | 0.007 | -0.000 | 0.001 | 0.008 |
| wm | continue | en | C_continue | 75 | same_words | 400 | 499 | 284 | 0.006 | 0.000 | 0.014 | 0.012 | 0.005 | 0.017 | 0.012 | 0.047 | 0.013 |
| wm | continue | en | C_continue | 75 | same_words | 800 | 292 | 195 | 0.089 | 0.059 | 0.124 | 0.017 | 0.011 | 0.023 | 0.017 | 0.061 | 0.017 |
| wm | continue | en | C_continue | 75 | same_words | 1200 | 201 | 126 | 0.572 | 0.495 | 0.654 | 0.086 | 0.080 | 0.092 | 0.086 | 0.240 | 0.018 |
| wm | continue | hi | C_continue | 25 | same_tokens | 200 | 544 | 272 | 0.000 | 0.000 | 0.000 | -0.011 | -0.020 | -0.002 | -0.011 | 0.003 | 0.053 |
| wm | continue | hi | C_continue | 25 | same_tokens | 400 | 558 | 279 | 0.000 | 0.000 | 0.000 | -0.004 | -0.010 | 0.003 | -0.004 | 0.030 | 0.111 |
| wm | continue | hi | C_continue | 25 | same_tokens | 800 | 513 | 265 | 0.055 | 0.037 | 0.073 | 0.024 | 0.019 | 0.029 | 0.024 | 0.252 | 0.219 |
| wm | continue | hi | C_continue | 25 | same_tokens | 1500 | 275 | 275 | 0.015 | 0.004 | 0.033 | 0.004 | 0.001 | 0.008 | 0.004 | 0.078 | 0.198 |
| wm | continue | hi | C_continue | 25 | same_words | 100 | 546 | 275 | 0.000 | 0.000 | 0.000 | -0.001 | -0.007 | 0.005 | -0.001 | 0.066 | 0.129 |
| wm | continue | hi | C_continue | 25 | same_words | 200 | 543 | 281 | 0.094 | 0.071 | 0.118 | 0.032 | 0.027 | 0.036 | 0.032 | 0.280 | 0.229 |
| wm | continue | hi | C_continue | 25 | same_words | 400 | 277 | 277 | 0.043 | 0.022 | 0.072 | 0.027 | 0.023 | 0.032 | 0.027 | 0.248 | 0.223 |
| wm | continue | hi | C_continue | 25 | same_words | 800 | 242 | 242 | 0.719 | 0.661 | 0.773 | 0.082 | 0.077 | 0.087 | 0.082 | 0.621 | 0.351 |
| wm | continue | hi | C_continue | 25 | same_words | 1200 | 25 | 25 | 0.880 | 0.720 | 1.000 | 0.088 | 0.076 | 0.100 | 0.087 | 0.746 | 0.382 |
| wm | continue | hi | C_continue | 50 | same_tokens | 200 | 544 | 272 | 0.000 | 0.000 | 0.000 | -0.011 | -0.021 | -0.001 | -0.011 | 0.000 | 0.051 |
| wm | continue | hi | C_continue | 50 | same_tokens | 400 | 558 | 279 | 0.000 | 0.000 | 0.000 | -0.007 | -0.013 | -0.001 | -0.007 | 0.004 | 0.101 |
| wm | continue | hi | C_continue | 50 | same_tokens | 800 | 525 | 265 | 0.000 | 0.000 | 0.000 | -0.005 | -0.010 | -0.000 | -0.005 | 0.034 | 0.156 |
| wm | continue | hi | C_continue | 50 | same_tokens | 1500 | 346 | 279 | 0.003 | 0.000 | 0.009 | -0.003 | -0.007 | 0.001 | -0.003 | 0.096 | 0.249 |
| wm | continue | hi | C_continue | 50 | same_words | 100 | 549 | 275 | 0.000 | 0.000 | 0.000 | -0.007 | -0.013 | -0.002 | -0.007 | 0.004 | 0.108 |
| wm | continue | hi | C_continue | 50 | same_words | 200 | 545 | 282 | 0.002 | 0.000 | 0.006 | 0.001 | -0.003 | 0.005 | 0.002 | 0.082 | 0.178 |
| wm | continue | hi | C_continue | 50 | same_words | 400 | 280 | 280 | 0.000 | 0.000 | 0.000 | -0.007 | -0.010 | -0.004 | -0.007 | 0.000 | 0.198 |
| wm | continue | hi | C_continue | 50 | same_words | 800 | 272 | 272 | 0.121 | 0.085 | 0.162 | 0.027 | 0.023 | 0.030 | 0.027 | 0.248 | 0.244 |
| wm | continue | hi | C_continue | 50 | same_words | 1200 | 72 | 72 | 0.028 | 0.000 | 0.069 | 0.003 | -0.003 | 0.010 | 0.004 | 0.500 | 0.224 |
| wm | continue | hi | C_continue | 75 | same_tokens | 200 | 544 | 272 | 0.000 | 0.000 | 0.000 | -0.011 | -0.020 | -0.002 | -0.011 | 0.000 | 0.051 |
| wm | continue | hi | C_continue | 75 | same_tokens | 400 | 558 | 279 | 0.000 | 0.000 | 0.000 | -0.007 | -0.013 | -0.001 | -0.007 | 0.001 | 0.099 |
| wm | continue | hi | C_continue | 75 | same_tokens | 800 | 529 | 265 | 0.000 | 0.000 | 0.000 | -0.007 | -0.011 | -0.002 | -0.006 | 0.009 | 0.146 |
| wm | continue | hi | C_continue | 75 | same_tokens | 1500 | 545 | 279 | 0.011 | 0.004 | 0.020 | 0.009 | 0.005 | 0.013 | 0.009 | 0.121 | 0.208 |
| wm | continue | hi | C_continue | 75 | same_words | 100 | 549 | 275 | 0.000 | 0.000 | 0.000 | -0.008 | -0.014 | -0.002 | -0.007 | 0.002 | 0.107 |
| wm | continue | hi | C_continue | 75 | same_words | 200 | 551 | 282 | 0.000 | 0.000 | 0.000 | -0.006 | -0.010 | -0.002 | -0.006 | 0.004 | 0.156 |
| wm | continue | hi | C_continue | 75 | same_words | 400 | 281 | 281 | 0.004 | 0.000 | 0.011 | -0.007 | -0.010 | -0.004 | -0.007 | 0.001 | 0.198 |
| wm | continue | hi | C_continue | 75 | same_words | 800 | 288 | 288 | 0.003 | 0.000 | 0.010 | -0.005 | -0.008 | -0.003 | -0.005 | 0.012 | 0.221 |
| wm | continue | hi | C_continue | 75 | same_words | 1200 | 277 | 277 | 0.173 | 0.130 | 0.220 | 0.026 | 0.023 | 0.029 | 0.026 | 0.247 | 0.264 |
| wm | edit | en | L1_proofread |  | same_tokens | 200 | 535 | 280 | 0.000 | 0.000 | 0.000 | 0.001 | -0.008 | 0.009 | 0.001 | 0.009 | 0.007 |
| wm | edit | en | L1_proofread |  | same_tokens | 400 | 545 | 285 | 0.000 | 0.000 | 0.000 | -0.001 | -0.007 | 0.005 | -0.001 | 0.009 | 0.009 |
| wm | edit | en | L1_proofread |  | same_tokens | 800 | 413 | 245 | 0.000 | 0.000 | 0.000 | -0.001 | -0.006 | 0.003 | -0.001 | 0.008 | 0.012 |
| wm | edit | en | L1_proofread |  | same_tokens | 1500 | 203 | 127 | 0.010 | 0.000 | 0.030 | -0.001 | -0.006 | 0.003 | -0.001 | 0.009 | 0.014 |
| wm | edit | en | L1_proofread |  | same_words | 100 | 549 | 287 | 0.000 | 0.000 | 0.000 | -0.006 | -0.017 | 0.005 | -0.006 | 0.009 | 0.005 |
| wm | edit | en | L1_proofread |  | same_words | 200 | 534 | 281 | 0.000 | 0.000 | 0.000 | 0.001 | -0.006 | 0.008 | 0.001 | 0.009 | 0.008 |
| wm | edit | en | L1_proofread |  | same_words | 400 | 498 | 284 | 0.000 | 0.000 | 0.000 | 0.002 | -0.003 | 0.007 | 0.002 | 0.008 | 0.010 |
| wm | edit | en | L1_proofread |  | same_words | 800 | 290 | 194 | 0.000 | 0.000 | 0.000 | -0.001 | -0.005 | 0.003 | -0.001 | 0.008 | 0.013 |
| wm | edit | en | L1_proofread |  | same_words | 1200 | 206 | 128 | 0.005 | 0.000 | 0.015 | -0.000 | -0.004 | 0.004 | -0.000 | 0.009 | 0.013 |
| wm | edit | en | L2_polish |  | same_tokens | 200 | 533 | 279 | 0.000 | 0.000 | 0.000 | 0.019 | 0.010 | 0.027 | 0.019 | 0.054 | 0.007 |
| wm | edit | en | L2_polish |  | same_tokens | 400 | 544 | 285 | 0.000 | 0.000 | 0.000 | 0.013 | 0.007 | 0.020 | 0.013 | 0.047 | 0.009 |
| wm | edit | en | L2_polish |  | same_tokens | 800 | 403 | 243 | 0.012 | 0.002 | 0.026 | 0.010 | 0.005 | 0.015 | 0.010 | 0.034 | 0.011 |
| wm | edit | en | L2_polish |  | same_tokens | 1500 | 201 | 126 | 0.020 | 0.000 | 0.045 | 0.006 | 0.001 | 0.012 | 0.006 | 0.025 | 0.014 |
| wm | edit | en | L2_polish |  | same_words | 100 | 546 | 286 | 0.000 | 0.000 | 0.000 | 0.015 | 0.005 | 0.026 | 0.015 | 0.062 | 0.005 |
| wm | edit | en | L2_polish |  | same_words | 200 | 527 | 277 | 0.002 | 0.000 | 0.008 | 0.017 | 0.009 | 0.025 | 0.017 | 0.052 | 0.008 |
| wm | edit | en | L2_polish |  | same_words | 400 | 495 | 282 | 0.006 | 0.000 | 0.016 | 0.013 | 0.007 | 0.019 | 0.013 | 0.039 | 0.010 |
| wm | edit | en | L2_polish |  | same_words | 800 | 283 | 189 | 0.007 | 0.000 | 0.018 | 0.008 | 0.003 | 0.013 | 0.008 | 0.030 | 0.012 |
| wm | edit | en | L2_polish |  | same_words | 1200 | 201 | 126 | 0.020 | 0.000 | 0.045 | 0.007 | 0.002 | 0.011 | 0.007 | 0.026 | 0.014 |
| wm | edit | en | L3_paraphrase |  | same_tokens | 200 | 526 | 277 | 0.152 | 0.114 | 0.191 | 0.123 | 0.113 | 0.133 | 0.124 | 0.319 | 0.006 |
| wm | edit | en | L3_paraphrase |  | same_tokens | 400 | 534 | 285 | 0.300 | 0.252 | 0.350 | 0.111 | 0.103 | 0.120 | 0.112 | 0.276 | 0.009 |
| wm | edit | en | L3_paraphrase |  | same_tokens | 800 | 362 | 228 | 0.398 | 0.337 | 0.459 | 0.090 | 0.081 | 0.100 | 0.092 | 0.195 | 0.012 |
| wm | edit | en | L3_paraphrase |  | same_tokens | 1500 | 137 | 94 | 0.226 | 0.154 | 0.306 | 0.049 | 0.040 | 0.058 | 0.051 | 0.111 | 0.014 |
| wm | edit | en | L3_paraphrase |  | same_words | 100 | 547 | 286 | 0.066 | 0.042 | 0.091 | 0.131 | 0.118 | 0.144 | 0.131 | 0.346 | 0.004 |
| wm | edit | en | L3_paraphrase |  | same_words | 200 | 531 | 281 | 0.198 | 0.159 | 0.238 | 0.121 | 0.112 | 0.130 | 0.121 | 0.307 | 0.007 |
| wm | edit | en | L3_paraphrase |  | same_words | 400 | 475 | 272 | 0.358 | 0.305 | 0.411 | 0.109 | 0.101 | 0.118 | 0.110 | 0.251 | 0.009 |
| wm | edit | en | L3_paraphrase |  | same_words | 800 | 261 | 167 | 0.421 | 0.345 | 0.494 | 0.085 | 0.075 | 0.095 | 0.086 | 0.176 | 0.013 |
| wm | edit | en | L3_paraphrase |  | same_words | 1200 | 127 | 89 | 0.220 | 0.148 | 0.303 | 0.050 | 0.040 | 0.058 | 0.050 | 0.108 | 0.012 |
| wm | edit | en | L4_rewrite |  | same_tokens | 200 | 532 | 280 | 0.447 | 0.396 | 0.494 | 0.197 | 0.184 | 0.211 | 0.198 | 0.480 | 0.005 |
| wm | edit | en | L4_rewrite |  | same_tokens | 400 | 542 | 286 | 0.640 | 0.590 | 0.689 | 0.190 | 0.178 | 0.202 | 0.190 | 0.457 | 0.007 |
| wm | edit | en | L4_rewrite |  | same_tokens | 800 | 319 | 204 | 0.690 | 0.626 | 0.756 | 0.166 | 0.149 | 0.181 | 0.168 | 0.368 | 0.011 |
| wm | edit | en | L4_rewrite |  | same_tokens | 1500 | 68 | 43 | 0.206 | 0.103 | 0.323 | 0.045 | 0.031 | 0.062 | 0.052 | 0.111 | 0.014 |
| wm | edit | en | L4_rewrite |  | same_words | 100 | 544 | 286 | 0.301 | 0.260 | 0.344 | 0.202 | 0.189 | 0.216 | 0.203 | 0.495 | 0.003 |
| wm | edit | en | L4_rewrite |  | same_words | 200 | 530 | 279 | 0.521 | 0.469 | 0.578 | 0.196 | 0.183 | 0.208 | 0.196 | 0.477 | 0.006 |
| wm | edit | en | L4_rewrite |  | same_words | 400 | 476 | 272 | 0.691 | 0.638 | 0.746 | 0.189 | 0.176 | 0.202 | 0.190 | 0.437 | 0.008 |
| wm | edit | en | L4_rewrite |  | same_words | 800 | 191 | 123 | 0.613 | 0.521 | 0.701 | 0.140 | 0.121 | 0.160 | 0.144 | 0.302 | 0.012 |
| wm | edit | en | L4_rewrite |  | same_words | 1200 | 56 | 39 | 0.196 | 0.097 | 0.315 | 0.041 | 0.026 | 0.056 | 0.043 | 0.090 | 0.012 |
| wm | edit | hi | L1_proofread |  | same_tokens | 200 | 543 | 272 | 0.000 | 0.000 | 0.000 | -0.008 | -0.018 | 0.001 | -0.008 | 0.043 | 0.051 |
| wm | edit | hi | L1_proofread |  | same_tokens | 400 | 557 | 279 | 0.000 | 0.000 | 0.000 | -0.004 | -0.010 | 0.002 | -0.004 | 0.037 | 0.099 |

(34 more rows in the CSV)

## Language gap, every cell

| stream | phase | level | k | view | cutoff | strength_hi | strength_en | gap_hi_minus_en | ci_lo | ci_hi | pairing | primary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctrl | control | G |  | same_tokens | 200 | -0.005 | -0.003 | -0.002 | -0.014 | 0.011 | paired | False |
| ctrl | control | G |  | same_tokens | 400 | -0.003 | -0.002 | -0.001 | -0.009 | 0.007 | paired | True |
| ctrl | control | G |  | same_tokens | 800 | -0.001 | -0.003 | 0.001 | -0.006 | 0.009 | paired | False |
| ctrl | control | G |  | same_tokens | 1500 | -0.002 | -0.004 | 0.003 | -0.004 | 0.011 | paired | False |
| ctrl | control | G |  | same_words | 100 | -0.002 | 0.001 | -0.003 | -0.014 | 0.010 | paired | False |
| ctrl | control | G |  | same_words | 200 | -0.001 | -0.001 | -0.001 | -0.009 | 0.008 | paired | False |
| ctrl | control | G |  | same_words | 400 | -0.000 | -0.007 | 0.007 | -0.001 | 0.015 | paired | False |
| ctrl | control | G |  | same_words | 800 | -0.002 | -0.003 | 0.002 | -0.004 | 0.008 | paired | False |
| ctrl | control | G |  | same_words | 1200 | 0.001 | -0.003 | 0.004 | -0.004 | 0.012 | paired | False |
| human.edit_anchors | human | human |  | same_tokens | 200 | -0.011 | -0.001 | -0.010 | -0.022 | 0.002 | independent | False |
| human.edit_anchors | human | human |  | same_tokens | 400 | -0.007 | -0.002 | -0.004 | -0.013 | 0.004 | independent | True |
| human.edit_anchors | human | human |  | same_tokens | 800 | -0.008 | -0.003 | -0.004 | -0.011 | 0.002 | independent | False |
| human.edit_anchors | human | human |  | same_tokens | 1500 | -0.006 | -0.002 | -0.004 | -0.011 | 0.002 | independent | False |
| human.edit_anchors | human | human |  | same_words | 100 | -0.008 | -0.007 | -0.000 | -0.012 | 0.012 | independent | False |
| human.edit_anchors | human | human |  | same_words | 200 | -0.007 | -0.001 | -0.006 | -0.015 | 0.003 | independent | False |
| human.edit_anchors | human | human |  | same_words | 400 | -0.007 | -0.000 | -0.007 | -0.013 | -0.001 | independent | False |
| human.edit_anchors | human | human |  | same_words | 800 | -0.007 | -0.003 | -0.004 | -0.010 | 0.001 | independent | False |
| human.edit_anchors | human | human |  | same_words | 1200 | -0.006 | -0.001 | -0.005 | -0.010 | 0.000 | independent | False |
| human.pool | human | human |  | same_tokens | 200 | -0.007 | 0.001 | -0.008 | -0.011 | -0.003 | independent | False |
| human.pool | human | human |  | same_tokens | 400 | -0.008 | 0.001 | -0.009 | -0.011 | -0.006 | independent | True |
| human.pool | human | human |  | same_tokens | 800 | -0.007 | -0.000 | -0.007 | -0.009 | -0.005 | independent | False |
| human.pool | human | human |  | same_tokens | 1500 | -0.006 | 0.000 | -0.006 | -0.008 | -0.004 | independent | False |
| human.pool | human | human |  | same_words | 100 | -0.009 | -0.001 | -0.008 | -0.011 | -0.004 | independent | False |
| human.pool | human | human |  | same_words | 200 | -0.006 | 0.001 | -0.007 | -0.010 | -0.004 | independent | False |
| human.pool | human | human |  | same_words | 400 | -0.005 | 0.001 | -0.006 | -0.008 | -0.004 | independent | False |
| human.pool | human | human |  | same_words | 800 | -0.006 | -0.001 | -0.005 | -0.007 | -0.004 | independent | False |
| human.pool | human | human |  | same_words | 1200 | -0.006 | 0.000 | -0.006 | -0.008 | -0.005 | independent | False |
| wm | ai_matched | G_title |  | same_tokens | 200 | 0.119 | 0.290 | -0.170 | -0.183 | -0.158 | independent | False |
| wm | ai_matched | G_title |  | same_tokens | 400 | 0.147 | 0.291 | -0.144 | -0.153 | -0.134 | independent | True |
| wm | ai_matched | G_title |  | same_tokens | 800 | 0.155 | 0.296 | -0.141 | -0.148 | -0.133 | independent | False |
| wm | ai_matched | G_title |  | same_tokens | 1500 | 0.166 | 0.279 | -0.113 | -0.122 | -0.104 | independent | False |
| wm | ai_matched | G_title |  | same_words | 100 | 0.150 | 0.285 | -0.135 | -0.148 | -0.122 | independent | False |
| wm | ai_matched | G_title |  | same_words | 200 | 0.158 | 0.294 | -0.136 | -0.145 | -0.127 | independent | False |
| wm | ai_matched | G_title |  | same_words | 400 | 0.166 | 0.294 | -0.128 | -0.136 | -0.120 | independent | False |
| wm | ai_matched | G_title |  | same_words | 800 | 0.162 | 0.291 | -0.129 | -0.137 | -0.120 | independent | False |
| wm | ai_matched | G_title |  | same_words | 1200 | 0.159 | 0.277 | -0.118 | -0.131 | -0.107 | independent | False |
| wm | ai_matched | O_outline |  | same_tokens | 200 | 0.066 | 0.291 | -0.225 | -0.237 | -0.213 | independent | False |
| wm | ai_matched | O_outline |  | same_tokens | 400 | 0.082 | 0.299 | -0.217 | -0.225 | -0.209 | independent | True |
| wm | ai_matched | O_outline |  | same_tokens | 800 | 0.100 | 0.304 | -0.204 | -0.210 | -0.196 | independent | False |
| wm | ai_matched | O_outline |  | same_tokens | 1500 | 0.136 | 0.308 | -0.173 | -0.187 | -0.159 | independent | False |
| wm | ai_matched | O_outline |  | same_words | 100 | 0.082 | 0.281 | -0.199 | -0.210 | -0.188 | independent | False |
| wm | ai_matched | O_outline |  | same_words | 200 | 0.108 | 0.292 | -0.184 | -0.193 | -0.175 | independent | False |
| wm | ai_matched | O_outline |  | same_words | 400 | 0.137 | 0.304 | -0.167 | -0.174 | -0.160 | independent | False |
| wm | ai_matched | O_outline |  | same_words | 800 | 0.135 | 0.300 | -0.165 | -0.173 | -0.158 | independent | False |
| wm | ai_matched | O_outline |  | same_words | 1200 | 0.143 | 0.300 | -0.157 | -0.178 | -0.134 | independent | False |
| wm | ai_prompt | G |  | same_tokens | 200 | 0.133 | 0.273 | -0.139 | -0.151 | -0.126 | paired | False |
| wm | ai_prompt | G |  | same_tokens | 400 | 0.150 | 0.278 | -0.126 | -0.135 | -0.118 | paired | True |
| wm | ai_prompt | G |  | same_tokens | 800 | 0.158 | 0.304 | -0.129 | -0.139 | -0.118 | paired | False |
| wm | ai_prompt | G |  | same_tokens | 1500 | 0.175 | 0.279 | -0.094 | -0.105 | -0.082 | paired | False |
| wm | ai_prompt | G |  | same_words | 100 | 0.151 | 0.266 | -0.114 | -0.127 | -0.100 | paired | False |
| wm | ai_prompt | G |  | same_words | 200 | 0.158 | 0.275 | -0.116 | -0.126 | -0.107 | paired | False |
| wm | ai_prompt | G |  | same_words | 400 | 0.175 | 0.321 | -0.146 | -0.157 | -0.136 | paired | False |
| wm | ai_prompt | G |  | same_words | 800 | 0.171 | 0.297 | -0.127 | -0.137 | -0.118 | paired | False |
| wm | ai_prompt | G |  | same_words | 1200 | 0.166 | 0.278 | -0.110 | -0.121 | -0.097 | paired | False |
| wm | continue | C_continue | 25 | same_tokens | 200 | -0.011 | 0.027 | -0.038 | -0.053 | -0.024 | independent | False |
| wm | continue | C_continue | 25 | same_tokens | 400 | -0.004 | 0.110 | -0.113 | -0.125 | -0.101 | independent | True |
| wm | continue | C_continue | 25 | same_tokens | 800 | 0.024 | 0.205 | -0.181 | -0.190 | -0.173 | independent | False |
| wm | continue | C_continue | 25 | same_tokens | 1500 | 0.004 | 0.223 | -0.218 | -0.228 | -0.208 | independent | False |
| wm | continue | C_continue | 25 | same_words | 100 | -0.001 | -0.005 | 0.004 | -0.008 | 0.017 | independent | False |
| wm | continue | C_continue | 25 | same_words | 200 | 0.032 | 0.050 | -0.018 | -0.029 | -0.007 | independent | False |
| wm | continue | C_continue | 25 | same_words | 400 | 0.027 | 0.151 | -0.124 | -0.133 | -0.114 | independent | False |
| wm | continue | C_continue | 25 | same_words | 800 | 0.082 | 0.218 | -0.136 | -0.143 | -0.128 | independent | False |
| wm | continue | C_continue | 25 | same_words | 1200 | 0.088 | 0.225 | -0.137 | -0.152 | -0.122 | independent | False |
| wm | continue | C_continue | 50 | same_tokens | 200 | -0.011 | -0.000 | -0.011 | -0.024 | 0.001 | independent | False |
| wm | continue | C_continue | 50 | same_tokens | 400 | -0.007 | 0.022 | -0.029 | -0.038 | -0.020 | independent | True |
| wm | continue | C_continue | 50 | same_tokens | 800 | -0.005 | 0.059 | -0.064 | -0.074 | -0.054 | independent | False |
| wm | continue | C_continue | 50 | same_tokens | 1500 | -0.003 | 0.136 | -0.139 | -0.157 | -0.121 | independent | False |
| wm | continue | C_continue | 50 | same_words | 100 | -0.007 | -0.007 | 0.000 | -0.012 | 0.013 | independent | False |
| wm | continue | C_continue | 50 | same_words | 200 | 0.001 | 0.004 | -0.003 | -0.011 | 0.006 | independent | False |
| wm | continue | C_continue | 50 | same_words | 400 | -0.007 | 0.036 | -0.043 | -0.051 | -0.036 | independent | False |
| wm | continue | C_continue | 50 | same_words | 800 | 0.027 | 0.099 | -0.073 | -0.080 | -0.065 | independent | False |
| wm | continue | C_continue | 50 | same_words | 1200 | 0.003 | 0.142 | -0.139 | -0.152 | -0.124 | independent | False |
| wm | continue | C_continue | 75 | same_tokens | 200 | -0.011 | -0.001 | -0.010 | -0.023 | 0.003 | independent | False |
| wm | continue | C_continue | 75 | same_tokens | 400 | -0.007 | 0.005 | -0.012 | -0.020 | -0.004 | independent | True |
| wm | continue | C_continue | 75 | same_tokens | 800 | -0.007 | 0.023 | -0.030 | -0.038 | -0.022 | independent | False |
| wm | continue | C_continue | 75 | same_tokens | 1500 | 0.009 | 0.086 | -0.077 | -0.084 | -0.070 | independent | False |
| wm | continue | C_continue | 75 | same_words | 100 | -0.008 | -0.007 | -0.000 | -0.011 | 0.012 | independent | False |
| wm | continue | C_continue | 75 | same_words | 200 | -0.006 | -0.000 | -0.006 | -0.014 | 0.003 | independent | False |
| wm | continue | C_continue | 75 | same_words | 400 | -0.007 | 0.012 | -0.019 | -0.025 | -0.012 | independent | False |
| wm | continue | C_continue | 75 | same_words | 800 | -0.005 | 0.017 | -0.022 | -0.029 | -0.016 | independent | False |
| wm | continue | C_continue | 75 | same_words | 1200 | 0.026 | 0.086 | -0.060 | -0.066 | -0.054 | independent | False |
| wm | edit | L1_proofread |  | same_tokens | 200 | -0.008 | 0.001 | -0.009 | -0.022 | 0.004 | independent | False |
| wm | edit | L1_proofread |  | same_tokens | 400 | -0.004 | -0.001 | -0.004 | -0.012 | 0.005 | independent | True |
| wm | edit | L1_proofread |  | same_tokens | 800 | -0.005 | -0.001 | -0.004 | -0.010 | 0.003 | independent | False |
| wm | edit | L1_proofread |  | same_tokens | 1500 | -0.004 | -0.001 | -0.003 | -0.009 | 0.002 | independent | False |
| wm | edit | L1_proofread |  | same_words | 100 | -0.005 | -0.006 | 0.002 | -0.011 | 0.014 | independent | False |
| wm | edit | L1_proofread |  | same_words | 200 | -0.004 | 0.001 | -0.005 | -0.014 | 0.003 | independent | False |
| wm | edit | L1_proofread |  | same_words | 400 | -0.005 | 0.002 | -0.007 | -0.013 | -0.000 | independent | False |
| wm | edit | L1_proofread |  | same_words | 800 | -0.006 | -0.001 | -0.004 | -0.010 | 0.001 | independent | False |
| wm | edit | L1_proofread |  | same_words | 1200 | -0.005 | -0.000 | -0.005 | -0.010 | 0.000 | independent | False |
| wm | edit | L2_polish |  | same_tokens | 200 | 0.013 | 0.019 | -0.006 | -0.018 | 0.007 | independent | False |
| wm | edit | L2_polish |  | same_tokens | 400 | 0.012 | 0.013 | -0.002 | -0.011 | 0.007 | independent | True |
| wm | edit | L2_polish |  | same_tokens | 800 | 0.005 | 0.010 | -0.004 | -0.012 | 0.003 | independent | False |
| wm | edit | L2_polish |  | same_tokens | 1500 | 0.004 | 0.006 | -0.002 | -0.009 | 0.004 | independent | False |
| wm | edit | L2_polish |  | same_words | 100 | 0.009 | 0.015 | -0.006 | -0.018 | 0.007 | independent | False |
| wm | edit | L2_polish |  | same_words | 200 | 0.006 | 0.017 | -0.011 | -0.021 | -0.002 | independent | False |
| wm | edit | L2_polish |  | same_words | 400 | 0.004 | 0.013 | -0.009 | -0.016 | -0.003 | independent | False |
| wm | edit | L2_polish |  | same_words | 800 | -0.002 | 0.008 | -0.010 | -0.015 | -0.004 | independent | False |
| wm | edit | L2_polish |  | same_words | 1200 | -0.003 | 0.007 | -0.009 | -0.015 | -0.004 | independent | False |
| wm | edit | L3_paraphrase |  | same_tokens | 200 | 0.047 | 0.123 | -0.076 | -0.091 | -0.062 | independent | False |
| wm | edit | L3_paraphrase |  | same_tokens | 400 | 0.041 | 0.111 | -0.070 | -0.081 | -0.059 | independent | True |
| wm | edit | L3_paraphrase |  | same_tokens | 800 | 0.036 | 0.090 | -0.055 | -0.065 | -0.044 | independent | False |
| wm | edit | L3_paraphrase |  | same_tokens | 1500 | 0.032 | 0.049 | -0.017 | -0.027 | -0.006 | independent | False |
| wm | edit | L3_paraphrase |  | same_words | 100 | 0.038 | 0.131 | -0.093 | -0.105 | -0.079 | independent | False |
| wm | edit | L3_paraphrase |  | same_words | 200 | 0.035 | 0.121 | -0.086 | -0.097 | -0.075 | independent | False |
| wm | edit | L3_paraphrase |  | same_words | 400 | 0.020 | 0.109 | -0.089 | -0.098 | -0.079 | independent | False |
| wm | edit | L3_paraphrase |  | same_words | 800 | 0.010 | 0.085 | -0.075 | -0.086 | -0.064 | independent | False |
| wm | edit | L3_paraphrase |  | same_words | 1200 | 0.005 | 0.050 | -0.045 | -0.055 | -0.035 | independent | False |
| wm | edit | L4_rewrite |  | same_tokens | 200 | 0.088 | 0.197 | -0.109 | -0.127 | -0.092 | independent | False |
| wm | edit | L4_rewrite |  | same_tokens | 400 | 0.089 | 0.190 | -0.101 | -0.113 | -0.086 | independent | True |
| wm | edit | L4_rewrite |  | same_tokens | 800 | 0.087 | 0.166 | -0.079 | -0.097 | -0.061 | independent | False |
| wm | edit | L4_rewrite |  | same_tokens | 1500 | 0.080 | 0.045 | 0.035 | 0.018 | 0.051 | independent | False |
| wm | edit | L4_rewrite |  | same_words | 100 | 0.091 | 0.202 | -0.111 | -0.127 | -0.095 | independent | False |
| wm | edit | L4_rewrite |  | same_words | 200 | 0.086 | 0.196 | -0.110 | -0.124 | -0.096 | independent | False |
| wm | edit | L4_rewrite |  | same_words | 400 | 0.083 | 0.189 | -0.106 | -0.122 | -0.091 | independent | False |
| wm | edit | L4_rewrite |  | same_words | 800 | 0.039 | 0.140 | -0.101 | -0.123 | -0.081 | independent | False |
| wm | edit | L4_rewrite |  | same_words | 1200 | 0.007 | 0.041 | -0.034 | -0.049 | -0.019 | independent | False |

## Strength at equal f (edit and continue)

Fit strength = c * f through the origin; c_matched_ai is the mean strength of the matched 100% AI arm (G_title, O_outline) in the same cell.

| stream | language | view | cutoff | n | c_fit | c_ci_lo | c_ci_hi | c_matched_ai |
|---|---|---|---|---|---|---|---|---|
| wm | en | same_tokens | 200 | 3728 | 0.383 | 0.368 | 0.399 | 0.290 |
| wm | en | same_tokens | 400 | 3790 | 0.363 | 0.351 | 0.374 | 0.295 |
| wm | en | same_tokens | 800 | 2550 | 0.377 | 0.366 | 0.387 | 0.300 |
| wm | en | same_tokens | 1500 | 954 | 0.308 | 0.296 | 0.320 | 0.286 |
| wm | en | same_words | 100 | 3833 | 0.387 | 0.370 | 0.405 | 0.283 |
| wm | en | same_words | 200 | 3722 | 0.377 | 0.364 | 0.390 | 0.293 |
| wm | en | same_words | 400 | 3377 | 0.378 | 0.366 | 0.390 | 0.299 |
| wm | en | same_words | 800 | 1805 | 0.371 | 0.361 | 0.381 | 0.295 |
| wm | en | same_words | 1200 | 983 | 0.312 | 0.301 | 0.324 | 0.282 |
| wm | hi | same_tokens | 200 | 3794 | 0.184 | 0.166 | 0.202 | 0.091 |
| wm | hi | same_tokens | 400 | 3891 | 0.178 | 0.167 | 0.190 | 0.113 |
| wm | hi | same_tokens | 800 | 3657 | 0.165 | 0.156 | 0.175 | 0.127 |
| wm | hi | same_tokens | 1500 | 3282 | 0.169 | 0.160 | 0.178 | 0.150 |
| wm | hi | same_words | 100 | 3818 | 0.179 | 0.168 | 0.192 | 0.114 |
| wm | hi | same_words | 200 | 3811 | 0.166 | 0.158 | 0.173 | 0.133 |
| wm | hi | same_words | 400 | 1939 | 0.188 | 0.180 | 0.197 | 0.151 |
| wm | hi | same_words | 800 | 1825 | 0.137 | 0.130 | 0.145 | 0.151 |
| wm | hi | same_words | 1200 | 1309 | 0.074 | 0.063 | 0.086 | 0.158 |

| stream | language | view | cutoff | f_lo | f_hi | n | mean_f_words | mean_strength | detection_rate |
|---|---|---|---|---|---|---|---|---|---|
| wm | en | same_tokens | 200 | 0.000 | 0.050 | 2383 | 0.005 | 0.001 | 0.000 |
| wm | en | same_tokens | 200 | 0.050 | 0.100 | 176 | 0.070 | 0.017 | 0.000 |
| wm | en | same_tokens | 200 | 0.100 | 0.200 | 129 | 0.150 | 0.065 | 0.008 |
| wm | en | same_tokens | 200 | 0.200 | 0.400 | 424 | 0.318 | 0.118 | 0.101 |
| wm | en | same_tokens | 200 | 0.400 | 0.600 | 432 | 0.482 | 0.181 | 0.340 |
| wm | en | same_tokens | 200 | 0.600 | 0.800 | 155 | 0.684 | 0.274 | 0.703 |
| wm | en | same_tokens | 200 | 0.800 | 1.000 | 29 | 0.848 | 0.314 | 0.931 |
| wm | en | same_tokens | 400 | 0.000 | 0.050 | 1976 | 0.008 | -0.001 | 0.000 |
| wm | en | same_tokens | 400 | 0.050 | 0.100 | 263 | 0.071 | 0.020 | 0.000 |
| wm | en | same_tokens | 400 | 0.100 | 0.200 | 198 | 0.144 | 0.060 | 0.045 |
| wm | en | same_tokens | 400 | 0.200 | 0.400 | 573 | 0.313 | 0.117 | 0.277 |
| wm | en | same_tokens | 400 | 0.400 | 0.600 | 482 | 0.483 | 0.178 | 0.633 |
| wm | en | same_tokens | 400 | 0.600 | 0.800 | 273 | 0.694 | 0.242 | 0.879 |
| wm | en | same_tokens | 400 | 0.800 | 1.000 | 25 | 0.836 | 0.322 | 1.000 |
| wm | en | same_tokens | 800 | 0.000 | 0.050 | 1166 | 0.011 | 0.001 | 0.002 |
| wm | en | same_tokens | 800 | 0.050 | 0.100 | 246 | 0.074 | 0.028 | 0.008 |
| wm | en | same_tokens | 800 | 0.100 | 0.200 | 179 | 0.139 | 0.059 | 0.140 |
| wm | en | same_tokens | 800 | 0.200 | 0.400 | 410 | 0.290 | 0.119 | 0.588 |
| wm | en | same_tokens | 800 | 0.400 | 0.600 | 396 | 0.514 | 0.194 | 0.934 |
| wm | en | same_tokens | 800 | 0.600 | 0.800 | 145 | 0.699 | 0.252 | 0.993 |
| wm | en | same_tokens | 800 | 0.800 | 1.000 | 8 | 0.859 | 0.328 | 1.000 |
| wm | en | same_tokens | 1500 | 0.000 | 0.050 | 429 | 0.011 | 0.002 | 0.012 |
| wm | en | same_tokens | 1500 | 0.050 | 0.100 | 77 | 0.071 | 0.030 | 0.052 |
| wm | en | same_tokens | 1500 | 0.100 | 0.200 | 80 | 0.145 | 0.056 | 0.263 |
| wm | en | same_tokens | 1500 | 0.200 | 0.400 | 217 | 0.251 | 0.090 | 0.631 |
| wm | en | same_tokens | 1500 | 0.400 | 0.600 | 66 | 0.490 | 0.139 | 0.803 |
| wm | en | same_tokens | 1500 | 0.600 | 0.800 | 85 | 0.751 | 0.223 | 1.000 |
| wm | en | same_words | 100 | 0.000 | 0.050 | 2531 | 0.004 | -0.006 | 0.000 |
| wm | en | same_words | 100 | 0.050 | 0.100 | 183 | 0.070 | 0.013 | 0.000 |
| wm | en | same_words | 100 | 0.100 | 0.200 | 132 | 0.146 | 0.053 | 0.000 |
| wm | en | same_words | 100 | 0.200 | 0.400 | 362 | 0.307 | 0.121 | 0.041 |
| wm | en | same_words | 100 | 0.400 | 0.600 | 408 | 0.487 | 0.188 | 0.194 |
| wm | en | same_words | 100 | 0.600 | 0.800 | 182 | 0.678 | 0.269 | 0.456 |
| wm | en | same_words | 100 | 0.800 | 1.000 | 35 | 0.858 | 0.308 | 0.657 |
| wm | en | same_words | 200 | 0.000 | 0.050 | 2242 | 0.005 | 0.002 | 0.000 |
| wm | en | same_words | 200 | 0.050 | 0.100 | 185 | 0.071 | 0.015 | 0.000 |
| wm | en | same_words | 200 | 0.100 | 0.200 | 204 | 0.156 | 0.047 | 0.005 |
| wm | en | same_words | 200 | 0.200 | 0.400 | 437 | 0.303 | 0.118 | 0.149 |
| wm | en | same_words | 200 | 0.400 | 0.600 | 453 | 0.490 | 0.182 | 0.426 |
| wm | en | same_words | 200 | 0.600 | 0.800 | 178 | 0.680 | 0.262 | 0.730 |
| wm | en | same_words | 200 | 0.800 | 1.000 | 23 | 0.837 | 0.309 | 1.000 |
| wm | en | same_words | 400 | 0.000 | 0.050 | 1646 | 0.007 | 0.002 | 0.000 |
| wm | en | same_words | 400 | 0.050 | 0.100 | 128 | 0.072 | 0.024 | 0.016 |
| wm | en | same_words | 400 | 0.100 | 0.200 | 228 | 0.159 | 0.063 | 0.061 |
| wm | en | same_words | 400 | 0.200 | 0.400 | 698 | 0.274 | 0.108 | 0.285 |
| wm | en | same_words | 400 | 0.400 | 0.600 | 439 | 0.503 | 0.192 | 0.800 |
| wm | en | same_words | 400 | 0.600 | 0.800 | 221 | 0.681 | 0.247 | 0.932 |
| wm | en | same_words | 400 | 0.800 | 1.000 | 17 | 0.839 | 0.339 | 1.000 |
| wm | en | same_words | 800 | 0.000 | 0.050 | 819 | 0.008 | 0.000 | 0.000 |
| wm | en | same_words | 800 | 0.050 | 0.100 | 90 | 0.073 | 0.034 | 0.056 |
| wm | en | same_words | 800 | 0.100 | 0.200 | 123 | 0.150 | 0.068 | 0.252 |
| wm | en | same_words | 800 | 0.200 | 0.400 | 429 | 0.266 | 0.108 | 0.592 |
| wm | en | same_words | 800 | 0.400 | 0.600 | 100 | 0.507 | 0.207 | 0.950 |
| wm | en | same_words | 800 | 0.600 | 0.800 | 241 | 0.640 | 0.221 | 0.992 |
| wm | en | same_words | 800 | 0.800 | 1.000 | 3 | 0.810 | 0.354 | 1.000 |
| wm | en | same_words | 1200 | 0.000 | 0.050 | 428 | 0.012 | 0.003 | 0.009 |
| wm | en | same_words | 1200 | 0.050 | 0.100 | 73 | 0.070 | 0.032 | 0.068 |
| wm | en | same_words | 1200 | 0.100 | 0.200 | 76 | 0.145 | 0.062 | 0.342 |
| wm | en | same_words | 1200 | 0.200 | 0.400 | 212 | 0.245 | 0.088 | 0.575 |
| wm | en | same_words | 1200 | 0.400 | 0.600 | 90 | 0.481 | 0.143 | 0.889 |
| wm | en | same_words | 1200 | 0.600 | 0.800 | 104 | 0.744 | 0.225 | 1.000 |
| wm | hi | same_tokens | 200 | 0.000 | 0.050 | 2291 | 0.003 | -0.012 | 0.000 |
| wm | hi | same_tokens | 200 | 0.050 | 0.100 | 280 | 0.071 | 0.012 | 0.000 |
| wm | hi | same_tokens | 200 | 0.100 | 0.200 | 317 | 0.140 | 0.015 | 0.003 |
| wm | hi | same_tokens | 200 | 0.200 | 0.400 | 380 | 0.295 | 0.048 | 0.008 |
| wm | hi | same_tokens | 200 | 0.400 | 0.600 | 306 | 0.487 | 0.088 | 0.033 |
| wm | hi | same_tokens | 200 | 0.600 | 0.800 | 176 | 0.681 | 0.139 | 0.102 |
| wm | hi | same_tokens | 200 | 0.800 | 1.000 | 44 | 0.887 | 0.159 | 0.182 |
| wm | hi | same_tokens | 400 | 0.000 | 0.050 | 2345 | 0.005 | -0.005 | 0.000 |
| wm | hi | same_tokens | 400 | 0.050 | 0.100 | 273 | 0.073 | 0.003 | 0.000 |
| wm | hi | same_tokens | 400 | 0.100 | 0.200 | 352 | 0.140 | 0.012 | 0.000 |
| wm | hi | same_tokens | 400 | 0.200 | 0.400 | 402 | 0.296 | 0.049 | 0.022 |
| wm | hi | same_tokens | 400 | 0.400 | 0.600 | 319 | 0.489 | 0.079 | 0.056 |
| wm | hi | same_tokens | 400 | 0.600 | 0.800 | 170 | 0.684 | 0.140 | 0.312 |
| wm | hi | same_tokens | 400 | 0.800 | 1.000 | 30 | 0.853 | 0.170 | 0.333 |
| wm | hi | same_tokens | 800 | 0.000 | 0.050 | 1959 | 0.006 | -0.006 | 0.000 |
| wm | hi | same_tokens | 800 | 0.050 | 0.100 | 353 | 0.074 | 0.000 | 0.000 |
| wm | hi | same_tokens | 800 | 0.100 | 0.200 | 325 | 0.139 | 0.010 | 0.003 |
| wm | hi | same_tokens | 800 | 0.200 | 0.400 | 369 | 0.312 | 0.049 | 0.065 |
| wm | hi | same_tokens | 800 | 0.400 | 0.600 | 480 | 0.505 | 0.073 | 0.188 |
| wm | hi | same_tokens | 800 | 0.600 | 0.800 | 151 | 0.680 | 0.138 | 0.623 |
| wm | hi | same_tokens | 800 | 0.800 | 1.000 | 20 | 0.851 | 0.201 | 0.950 |
| wm | hi | same_tokens | 1500 | 0.000 | 0.050 | 1541 | 0.009 | -0.003 | 0.000 |
| wm | hi | same_tokens | 1500 | 0.050 | 0.100 | 421 | 0.073 | 0.002 | 0.005 |
| wm | hi | same_tokens | 1500 | 0.100 | 0.200 | 341 | 0.143 | 0.013 | 0.009 |
| wm | hi | same_tokens | 1500 | 0.200 | 0.400 | 592 | 0.280 | 0.041 | 0.100 |
| wm | hi | same_tokens | 1500 | 0.400 | 0.600 | 271 | 0.489 | 0.074 | 0.391 |
| wm | hi | same_tokens | 1500 | 0.600 | 0.800 | 97 | 0.682 | 0.146 | 0.907 |
| wm | hi | same_tokens | 1500 | 0.800 | 1.000 | 19 | 0.857 | 0.194 | 0.947 |
| wm | hi | same_words | 100 | 0.000 | 0.050 | 2197 | 0.005 | -0.006 | 0.000 |
| wm | hi | same_words | 100 | 0.050 | 0.100 | 299 | 0.073 | 0.003 | 0.000 |
| wm | hi | same_words | 100 | 0.100 | 0.200 | 406 | 0.141 | 0.009 | 0.000 |
| wm | hi | same_words | 100 | 0.200 | 0.400 | 428 | 0.292 | 0.045 | 0.016 |
| wm | hi | same_words | 100 | 0.400 | 0.600 | 292 | 0.493 | 0.081 | 0.068 |
| wm | hi | same_words | 100 | 0.600 | 0.800 | 169 | 0.686 | 0.144 | 0.408 |
| wm | hi | same_words | 100 | 0.800 | 1.000 | 27 | 0.851 | 0.185 | 0.593 |
| wm | hi | same_words | 200 | 0.000 | 0.050 | 1944 | 0.007 | -0.005 | 0.000 |
| wm | hi | same_words | 200 | 0.050 | 0.100 | 347 | 0.075 | 0.003 | 0.000 |
| wm | hi | same_words | 200 | 0.100 | 0.200 | 398 | 0.143 | 0.009 | 0.003 |
| wm | hi | same_words | 200 | 0.200 | 0.400 | 438 | 0.299 | 0.047 | 0.064 |
| wm | hi | same_words | 200 | 0.400 | 0.600 | 463 | 0.519 | 0.081 | 0.238 |
| wm | hi | same_words | 200 | 0.600 | 0.800 | 199 | 0.668 | 0.123 | 0.558 |
| wm | hi | same_words | 200 | 0.800 | 1.000 | 22 | 0.853 | 0.194 | 0.955 |
| wm | hi | same_words | 400 | 0.000 | 0.050 | 1081 | 0.007 | -0.005 | 0.000 |
| wm | hi | same_words | 400 | 0.050 | 0.100 | 179 | 0.071 | -0.001 | 0.006 |
| wm | hi | same_words | 400 | 0.100 | 0.200 | 137 | 0.151 | 0.014 | 0.015 |
| wm | hi | same_words | 400 | 0.200 | 0.400 | 372 | 0.260 | 0.036 | 0.089 |
| wm | hi | same_words | 400 | 0.400 | 0.600 | 100 | 0.499 | 0.101 | 0.670 |
| wm | hi | same_words | 400 | 0.600 | 0.800 | 51 | 0.677 | 0.148 | 0.941 |
| wm | hi | same_words | 400 | 0.800 | 1.000 | 19 | 0.839 | 0.201 | 1.000 |
| wm | hi | same_words | 800 | 0.000 | 0.050 | 875 | 0.010 | -0.004 | 0.000 |
| wm | hi | same_words | 800 | 0.050 | 0.100 | 187 | 0.072 | -0.001 | 0.000 |
| wm | hi | same_words | 800 | 0.100 | 0.200 | 116 | 0.138 | 0.015 | 0.086 |
| wm | hi | same_words | 800 | 0.200 | 0.400 | 375 | 0.256 | 0.034 | 0.200 |
| wm | hi | same_words | 800 | 0.400 | 0.600 | 35 | 0.524 | 0.095 | 0.914 |
| wm | hi | same_words | 800 | 0.600 | 0.800 | 236 | 0.623 | 0.084 | 0.725 |
| wm | hi | same_words | 800 | 0.800 | 1.000 | 1 | 0.887 | 0.245 | 1.000 |
| wm | hi | same_words | 1200 | 0.000 | 0.050 | 609 | 0.013 | -0.004 | 0.000 |
| wm | hi | same_words | 1200 | 0.050 | 0.100 | 206 | 0.070 | 0.001 | 0.010 |
| wm | hi | same_words | 1200 | 0.100 | 0.200 | 91 | 0.133 | 0.013 | 0.055 |
| wm | hi | same_words | 1200 | 0.200 | 0.400 | 305 | 0.248 | 0.027 | 0.184 |
| wm | hi | same_words | 1200 | 0.400 | 0.600 | 73 | 0.499 | 0.005 | 0.041 |
| wm | hi | same_words | 1200 | 0.600 | 0.800 | 25 | 0.746 | 0.088 | 0.880 |

## Length trap

Tokens a level needs before its median text reaches the threshold: (threshold / strength)^2 scored tokens, divided by (1 - mask share), and in words via tokens per word.

| stream | phase | language | level | k | view | cutoff_used | n | median_strength | tokens_needed | words_needed |
|---|---|---|---|---|---|---|---|---|---|---|
| wm | ai_matched | en | G_title |  | same_tokens | 1500 | 86 | 0.280 | 121.628 | 101.456 |
| wm | ai_matched | en | G_title |  | same_words | 1200 | 122 | 0.274 | 125.233 | 105.435 |
| wm | ai_matched | en | O_outline |  | same_tokens | 1500 | 26 | 0.311 | 96.750 | 78.192 |
| wm | ai_matched | en | O_outline |  | same_words | 1200 | 30 | 0.303 | 101.370 | 83.819 |
| wm | ai_matched | hi | G_title |  | same_tokens | 1500 | 250 | 0.167 | 542.779 | 117.973 |
| wm | ai_matched | hi | G_title |  | same_words | 1200 | 52 | 0.166 | 1155.370 | 250.958 |
| wm | ai_matched | hi | O_outline |  | same_tokens | 1500 | 278 | 0.137 | 758.158 | 167.471 |
| wm | ai_matched | hi | O_outline |  | same_words | 800 | 149 | 0.135 | 1042.773 | 229.648 |
| wm | ai_prompt | en | G |  | same_tokens | 1500 | 92 | 0.284 | 118.938 | 98.812 |
| wm | ai_prompt | en | G |  | same_words | 1200 | 127 | 0.284 | 117.232 | 98.252 |
| wm | ai_prompt | hi | G |  | same_tokens | 1500 | 185 | 0.174 | 482.333 | 106.463 |
| wm | ai_prompt | hi | G |  | same_words | 1200 | 114 | 0.163 | 1131.751 | 253.622 |
| wm | continue | en | C_continue | 25 | same_tokens | 1500 | 85 | 0.222 | 196.941 | 159.558 |
| wm | continue | en | C_continue | 25 | same_words | 1200 | 104 | 0.224 | 194.998 | 160.877 |
| wm | continue | en | C_continue | 50 | same_tokens | 1500 | 63 | 0.152 | 440.418 | 350.633 |
| wm | continue | en | C_continue | 50 | same_words | 1200 | 88 | 0.153 | 420.164 | 344.604 |
| wm | continue | en | C_continue | 75 | same_tokens | 1500 | 197 | 0.087 | 1206.673 | 965.185 |
| wm | continue | en | C_continue | 75 | same_words | 1200 | 201 | 0.087 | 1201.248 | 973.904 |
| wm | continue | hi | C_continue | 25 | same_tokens | 1500 | 275 | 0.003 | 1293897.427 | 282107.553 |
| wm | continue | hi | C_continue | 25 | same_words | 1200 | 25 | 0.088 | 1887.857 | 418.849 |
| wm | continue | hi | C_continue | 50 | same_tokens | 1500 | 346 | -0.002 |  |  |
| wm | continue | hi | C_continue | 50 | same_words | 1200 | 72 | 0.003 | 1001165.460 | 218539.836 |
| wm | continue | hi | C_continue | 75 | same_tokens | 1500 | 545 | 0.008 | 182211.476 | 39829.805 |
| wm | continue | hi | C_continue | 75 | same_words | 1200 | 277 | 0.029 | 14742.473 | 3242.869 |
| wm | edit | en | L1_proofread |  | same_tokens | 1500 | 203 | -0.005 |  |  |
| wm | edit | en | L1_proofread |  | same_words | 1200 | 206 | -0.003 |  |  |
| wm | edit | en | L2_polish |  | same_tokens | 1500 | 201 | 0.004 | 495251.910 | 391671.284 |
| wm | edit | en | L2_polish |  | same_words | 1200 | 201 | 0.005 | 321923.542 | 258078.319 |
| wm | edit | en | L3_paraphrase |  | same_tokens | 1500 | 137 | 0.049 | 3832.047 | 3019.804 |
| wm | edit | en | L3_paraphrase |  | same_words | 1200 | 127 | 0.050 | 3620.821 | 2908.384 |
| wm | edit | en | L4_rewrite |  | same_tokens | 1500 | 68 | 0.031 | 9477.861 | 7388.652 |
| wm | edit | en | L4_rewrite |  | same_words | 1200 | 56 | 0.030 | 9846.968 | 7841.893 |
| wm | edit | hi | L1_proofread |  | same_tokens | 1500 | 554 | -0.003 |  |  |
| wm | edit | hi | L1_proofread |  | same_words | 1200 | 283 | -0.005 |  |  |
| wm | edit | hi | L2_polish |  | same_tokens | 1500 | 538 | 0.003 | 952658.264 | 207876.553 |
| wm | edit | hi | L2_polish |  | same_words | 1200 | 267 | -0.003 |  |  |
| wm | edit | hi | L3_paraphrase |  | same_tokens | 1500 | 519 | 0.031 | 11974.667 | 2635.683 |
| wm | edit | hi | L3_paraphrase |  | same_words | 1200 | 257 | 0.002 | 1872248.710 | 410788.859 |
| wm | edit | hi | L4_rewrite |  | same_tokens | 1500 | 505 | 0.077 | 1934.289 | 425.409 |
| wm | edit | hi | L4_rewrite |  | same_words | 1200 | 128 | 0.006 | 376644.225 | 83610.788 |

## Retokenisation (full raw generations)

| stream | language | level | n | mean_z_text | mean_z_ids | mean_diff_text_minus_ids | share_flag_disagree |
|---|---|---|---|---|---|---|---|
| ctrl | en | G | 482 | -0.030 | -0.030 | 0.000 | 0.000 |
| ctrl | hi | G | 641 | -0.000 | -0.000 | -0.000 | 0.000 |
| wm | en | C_continue | 2577 | 6.681 | 6.681 | -0.000 | 0.000 |
| wm | en | G | 482 | 7.905 | 7.905 | -0.001 | 0.000 |
| wm | en | G_title | 900 | 7.728 | 7.729 | -0.000 | 0.000 |
| wm | en | L1_proofread | 579 | -0.014 | -0.014 | 0.000 | 0.000 |
| wm | en | L2_polish | 604 | 0.332 | 0.333 | -0.000 | 0.000 |
| wm | en | L3_paraphrase | 804 | 2.981 | 2.981 | -0.000 | 0.000 |
| wm | en | L4_rewrite | 910 | 5.292 | 5.293 | -0.000 | 0.000 |
| wm | en | O_outline | 1094 | 7.696 | 7.697 | -0.000 | 0.000 |
| wm | hi | C_continue | 2898 | 4.426 | 4.426 | -0.000 | 0.000 |
| wm | hi | G | 634 | 4.951 | 4.952 | -0.000 | 0.000 |
| wm | hi | G_title | 1046 | 4.648 | 4.648 | 0.000 | 0.000 |
| wm | hi | L1_proofread | 609 | -0.226 | -0.226 | -0.000 | 0.000 |
| wm | hi | L2_polish | 660 | 0.205 | 0.205 | -0.000 | 0.000 |
| wm | hi | L3_paraphrase | 698 | 1.097 | 1.097 | -0.000 | 0.000 |
| wm | hi | L4_rewrite | 892 | 3.320 | 3.320 | -0.000 | 0.000 |
| wm | hi | O_outline | 1194 | 3.172 | 3.172 | 0.000 | 0.000 |

## Figures

![detection_same_words.png](figures/detection_same_words.png)
![detection_same_tokens.png](figures/detection_same_tokens.png)
![strength_vs_f.png](figures/strength_vs_f.png)
![human_z.png](figures/human_z.png)

## Caveats

* Cutoffs of one text are nested prefixes, and edit levels share source documents. Rows are not independent; every CI resamples whole pair_id clusters.
* Hindi same-tokens passages are the opening of a text (1,500 tokens is about 330 Hindi words), while English ones cover most of it.
* f_words aligns words after NFC and whitespace collapse. f_tokens counts tokens inside AI-written words. f_ngram uses the detector's n-gram length. Very long texts are aligned in windows (ANALYSIS.md).
* strength assumes z grows like sqrt(n_scored), which holds when the per-token signal is steady along the text.
