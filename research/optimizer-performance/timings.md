# Warm timing distributions

Milliseconds; median [min–max] (count). Repeated fits measure timing variability, not independent dataset reliability. All fits, accepted fit+validation, and independent validation are separate columns. Full IQRs and bootstrap intervals are in summary.json.

| Case | Population | Solver | Accepted / measured | Matched | All fit ms | Accepted + validation ms | Validation ms |
|---|---|---|---:|---:|---|---|---|
| 160_offset_-0.5 | optimizer | auglag | 10/10 | 10 | 3.03 [2.87–4.62] (10) | 17.3 [16.9–20.4] (10) | 14.3 [14.1–15.8] (10) |
| 160_offset_-0.5 | optimizer | slsqp | 0/10 | 0 | 8.5 [8.31–8.72] (10) | — | 1.36 [1.19–1.44] (10) |
| 160_offset_-0.5 | optimizer | trust-constr | 10/10 | 0 | 141 [139–145] (10) | 156 [154–160] (10) | 14.6 [14.4–14.8] (10) |
| 160_offset_-0.5 | optimizer_zero | auglag | 10/10 | 10 | 3.12 [2.9–3.28] (10) | 17.4 [16.9–18] (10) | 14.2 [14–14.7] (10) |
| 160_offset_-0.5 | optimizer_zero | slsqp | 10/10 | 10 | 1.95 [1.82–2.04] (10) | 16.1 [15.9–16.5] (10) | 14.2 [14–14.5] (10) |
| 160_offset_-0.5 | optimizer_zero | trust-constr | 10/10 | 0 | 140 [139–154] (10) | 155 [153–169] (10) | 14.6 [14.3–15.2] (10) |
| 160_offset_-0.5 | prepared | auglag | 10/10 | 10 | 3.07 [2.81–3.19] (10) | 17.4 [16.9–17.9] (10) | 14.4 [14–14.8] (10) |
| 160_offset_-0.5 | prepared | slsqp | 10/10 | 10 | 1.84 [1.68–2.07] (10) | 16.3 [15.8–16.8] (10) | 14.4 [14–14.9] (10) |
| 160_offset_-0.5 | prepared | trust-constr | 10/10 | 0 | 141 [138–143] (10) | 156 [153–158] (10) | 14.6 [14.4–15.2] (10) |
| 160_offset_-0.5 | public | auglag | 10/10 | 10 | 3.12 [2.94–3.23] (10) | 17.3 [17–18.3] (10) | 14.2 [14.1–15.1] (10) |
| 160_offset_-0.5 | public | slsqp | 0/10 | 0 | 8.52 [8.14–9.27] (10) | — | 1.32 [1.12–1.53] (10) |
| 160_offset_-0.5 | public | trust-constr | 10/10 | 0 | 141 [139–149] (10) | 155 [153–163] (10) | 14.6 [14.2–15] (10) |
| 162_normal_corrected | optimizer | auglag | 10/10 | 10 | 11.4 [10.9–12.5] (10) | 45.5 [44.7–47.6] (10) | 34.1 [33.7–35.4] (10) |
| 162_normal_corrected | optimizer | slsqp | 0/10 | 0 | 1.39 [1.29–1.72] (10) | — | 1.62 [1.51–1.94] (10) |
| 162_normal_corrected | optimizer | trust-constr | 10/10 | 10 | 7.04 [6.69–7.89] (10) | 41.1 [40.2–43.1] (10) | 34.1 [33.3–35.2] (10) |
| 162_normal_corrected | optimizer_zero | auglag | 10/10 | 10 | 11.3 [11–12.3] (10) | 45.5 [44.6–53.8] (10) | 34.1 [33.6–42.8] (10) |
| 162_normal_corrected | optimizer_zero | slsqp | 0/10 | 0 | 1.36 [1.23–1.46] (10) | — | 1.61 [1.5–1.7] (10) |
| 162_normal_corrected | optimizer_zero | trust-constr | 10/10 | 10 | 7.01 [6.7–8.07] (10) | 40.8 [40.3–44.1] (10) | 33.9 [33.4–36] (10) |
| 162_normal_corrected | prepared | auglag | 10/10 | 10 | 11.2 [10.9–12.9] (10) | 45.3 [44.5–48.9] (10) | 34.1 [33.4–36] (10) |
| 162_normal_corrected | prepared | slsqp | 0/10 | 0 | 1.27 [1.19–1.54] (10) | — | 1.62 [1.53–1.75] (10) |
| 162_normal_corrected | prepared | trust-constr | 10/10 | 10 | 7.03 [6.62–7.43] (10) | 40.8 [40.3–42.9] (10) | 33.9 [33.5–35.7] (10) |
| 162_normal_corrected | public | auglag | 10/10 | 10 | 11.4 [11.1–12] (10) | 45.3 [44.5–47] (10) | 34 [33.4–35] (10) |
| 162_normal_corrected | public | slsqp | 0/10 | 0 | 1.6 [1.49–1.78] (10) | — | 1.67 [1.59–1.79] (10) |
| 162_normal_corrected | public | trust-constr | 10/10 | 10 | 7.11 [6.69–7.93] (10) | 41.2 [40.3–43.3] (10) | 34 [33.6–35.4] (10) |
| 165_scaled | optimizer | auglag | 0/10 | 0 | 18.4 [18.2–18.6] (10) | — | 6.05 [5.93–6.16] (10) |
| 165_scaled | optimizer | slsqp | 0/10 | 0 | 1.94 [1.9–1.97] (10) | — | 6.04 [5.96–6.3] (10) |
| 165_scaled | optimizer | trust-constr | 0/10 | 0 | 29.7 [29.5–30.1] (10) | — | 6 [5.9–6.12] (10) |
| 165_scaled | optimizer_zero | auglag | 0/10 | 0 | 18.4 [18.2–18.6] (10) | — | 6.03 [5.91–6.23] (10) |
| 165_scaled | optimizer_zero | slsqp | 0/10 | 0 | 1.94 [1.9–2] (10) | — | 6.03 [5.94–6.1] (10) |
| 165_scaled | optimizer_zero | trust-constr | 0/10 | 0 | 29.7 [29.6–29.9] (10) | — | 5.97 [5.9–6.26] (10) |
| 165_scaled | prepared | auglag | 0/10 | 0 | 18.2 [17.9–18.4] (10) | — | 6.04 [5.94–6.21] (10) |
| 165_scaled | prepared | slsqp | 0/10 | 0 | 1.87 [1.85–1.95] (10) | — | 6 [5.91–6.2] (10) |
| 165_scaled | prepared | trust-constr | 0/10 | 0 | 29.7 [29.5–29.8] (10) | — | 6.03 [5.89–6.18] (10) |
| 165_scaled | public | auglag | 0/10 | 0 | 18.4 [18.1–18.6] (10) | — | 6.01 [5.87–6.1] (10) |
| 165_scaled | public | slsqp | 0/10 | 0 | 2 [1.94–2.06] (10) | — | 6.09 [5.94–6.32] (10) |
| 165_scaled | public | trust-constr | 0/10 | 0 | 29.8 [29.6–29.9] (10) | — | 6 [5.86–6.09] (10) |
| 165_scaled | r_prepared | R | 0/10 | 0 | 32 [31–43] (10) | — | 1.33 [1.26–1.5] (10) |
| 165_scaled | r_public | R | 0/10 | 0 | 7 [6–8] (10) | — | 1.77 [1.67–1.96] (10) |
| family_normal_exact | optimizer | auglag | 10/10 | 0 | 7.63 [7.53–7.68] (10) | 57.1 [56.9–58.4] (10) | 49.5 [49.4–50.7] (10) |
| family_normal_exact | optimizer | slsqp | 10/10 | 0 | 1.91 [1.86–1.98] (10) | 51.4 [51.1–51.8] (10) | 49.5 [49.3–49.9] (10) |
| family_normal_exact | optimizer | trust-constr | 10/10 | 0 | 9.85 [9.71–10.1] (10) | 59.3 [59.1–59.8] (10) | 49.5 [49.2–49.7] (10) |
| family_normal_exact | optimizer_zero | auglag | 10/10 | 0 | 7.61 [7.53–7.66] (10) | 57 [56.8–57.4] (10) | 49.4 [49.2–49.8] (10) |
| family_normal_exact | optimizer_zero | slsqp | 10/10 | 0 | 1.92 [1.89–1.95] (10) | 51.4 [51.3–51.6] (10) | 49.5 [49.3–49.7] (10) |
| family_normal_exact | optimizer_zero | trust-constr | 10/10 | 0 | 9.87 [9.77–10] (10) | 59.5 [59.3–59.7] (10) | 49.6 [49.5–49.8] (10) |
| family_normal_exact | prepared | auglag | 10/10 | 0 | 7.52 [7.47–7.63] (10) | 56.9 [56.8–57.2] (10) | 49.4 [49.3–49.6] (10) |
| family_normal_exact | prepared | slsqp | 10/10 | 0 | 1.82 [1.8–1.89] (10) | 51.4 [51.1–51.6] (10) | 49.5 [49.3–49.7] (10) |
| family_normal_exact | prepared | trust-constr | 10/10 | 0 | 9.91 [9.69–9.97] (10) | 59.4 [59.2–59.7] (10) | 49.5 [49.4–49.8] (10) |
| family_normal_exact | public | auglag | 10/10 | 0 | 7.63 [7.52–7.79] (10) | 57.1 [56.9–57.6] (10) | 49.4 [49.3–49.8] (10) |
| family_normal_exact | public | slsqp | 10/10 | 0 | 1.93 [1.91–1.99] (10) | 51.6 [51.5–51.7] (10) | 49.6 [49.5–49.8] (10) |
| family_normal_exact | public | trust-constr | 10/10 | 0 | 9.94 [9.87–9.99] (10) | 59.5 [59.3–59.6] (10) | 49.5 [49.4–49.7] (10) |
| family_normal_exact | r_prepared | R | 10/10 | 0 | 22 [20–25] (10) | 71.3 [69.3–75.5] (10) | 49.7 [49.2–50.5] (10) |
| family_normal_exact | r_public | R | 0/10 | 0 | 13 [12–15] (10) | — | 2.41 [2.37–2.56] (10) |
| family_normal_interval | optimizer | auglag | 0/10 | 0 | 14.4 [14–14.8] (10) | — | 2.33 [2.23–2.54] (10) |
| family_normal_interval | optimizer | slsqp | 10/10 | 0 | 3.15 [2.99–3.32] (10) | 64.2 [63.4–64.6] (10) | 61 [60.4–61.4] (10) |
| family_normal_interval | optimizer | trust-constr | 0/10 | 0 | 12.3 [11.9–12.8] (10) | — | 2.32 [2.14–2.48] (10) |
| family_normal_interval | optimizer_zero | auglag | 0/10 | 0 | 14.5 [14.1–14.7] (10) | — | 2.36 [2.2–2.46] (10) |
| family_normal_interval | optimizer_zero | slsqp | 10/10 | 0 | 3.14 [3–3.43] (10) | 64.2 [63.2–65] (10) | 61.1 [60.2–61.7] (10) |
| family_normal_interval | optimizer_zero | trust-constr | 0/10 | 0 | 12.3 [12.1–12.6] (10) | — | 2.33 [2.08–2.51] (10) |
| family_normal_interval | prepared | auglag | 0/10 | 0 | 14.3 [14–14.6] (10) | — | 2.36 [2.13–2.55] (10) |
| family_normal_interval | prepared | slsqp | 10/10 | 0 | 3.06 [2.92–3.26] (10) | 64.1 [63.6–64.5] (10) | 61 [60.6–61.4] (10) |
| family_normal_interval | prepared | trust-constr | 0/10 | 0 | 12.1 [11.8–12.5] (10) | — | 2.3 [2.13–2.37] (10) |
| family_normal_interval | public | auglag | 0/10 | 0 | 14.6 [14.2–14.9] (10) | — | 2.38 [2.19–2.51] (10) |
| family_normal_interval | public | slsqp | 10/10 | 0 | 3.28 [3.17–3.6] (10) | 64.5 [63.8–65.1] (10) | 61.2 [60.7–61.7] (10) |
| family_normal_interval | public | trust-constr | 0/10 | 0 | 12.7 [12–13] (10) | — | 2.32 [2.14–2.49] (10) |
| family_normal_right | optimizer | auglag | 0/10 | 0 | 17.5 [17.4–18.2] (10) | — | 2.48 [2.44–2.52] (10) |
| family_normal_right | optimizer | slsqp | 0/10 | 0 | 1.95 [1.9–2.01] (10) | — | 2.46 [2.43–2.55] (10) |
| family_normal_right | optimizer | trust-constr | 0/10 | 0 | 10.1 [9.92–10.4] (10) | — | 2.5 [2.45–2.53] (10) |
| family_normal_right | optimizer_zero | auglag | 0/10 | 0 | 17.4 [17.2–17.5] (10) | — | 2.48 [2.44–2.58] (10) |
| family_normal_right | optimizer_zero | slsqp | 0/10 | 0 | 1.96 [1.89–2] (10) | — | 2.46 [2.38–2.52] (10) |
| family_normal_right | optimizer_zero | trust-constr | 0/10 | 0 | 10 [9.93–10.2] (10) | — | 2.47 [2.42–2.52] (10) |
| family_normal_right | prepared | auglag | 0/10 | 0 | 17.5 [17.3–17.6] (10) | — | 2.49 [2.45–2.52] (10) |
| family_normal_right | prepared | slsqp | 0/10 | 0 | 1.89 [1.8–1.93] (10) | — | 2.45 [2.4–2.65] (10) |
| family_normal_right | prepared | trust-constr | 0/10 | 0 | 9.94 [9.84–10.1] (10) | — | 2.5 [2.47–2.56] (10) |
| family_normal_right | public | auglag | 0/10 | 0 | 17.6 [17.4–18.3] (10) | — | 2.48 [2.44–2.67] (10) |
| family_normal_right | public | slsqp | 0/10 | 0 | 2.04 [1.97–2.11] (10) | — | 2.45 [2.42–2.49] (10) |
| family_normal_right | public | trust-constr | 0/10 | 0 | 10.2 [10–10.5] (10) | — | 2.5 [2.46–2.59] (10) |
| family_normal_right | r_prepared | R | 0/10 | 0 | 114 [111–151] (10) | — | 2.62 [2.57–2.82] (10) |
| family_normal_right | r_public | R | 0/10 | 0 | 19.5 [18–22] (10) | — | 2.67 [2.6–2.8] (10) |
| features_27_s1 | optimizer | auglag | 0/10 | 0 | 301 [299–309] (10) | — | 2.08 [2.01–2.37] (10) |
| features_27_s1 | optimizer | slsqp | 10/10 | 0 | 2.65 [2.56–2.86] (10) | 30 [29.6–30.4] (10) | 27.3 [27–27.7] (10) |
| features_27_s1 | optimizer | trust-constr | 10/10 | 10 | 8.66 [8.5–8.96] (10) | 35.9 [35.6–36.5] (10) | 27.3 [27.1–27.6] (10) |
| features_27_s1 | optimizer_zero | auglag | 0/10 | 0 | 70.9 [70.3–71.1] (10) | — | 2.04 [1.97–2.11] (10) |
| features_27_s1 | optimizer_zero | slsqp | 10/10 | 0 | 2.68 [2.57–2.77] (10) | 29.9 [29.8–30.4] (10) | 27.3 [27.1–27.7] (10) |
| features_27_s1 | optimizer_zero | trust-constr | 10/10 | 10 | 8.68 [8.41–8.9] (10) | 36.1 [35.7–36.4] (10) | 27.4 [27–27.7] (10) |
| features_27_s1 | prepared | auglag | 0/10 | 0 | 65.8 [65.5–67] (10) | — | 2.07 [1.98–2.11] (10) |
| features_27_s1 | prepared | slsqp | 10/10 | 0 | 2.62 [2.44–2.77] (10) | 29.9 [29.6–30.4] (10) | 27.4 [27.2–27.8] (10) |
| features_27_s1 | prepared | trust-constr | 10/10 | 10 | 8.56 [8.38–8.68] (10) | 36 [35.7–36.4] (10) | 27.4 [27.2–27.8] (10) |
| features_27_s1 | public | auglag | 0/10 | 0 | 301 [300–309] (10) | — | 2.12 [1.99–2.5] (10) |
| features_27_s1 | public | slsqp | 10/10 | 0 | 2.71 [2.59–3.12] (10) | 30.1 [29.8–31.8] (10) | 27.4 [27.1–28.7] (10) |
| features_27_s1 | public | trust-constr | 10/10 | 10 | 8.8 [8.5–9.26] (10) | 36.2 [36–37.9] (10) | 27.5 [27.2–28.6] (10) |
| interactions_00_s0 | optimizer | auglag | 10/10 | 10 | 1.35 [1.28–1.39] (10) | 27.4 [27.1–28.7] (10) | 26.1 [25.7–27.4] (10) |
| interactions_00_s0 | optimizer | slsqp | 10/10 | 0 | 0.732 [0.656–0.89] (10) | 26.5 [25.9–27] (10) | 25.9 [25.2–26.3] (10) |
| interactions_00_s0 | optimizer | trust-constr | 10/10 | 10 | 22 [21.3–23.2] (10) | 48.1 [46.5–49.5] (10) | 26.1 [25.1–26.4] (10) |
| interactions_00_s0 | optimizer_zero | auglag | 10/10 | 10 | 1.35 [1.19–1.79] (10) | 27.4 [26.6–28.4] (10) | 26 [25.4–26.7] (10) |
| interactions_00_s0 | optimizer_zero | slsqp | 10/10 | 0 | 0.724 [0.623–0.905] (10) | 26.5 [25.8–30.3] (10) | 25.8 [25.2–29.6] (10) |
| interactions_00_s0 | optimizer_zero | trust-constr | 10/10 | 10 | 22.1 [21.2–22.5] (10) | 48.1 [46.5–48.8] (10) | 26 [25.3–26.4] (10) |
| interactions_00_s0 | prepared | auglag | 10/10 | 10 | 0.683 [0.644–0.746] (10) | 26.8 [26.5–27.1] (10) | 26.1 [25.7–26.5] (10) |
| interactions_00_s0 | prepared | slsqp | 10/10 | 0 | 0.532 [0.47–0.606] (10) | 26.5 [25.7–27.4] (10) | 26 [25.2–26.8] (10) |
| interactions_00_s0 | prepared | trust-constr | 10/10 | 10 | 21.8 [21.7–24.8] (10) | 48 [47.8–51.7] (10) | 26.2 [25.8–27] (10) |
| interactions_00_s0 | public | auglag | 10/10 | 10 | 1.77 [1.65–1.94] (10) | 28.2 [27.4–28.5] (10) | 26.4 [25.7–26.6] (10) |
| interactions_00_s0 | public | slsqp | 10/10 | 0 | 1.2 [1.14–1.4] (10) | 27.7 [27–28.2] (10) | 26.5 [25.9–26.8] (10) |
| interactions_00_s0 | public | trust-constr | 10/10 | 10 | 22.7 [22.2–23.7] (10) | 49.2 [48.4–50.3] (10) | 26.4 [26.2–26.9] (10) |
| interactions_08_s0 | optimizer | auglag | 0/10 | 0 | 5.86 [5.77–6.34] (10) | — | 3.81 [3.69–4.13] (10) |
| interactions_08_s0 | optimizer | slsqp | 10/10 | 0 | 1.33 [1.26–1.56] (10) | 166 [166–170] (10) | 165 [165–169] (10) |
| interactions_08_s0 | optimizer | trust-constr | 0/10 | 0 | 32.3 [31.7–33.7] (10) | — | 3.79 [3.68–4.12] (10) |
| interactions_08_s0 | optimizer_zero | auglag | 0/10 | 0 | 6.09 [5.78–6.62] (10) | — | 3.83 [3.73–4.1] (10) |
| interactions_08_s0 | optimizer_zero | slsqp | 10/10 | 0 | 1.41 [1.25–1.62] (10) | 166 [164–169] (10) | 165 [163–167] (10) |
| interactions_08_s0 | optimizer_zero | trust-constr | 0/10 | 0 | 32.2 [31.8–34.1] (10) | — | 3.8 [3.67–3.94] (10) |
| interactions_08_s0 | prepared | auglag | 0/10 | 0 | 5.69 [5.61–5.86] (10) | — | 3.86 [3.81–4] (10) |
| interactions_08_s0 | prepared | slsqp | 10/10 | 0 | 1.13 [1.11–1.22] (10) | 166 [165–168] (10) | 165 [164–167] (10) |
| interactions_08_s0 | prepared | trust-constr | 0/10 | 0 | 31.9 [31.5–33.3] (10) | — | 3.8 [3.67–4.05] (10) |
| interactions_08_s0 | public | auglag | 0/10 | 0 | 9.05 [8.94–9.33] (10) | — | 3.83 [3.77–4.19] (10) |
| interactions_08_s0 | public | slsqp | 10/10 | 0 | 4.36 [4.34–4.62] (10) | 172 [171–174] (10) | 168 [167–169] (10) |
| interactions_08_s0 | public | trust-constr | 0/10 | 0 | 35.3 [34.9–36.5] (10) | — | 3.82 [3.72–4.14] (10) |
| sizes_00_s0 | optimizer | auglag | 10/10 | 10 | 1.09 [1.03–1.18] (10) | 10.9 [10.8–11.1] (10) | 9.78 [9.62–10] (10) |
| sizes_00_s0 | optimizer | slsqp | 0/10 | 0 | 0.82 [0.767–0.856] (10) | — | 0.855 [0.828–0.924] (10) |
| sizes_00_s0 | optimizer | trust-constr | 10/10 | 10 | 3.2 [3.02–3.34] (10) | 13.1 [12.9–13.3] (10) | 9.92 [9.59–10] (10) |
| sizes_00_s0 | optimizer_zero | auglag | 10/10 | 10 | 1.09 [1–1.17] (10) | 10.9 [10.7–11.1] (10) | 9.8 [9.71–9.96] (10) |
| sizes_00_s0 | optimizer_zero | slsqp | 0/10 | 0 | 0.851 [0.775–0.898] (10) | — | 0.87 [0.831–0.907] (10) |
| sizes_00_s0 | optimizer_zero | trust-constr | 10/10 | 10 | 3.21 [3.01–3.42] (10) | 13 [12.7–13.3] (10) | 9.79 [9.66–10.1] (10) |
| sizes_00_s0 | prepared | auglag | 10/10 | 10 | 0.858 [0.786–0.927] (10) | 10.7 [10.6–11.2] (10) | 9.88 [9.76–10.3] (10) |
| sizes_00_s0 | prepared | slsqp | 0/10 | 0 | 0.78 [0.656–0.855] (10) | — | 0.874 [0.821–0.925] (10) |
| sizes_00_s0 | prepared | trust-constr | 10/10 | 10 | 3.19 [3.07–3.27] (10) | 13 [12.9–13.4] (10) | 9.85 [9.72–10.1] (10) |
| sizes_00_s0 | public | auglag | 10/10 | 10 | 1.16 [1.11–1.23] (10) | 11 [10.9–11.4] (10) | 9.87 [9.8–10.2] (10) |
| sizes_00_s0 | public | slsqp | 0/10 | 0 | 0.914 [0.83–0.953] (10) | — | 0.879 [0.855–0.909] (10) |
| sizes_00_s0 | public | trust-constr | 10/10 | 10 | 3.25 [3.11–3.32] (10) | 13.1 [13.1–13.3] (10) | 9.93 [9.79–10] (10) |
| sizes_05_s0 | optimizer | auglag | 0/10 | 0 | 86.8 [86.2–87.8] (10) | — | 15.1 [15–15.2] (10) |
| sizes_05_s0 | optimizer | slsqp | 10/10 | 0 | 11.4 [11.2–12.7] (10) | 559 [557–569] (10) | 547 [546–558] (10) |
| sizes_05_s0 | optimizer | trust-constr | 0/10 | 0 | 33.4 [33–34.9] (10) | — | 15.1 [14.8–15.4] (10) |
| sizes_05_s0 | optimizer_zero | auglag | 0/10 | 0 | 86.7 [86.2–88.7] (10) | — | 15.2 [15–15.4] (10) |
| sizes_05_s0 | optimizer_zero | slsqp | 10/10 | 0 | 11.9 [11.2–12.7] (10) | 559 [557–573] (10) | 547 [545–562] (10) |
| sizes_05_s0 | optimizer_zero | trust-constr | 0/10 | 0 | 34.9 [33.2–35.8] (10) | — | 15.1 [14.6–15.2] (10) |
| sizes_05_s0 | prepared | auglag | 0/10 | 0 | 85.9 [85.4–88.2] (10) | — | 15.1 [15–15.4] (10) |
| sizes_05_s0 | prepared | slsqp | 10/10 | 0 | 10.8 [10.7–12.2] (10) | 559 [556–568] (10) | 547 [545–556] (10) |
| sizes_05_s0 | prepared | trust-constr | 0/10 | 0 | 33.7 [32.8–34.5] (10) | — | 15.1 [15–15.6] (10) |
| sizes_05_s0 | public | auglag | 0/10 | 0 | 87.5 [86.9–88.8] (10) | — | 15.1 [14.9–15.4] (10) |
| sizes_05_s0 | public | slsqp | 10/10 | 0 | 12.1 [11.9–13.3] (10) | 560 [558–571] (10) | 548 [546–559] (10) |
| sizes_05_s0 | public | trust-constr | 0/10 | 0 | 34.2 [33.9–37.3] (10) | — | 15.1 [14.8–15.6] (10) |
