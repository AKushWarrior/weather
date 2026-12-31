# Results on years and stations the model never saw

I scored the model on two final test years, July 2024 to June 2026, after every choice in the [choices made before the
final test](choices.md) was committed. It trained only on the years before each one, with a gap of 16 days. About a fifth
of the stations, in whole clusters, were left out of training altogether. The model files that the library downloads
learned from every station, so they are later fits of the same model.

This page has the second reading of those years. I read them once, changed three things on the evidence of earlier years
alone, committed the changes, and read them again. The section on the two readings compares them.

The model passes each test it was built for:

- It beats raw GEFS and its own first stage on temperature and wind in every lead band, at stations it trained on and at
  stations left out.
- It beats calibrated NBM in all four lead bands that NBM reaches, so no band falls back to NBM.
- Its central 80 percent intervals hold 78 to 80 percent of outcomes in every lead band.

Two results count against it. A station's own NBM bulletin forecasts that station's wind better than the model does when
the model has never seen the station, and its temperature better in the first three days. That comparison leaves out
HRRR. And with HRRR, the temperature intervals are too narrow at some stations left out: they hold 75 to 76 percent of
outcomes at airports and at stations mounted to a standard.

## Terms

- GEFS is NOAA's Global Ensemble Forecast System, version 12. Raw GEFS is its forecast at the point, unchanged.
- NBM is NOAA's National Blend of Models. Calibrated NBM has its past errors taken out. At a station left out, it is the
  forecast carried from the bulletins of the stations around it.
- Stage 1 is a weighted mean of GEFS, NBM, and the climate, with no trees and no station history.
- The score is the continuous ranked probability score (CRPS), which reads like an average miss in the same units and
  also charges for being too sure or too vague. The chance of precipitation uses log loss. Lower is better in both.
- Brackets hold 95 percent intervals from resampling the 105 weeks in which the forecasts were issued.

## All lead times together

The tables up to the one for places away from airports have the forecast without the High-Resolution Rapid Refresh
(HRRR), which has a section of its own.

The first table has the model's score minus each other forecast's, so a negative number is a gain. About 460 of the
airports were left out, and the test has 4.3 million forecasts of temperature.

| Variable | Stations | Minus raw GEFS | Minus stage 1 | Minus NBM |
|---|---|---|---|---|
| Temperature, °F | Left out | -0.874 [-0.909, -0.840] | -0.160 [-0.171, -0.149] | -0.174 [-0.186, -0.163] |
| Temperature, °F | Trained on | -0.864 [-0.896, -0.828] | -0.179 [-0.192, -0.166] | -0.195 [-0.207, -0.183] |
| Wind speed, mph | Left out | -0.542 [-0.559, -0.524] | -0.057 [-0.060, -0.054] | -0.059 [-0.062, -0.055] |
| Wind speed, mph | Trained on | -0.959 [-0.983, -0.934] | -0.122 [-0.127, -0.117] | -0.110 [-0.115, -0.106] |
| Wind direction, degrees | Left out | -3.71 [-3.82, -3.60] | -0.81 [-0.84, -0.78] | -2.31 [-2.38, -2.24] |
| Wind direction, degrees | Trained on | -4.42 [-4.55, -4.28] | -1.61 [-1.65, -1.57] | -2.31 [-2.39, -2.24] |
| Chance of precipitation | Left out | -0.090 [-0.096, -0.085] | -0.002 [-0.003, -0.002] | -0.012 [-0.013, -0.011] |
| Chance of precipitation | Trained on | -0.105 [-0.114, -0.097] | -0.004 [-0.004, -0.004] | -0.013 [-0.014, -0.012] |
| Precipitation, 0.01 inch | Left out | -0.150 [-0.160, -0.140] | -0.006 [-0.007, -0.005] | no amount |
| Precipitation, 0.01 inch | Trained on | -0.180 [-0.196, -0.164] | -0.009 [-0.010, -0.008] | no amount |

For temperature and wind, every interval against raw GEFS and stage 1 also excludes zero within each lead band. The
closest is temperature at stations left out, 11 to 16 days ahead: -0.108 [-0.146, -0.070] °F against stage 1.

## By lead time, at stations left out

| Variable | Lead | Model | Raw GEFS | Stage 1 | Calibrated NBM | Model minus NBM |
|---|---|---|---|---|---|---|
| Temperature, °F | 7 to 23 h | 1.559 | 2.902 | 1.726 | 1.732 | -0.170 [-0.181, -0.159] |
| Temperature, °F | 1 to 3 days | 1.776 | 2.982 | 1.941 | 1.941 | -0.163 [-0.175, -0.152] |
| Temperature, °F | 3 to 7 days | 2.460 | 3.328 | 2.666 | 2.664 | -0.197 [-0.213, -0.182] |
| Temperature, °F | 7 to 11 days | 3.595 | 4.179 | 3.747 | 3.738 | -0.167 [-0.195, -0.142] |
| Temperature, °F | 11 to 16 days | 4.476 | 4.845 | 4.584 | | none |
| Wind speed, mph | 7 to 23 h | 1.641 | 2.239 | 1.710 | 1.709 | -0.068 [-0.074, -0.063] |
| Wind speed, mph | 1 to 3 days | 1.738 | 2.312 | 1.803 | 1.802 | -0.063 [-0.069, -0.058] |
| Wind speed, mph | 3 to 7 days | 2.043 | 2.545 | 2.107 | 2.102 | -0.059 [-0.066, -0.052] |
| Wind speed, mph | 7 to 11 days | 2.340 | 2.852 | 2.382 | 2.383 | -0.044 [-0.051, -0.037] |
| Wind speed, mph | 11 to 16 days | 2.437 | 2.961 | 2.480 | | none |
| Wind direction, degrees | 7 to 23 h | 20.37 | 26.19 | 21.69 | 22.66 | -2.292 [-2.365, -2.213] |
| Wind direction, degrees | 1 to 3 days | 22.08 | 27.28 | 23.30 | 24.51 | -2.432 [-2.522, -2.344] |
| Wind direction, degrees | 3 to 7 days | 27.80 | 31.60 | 28.69 | 30.14 | -2.337 [-2.428, -2.244] |
| Wind direction, degrees | 7 to 11 days | 35.52 | 37.82 | 35.90 | 37.54 | -2.165 [-2.325, -1.994] |
| Wind direction, degrees | 11 to 16 days | 38.76 | 40.18 | 38.99 | | none |
| Chance of precipitation | 7 to 23 h | 0.138 | 0.277 | 0.142 | 0.156 | -0.018 [-0.020, -0.016] |
| Chance of precipitation | 1 to 3 days | 0.154 | 0.262 | 0.158 | 0.167 | -0.013 [-0.014, -0.012] |
| Chance of precipitation | 3 to 7 days | 0.193 | 0.271 | 0.196 | 0.204 | -0.011 [-0.013, -0.010] |
| Chance of precipitation | 7 to 11 days | 0.231 | 0.298 | 0.231 | 0.237 | -0.007 [-0.009, -0.005] |
| Chance of precipitation | 11 to 16 days | 0.250 | 0.308 | 0.251 | | none |
| Precipitation, 0.01 inch | 7 to 23 h | 0.614 | 0.832 | 0.625 | | none |
| Precipitation, 0.01 inch | 1 to 3 days | 0.640 | 0.821 | 0.650 | | none |
| Precipitation, 0.01 inch | 3 to 7 days | 0.717 | 0.856 | 0.723 | | none |
| Precipitation, 0.01 inch | 7 to 11 days | 0.791 | 0.906 | 0.794 | | none |
| Precipitation, 0.01 inch | 11 to 16 days | 0.803 | 0.899 | 0.805 | | none |

NBM ends 11 days out, and its bulletins have no amount of precipitation in a form I could use. The model's gain over
stage 1 on the chance of precipitation can't be told from zero 7 to 11 days out.

## By lead time, at stations trained on

| Variable | Lead | Model | Raw GEFS | Stage 1 | Calibrated NBM | Model minus NBM |
|---|---|---|---|---|---|---|
| Temperature, °F | 7 to 23 h | 1.215 | 2.611 | 1.434 | 1.427 | -0.214 [-0.227, -0.202] |
| Temperature, °F | 1 to 3 days | 1.534 | 2.730 | 1.723 | 1.714 | -0.182 [-0.196, -0.169] |
| Temperature, °F | 3 to 7 days | 2.362 | 3.186 | 2.567 | 2.575 | -0.209 [-0.225, -0.194] |
| Temperature, °F | 7 to 11 days | 3.639 | 4.184 | 3.778 | 3.795 | -0.174 [-0.203, -0.143] |
| Temperature, °F | 11 to 16 days | 4.545 | 4.903 | 4.690 | | none |
| Wind speed, mph | 7 to 23 h | 1.273 | 2.353 | 1.437 | 1.410 | -0.137 [-0.142, -0.131] |
| Wind speed, mph | 1 to 3 days | 1.415 | 2.461 | 1.552 | 1.531 | -0.116 [-0.121, -0.111] |
| Wind speed, mph | 3 to 7 days | 1.801 | 2.710 | 1.936 | 1.914 | -0.114 [-0.121, -0.106] |
| Wind speed, mph | 7 to 11 days | 2.169 | 3.045 | 2.259 | 2.239 | -0.073 [-0.081, -0.064] |
| Wind speed, mph | 11 to 16 days | 2.280 | 3.165 | 2.365 | | none |
| Wind direction, degrees | 7 to 23 h | 15.54 | 22.28 | 17.92 | 17.59 | -2.081 [-2.145, -2.018] |
| Wind direction, degrees | 1 to 3 days | 18.17 | 23.99 | 20.54 | 20.80 | -2.676 [-2.745, -2.609] |
| Wind direction, degrees | 3 to 7 days | 25.83 | 30.24 | 27.67 | 28.45 | -2.671 [-2.776, -2.563] |
| Wind direction, degrees | 7 to 11 days | 35.82 | 38.70 | 36.77 | 37.47 | -1.803 [-2.004, -1.607] |
| Wind direction, degrees | 11 to 16 days | 39.42 | 41.65 | 39.93 | | none |
| Chance of precipitation | 7 to 23 h | 0.137 | 0.294 | 0.144 | 0.156 | -0.019 [-0.020, -0.017] |
| Chance of precipitation | 1 to 3 days | 0.155 | 0.279 | 0.161 | 0.170 | -0.014 [-0.016, -0.013] |
| Chance of precipitation | 3 to 7 days | 0.196 | 0.287 | 0.200 | 0.208 | -0.012 [-0.013, -0.010] |
| Chance of precipitation | 7 to 11 days | 0.233 | 0.315 | 0.235 | 0.239 | -0.006 [-0.008, -0.005] |
| Chance of precipitation | 11 to 16 days | 0.249 | 0.320 | 0.249 | | none |
| Precipitation, 0.01 inch | 7 to 23 h | 0.713 | 0.976 | 0.731 | | none |
| Precipitation, 0.01 inch | 1 to 3 days | 0.758 | 0.978 | 0.773 | | none |
| Precipitation, 0.01 inch | 3 to 7 days | 0.849 | 1.012 | 0.856 | | none |
| Precipitation, 0.01 inch | 7 to 11 days | 0.910 | 1.049 | 0.913 | | none |
| Precipitation, 0.01 inch | 11 to 16 days | 0.928 | 1.042 | 0.929 | | none |

## Against a station's own NBM bulletin

NBM knows the history of the stations it issues bulletins for. The model has none at a station left out, so this is a
harder test than the ones before it. The table has the model's score minus the bulletin's.

| Variable | 7 to 23 h | 1 to 3 days | 3 to 7 days | 7 to 11 days |
|---|---|---|---|---|
| Temperature, °F | +0.118 [+0.104, +0.132] | +0.074 [+0.059, +0.090] | -0.089 [-0.105, -0.074] | -0.101 [-0.130, -0.070] |
| Wind speed, mph | +0.169 [+0.159, +0.178] | +0.158 [+0.149, +0.167] | +0.097 [+0.089, +0.106] | +0.069 [+0.060, +0.078] |
| Wind direction, degrees | -0.189 [-0.292, -0.089] | -1.332 [-1.417, -1.246] | -2.116 [-2.211, -2.021] | -2.017 [-2.177, -1.838] |
| Chance of precipitation | -0.017 [-0.019, -0.016] | -0.012 [-0.014, -0.011] | -0.011 [-0.012, -0.009] | -0.007 [-0.008, -0.005] |

The bulletin is better on wind speed at every lead time, and on temperature in the first three days. The model is better
on direction, precipitation, and temperature past three days. At a station the model trained on, it beats the bulletin
on all four.

## Coverage

The table has the share of outcomes inside the central 80 percent interval. The target set beforehand was 77 to 83
percent.

| Variable | Stations | 7 to 23 h | 1 to 3 days | 3 to 7 days | 7 to 11 days | 11 to 16 days |
|---|---|---|---|---|---|---|
| Temperature | All | 79.4 | 79.7 | 79.1 | 78.8 | 78.0 |
| Temperature | Trained on | 79.2 | 79.6 | 79.2 | 78.9 | 78.1 |
| Temperature | Left out | 80.1 | 80.0 | 78.9 | 78.3 | 77.6 |
| Wind speed | All | 80.0 | 80.1 | 78.8 | 78.9 | 79.4 |
| Wind speed | Trained on | 80.2 | 80.4 | 79.2 | 79.3 | 79.9 |
| Wind speed | Left out | 79.0 | 78.9 | 77.3 | 77.2 | 77.5 |
| Wind direction | All | 79.7 | 80.3 | 80.3 | 80.0 | 80.4 |
| Wind direction | Trained on | 79.8 | 80.3 | 80.2 | 79.8 | 80.1 |
| Wind direction | Left out | 79.7 | 80.2 | 80.7 | 80.6 | 81.5 |
| Precipitation | All | 80.1 | 80.3 | 80.0 | 80.2 | 80.3 |
| Precipitation | Trained on | 80.1 | 80.3 | 80.0 | 80.2 | 80.3 |
| Precipitation | Left out | 80.1 | 80.4 | 80.2 | 80.4 | 80.1 |

At stations left out, wind sits near the low end of that range past three days.

## What each stage adds

| Variable | Stage 2 minus 1 | Stage 3 minus 2 | Stage 4 minus 3 |
|---|---|---|---|
| Temperature, °F | -0.0533 [-0.0584, -0.0482] | -0.1213 [-0.1326, -0.1101] | -0.0005 [-0.0045, +0.0040] |
| Wind speed, mph | -0.0642 [-0.0672, -0.0610] | -0.0415 [-0.0440, -0.0388] | -0.0028 [-0.0039, -0.0017] |
| Wind direction, degrees | -0.7090 [-0.7410, -0.6785] | -0.6981 [-0.7216, -0.6749] | -0.0384 [-0.0443, -0.0322] |
| Chance of precipitation | -0.0011 [-0.0013, -0.0010] | -0.0025 [-0.0027, -0.0022] | none |
| Precipitation, 0.01 inch | none | -0.0084 [-0.0092, -0.0075] from 1 | none |

The stages were chosen on the development years, and I keep that choice. On the final years, stage 4 gained nothing that I
can measure for temperature, and 0.003 mph for wind. Neither is large enough to notice in a forecast.

## Places away from airports

The local layer adapts the airport model to other places. This table compares the forecast with and without it at
stations left out, up to three days ahead. The last column has the share of outcomes inside the central 80 percent
interval, in percent.

| Variable | Stations | Number | Without | With | Difference | Inside |
|---|---|---|---|---|---|---|
| Temperature, °F | Airports | 463 | 1.67 | 1.65 | -0.026 [-0.029, -0.023] | 85.3 |
| Temperature, °F | Mounted to a standard | 807 | 2.25 | 2.14 | -0.104 [-0.117, -0.090] | 78.6 |
| Temperature, °F | City air monitors | 188 | 1.91 | 1.82 | -0.082 [-0.094, -0.072] | 83.6 |
| Temperature, °F | Other networks | 2,945 | 2.06 | 1.95 | -0.113 [-0.120, -0.106] | 81.9 |
| Wind speed, mph | Airports | 462 | 1.69 | 1.69 | 0.001 [-0.003, 0.005] | 83.4 |
| Wind speed, mph | Mounted to a standard | 791 | 2.12 | 1.90 | -0.226 [-0.239, -0.213] | 76.8 |
| Wind speed, mph | City air monitors | 158 | 1.79 | 1.54 | -0.251 [-0.270, -0.234] | 80.6 |
| Wind direction, degrees | Airports | 462 | 21.23 | 21.28 | 0.043 [0.032, 0.055] | 83.8 |
| Wind direction, degrees | Mounted to a standard | 791 | 31.27 | 30.71 | -0.567 [-0.597, -0.536] | 77.8 |
| Wind direction, degrees | City air monitors | 158 | 27.78 | 27.63 | -0.148 [-0.178, -0.118] | 79.2 |

A test in which a network's average difference is given to both forecasts asks more of the layer. It passes that one
too, by 0.02 to 0.05 mph and 0.04 to 0.09 °F at each kind of place away from airports. At airports, the layer changes
wind speed by no amount I can measure, and makes direction worse by 0.04 degrees.

## What HRRR adds in the first two days

HRRR joins for windows that start up to 45 hours after the GEFS run. This table compares the finished forecast without it
and with it, by hours after the start of that run. Stations away from airports were all left out of training.

| Variable | Stations | Without, 7 to 23 h | With | Difference | Without, 24 to 45 h | With | Difference |
|---|---|---|---|---|---|---|---|
| Temperature, °F | Airports left out | 1.587 | 1.445 | -0.141 [-0.149, -0.134] | 1.739 | 1.645 | -0.094 [-0.103, -0.085] |
| Temperature, °F | Airports trained on | 1.215 | 1.154 | -0.062 [-0.068, -0.056] | 1.423 | 1.373 | -0.050 [-0.056, -0.045] |
| Temperature, °F | Mounted to a standard | 2.080 | 1.850 | -0.230 [-0.251, -0.210] | 2.121 | 1.934 | -0.187 [-0.204, -0.171] |
| Temperature, °F | City air monitors | 1.846 | 1.672 | -0.173 [-0.201, -0.148] | 1.951 | 1.807 | -0.144 [-0.163, -0.123] |
| Temperature, °F | Other networks | 1.848 | 1.679 | -0.169 [-0.184, -0.155] | 1.904 | 1.780 | -0.124 [-0.134, -0.114] |
| Wind speed, mph | Airports left out | 1.661 | 1.543 | -0.118 [-0.125, -0.111] | 1.725 | 1.654 | -0.071 [-0.078, -0.063] |
| Wind speed, mph | Airports trained on | 1.273 | 1.206 | -0.068 [-0.072, -0.064] | 1.357 | 1.320 | -0.037 [-0.040, -0.033] |
| Wind speed, mph | Mounted to a standard | 1.905 | 1.715 | -0.191 [-0.199, -0.182] | 1.964 | 1.805 | -0.159 [-0.170, -0.150] |
| Wind speed, mph | City air monitors | 1.669 | 1.427 | -0.242 [-0.260, -0.224] | 1.700 | 1.503 | -0.198 [-0.215, -0.181] |
| Wind direction, degrees | Airports left out | 20.39 | 19.16 | -1.22 [-1.30, -1.15] | 21.40 | 20.82 | -0.59 [-0.67, -0.50] |
| Wind direction, degrees | Airports trained on | 15.54 | 15.23 | -0.32 [-0.35, -0.28] | 17.21 | 17.17 | -0.04 [-0.08, +0.01] |
| Wind direction, degrees | Mounted to a standard | 30.39 | 28.71 | -1.68 [-1.82, -1.55] | 30.35 | 29.39 | -0.96 [-1.05, -0.87] |
| Wind direction, degrees | City air monitors | 31.98 | 30.51 | -1.47 [-1.74, -1.23] | 32.14 | 31.29 | -0.85 [-1.03, -0.66] |
| Chance of precipitation | Airports left out | 0.136 | 0.129 | -0.007 [-0.008, -0.006] | 0.139 | 0.136 | -0.003 [-0.005, -0.002] |
| Chance of precipitation | Airports trained on | 0.137 | 0.130 | -0.007 [-0.007, -0.006] | 0.149 | 0.145 | -0.004 [-0.004, -0.003] |
| Precipitation, 0.01 inch | Airports left out | 0.557 | 0.535 | -0.022 [-0.027, -0.017] | 0.527 | 0.518 | -0.009 [-0.014, -0.005] |
| Precipitation, 0.01 inch | Airports trained on | 0.713 | 0.683 | -0.030 [-0.035, -0.025] | 0.759 | 0.745 | -0.013 [-0.017, -0.010] |

HRRR improves every row, and one gain can't be told from zero: direction on the second day at airports the model trained
on. The gains are about the size of those on the development years.

The next table has the percentage of outcomes inside the central 80 percent interval.

| Variable | Stations | Without, 7 to 23 h | With | Without, 24 to 45 h | With |
|---|---|---|---|---|---|
| Temperature | Airports left out | 79.5 | 76.2 | 79.4 | 76.1 |
| Temperature | Airports trained on | 79.2 | 78.9 | 79.5 | 79.1 |
| Temperature | Mounted to a standard | 76.0 | 75.3 | 76.6 | 76.0 |
| Temperature | City air monitors | 80.4 | 79.3 | 80.4 | 79.4 |
| Temperature | Other networks | 80.5 | 78.9 | 80.9 | 79.1 |
| Wind speed | Airports left out | 79.4 | 80.1 | 78.9 | 80.0 |
| Wind speed | Airports trained on | 80.3 | 79.6 | 80.3 | 79.9 |
| Wind speed | Mounted to a standard | 80.8 | 78.4 | 80.3 | 78.9 |
| Wind speed | City air monitors | 79.3 | 78.0 | 80.4 | 79.0 |
| Wind direction | Airports left out | 79.2 | 78.3 | 80.1 | 78.4 |
| Wind direction | Airports trained on | 79.8 | 79.2 | 80.2 | 79.0 |
| Wind direction | Mounted to a standard | 73.9 | 78.1 | 77.3 | 77.9 |
| Wind direction | City air monitors | 74.2 | 79.3 | 76.6 | 78.5 |

With HRRR, the temperature intervals hold 75 to 76 percent at airports left out and at stations mounted to a standard,
where I aimed for at least 77. The airports held 79 to 80 percent without it, and the mounted stations 76 to 77.

## The two readings

The first reading used the model as it stood before the three changes. The [choices](choices.md) describe them. This table
compares the two on the same forecasts, at all lead times and without HRRR, which the first model did not have.

| Variable | Stations | First reading | Second reading | Difference |
|---|---|---|---|---|
| Temperature, °F | Left out | 2.774 | 2.773 | -0.001 [-0.002, +0.000] |
| Temperature, °F | Trained on | 2.659 | 2.659 | +0.000 [-0.001, +0.002] |
| Wind speed, mph | Left out | 2.045 | 2.040 | -0.005 [-0.007, -0.003] |
| Wind speed, mph | Trained on | 1.797 | 1.788 | -0.009 [-0.011, -0.008] |
| Wind direction, degrees | Left out | 28.93 | 28.90 | -0.02 [-0.03, -0.02] |
| Wind direction, degrees | Trained on | 26.97 | 26.95 | -0.02 [-0.02, -0.01] |
| Chance of precipitation | Left out | 0.193 | 0.193 | -0.000 [-0.000, +0.000] |
| Chance of precipitation | Trained on | 0.194 | 0.194 | -0.000 [-0.000, -0.000] |
| Precipitation, 0.01 inch | Left out | 0.713 | 0.713 | +0.000 [-0.000, +0.000] |
| Precipitation, 0.01 inch | Trained on | 0.832 | 0.832 | -0.000 [-0.000, -0.000] |

The changes gained a little on wind, and nothing on temperature. On the development years they had gained 0.02 °F, most of
it in the first of those years, when the model had the least to learn from.

## Forecasts from past dates

A forecast from a past date uses a model taught on other years, as the [guide to the model](model.md) explains. Each of
these models was scored on years it did not learn from. This table joins the three that serve July 2008 to June 2011,
July 2014 to June 2017, and July 2020 to June 2021, at stations left out. They come from other years and other runs than
the tables before this one, so compare them only within the table.

| Variable | Climate | Raw GEFS | Stage 1 | Model | Inside 80% |
|---|---|---|---|---|---|
| Temperature, °F | 5.05 | 3.91 | 3.33 | 3.04 | 79.6 |
| Wind speed, mph | 2.69 | 2.69 | 2.24 | 2.14 | 77.6 |
| Wind direction, degrees | 42.4 | 35.0 | 31.0 | 30.3 | 80.3 |
| Chance of precipitation | 0.287 | 0.380 | 0.230 | 0.224 | |
| Precipitation, 0.01 inch | 0.913 | 1.078 | 0.832 | 0.819 | 80.1 |

For issue times before 2000, and from January to September 23, 2020, the model starts from NOAA's older reforecast. I
scored it on the runs of 2020, at stations it trained on.

| Variable | Climate | Raw reforecast | Stage 1 | Model |
|---|---|---|---|---|
| Temperature, °F | 4.56 | 4.18 | 3.31 | 2.85 |
| Wind speed, mph | 2.37 | 2.87 | 2.11 | 1.89 |
| Wind direction, degrees | 41.0 | 36.2 | 31.5 | 29.5 |
| Chance of precipitation | 0.281 | 0.476 | 0.236 | 0.232 |
| Precipitation, 0.01 inch | 1.067 | 1.343 | 0.997 | 0.984 |

## The weather now

These are the errors of `current` at stations left out, beside those of the nearest airport's newest report as it stands.
The test takes 320 hours in July 2022 to June 2024 and uses only the forecasts and reports that were out at each. A
station was left out together with the airports around it, so the nearest report often came from far away. The first rows
of each group cover the airports that had another within 50 km. Direction is scored at 10 mph or more.

| What | Stations | Number | Mean distance, km | Nearest report | `current` | Difference |
|---|---|---|---|---|---|---|
| Temperature, °F | Airports within 50 km of another | 50 | 39 | 2.53 | 1.57 | -0.96 [-1.01, -0.91] |
| Temperature, °F | Airports | 462 | 108 | 4.98 | 1.96 | -3.03 [-3.09, -2.96] |
| Temperature, °F | Mounted to a standard | 71 | 120 | 8.54 | 2.64 | -5.90 [-6.08, -5.75] |
| Temperature, °F | City air monitors | 23 | 123 | 5.77 | 1.99 | -3.78 [-3.98, -3.56] |
| Temperature, °F | Other networks | 278 | 113 | 6.03 | 2.42 | -3.61 [-3.68, -3.54] |
| Open wind speed, mph | Airports within 50 km of another | 50 | 39 | 2.90 | 2.29 | -0.61 [-0.66, -0.57] |
| Open wind speed, mph | Airports | 460 | 108 | 3.99 | 2.69 | -1.31 [-1.35, -1.26] |
| Wind speed, mph | Mounted to a standard | 69 | 121 | 4.79 | 2.45 | -2.34 [-2.42, -2.26] |
| Wind speed, mph | City air monitors | 22 | 140 | 3.57 | 1.84 | -1.73 [-1.81, -1.64] |
| Open wind direction, degrees | Airports within 50 km of another | 50 | 39 | 22.2 | 14.3 | -7.9 [-8.8, -7.1] |
| Open wind direction, degrees | Airports | 460 | 109 | 34.2 | 15.7 | -18.4 [-19.2, -17.7] |
| Wind direction, degrees | Mounted to a standard | 61 | 125 | 53.2 | 21.0 | -32.2 [-34.3, -30.1] |
| Wind direction, degrees | City air monitors | 20 | 132 | 39.7 | 12.5 | -27.2 [-33.5, -22.3] |

The age of the reports matters much more to the nearest report than to `current`. This table has the misses at the
airports within 50 km of another, when nothing newer than a given age could be used. Most airports report once an hour, so the
report used was older than that on average.

| No report newer than | Mean age of the report | Temperature, °F: nearest | `current` | Open wind, mph: nearest | `current` | Direction, degrees: nearest | `current` |
|---|---|---|---|---|---|---|---|
| 5 minutes | 30 minutes | 2.53 | 1.57 | 2.90 | 2.29 | 22.2 | 14.3 |
| 30 minutes | 49 minutes | 2.72 | 1.60 | 2.92 | 2.30 | 22.9 | 14.5 |
| 60 minutes | 75 minutes | 3.14 | 1.64 | 3.02 | 2.31 | 23.8 | 14.4 |
| 120 minutes | 135 minutes | 4.25 | 1.75 | 3.26 | 2.36 | 26.1 | 14.7 |

The rule for `falling` was fitted on hours from July 2021 to June 2023. This table tests it on 160 hours in July 2023 to June
2024, against 506,012 reports of airports that can sense rain and snow. Each airport was judged from the reports of
others. Something was falling in 6.3 percent of the reports.

| Source | Caught | False alarms, of those raised | Wrong in 100 reports |
|---|---|---|---|
| Nearest airport's report | 58% | 44% | 5.5 |
| Radar alone | 69% | 27% | 3.6 |
| `current` | 73% | 27% | 3.4 |

When something fell, `current` told rain from snow in 96 percent of the reports.

HRRR takes in airports' reports as it starts, which might flatter the scores at airports. City air monitors are the fairer
test.

## Past weather

These are the errors of `history` at stations left out, in July 2021 to June 2024: the mean absolute gap from the
station's reading, hour by hour. The [guide to the model](model.md) says which source serves which year. A station on an
airfield measures the open wind.

| What | Source | Stations | Number | As published | Corrected | Difference |
|---|---|---|---|---|---|---|
| Temperature, °F | AORC | Airports | 462 | 1.26 | 1.23 | -0.02 [-0.02, -0.02] |
| Temperature, °F | AORC | Mounted to a standard | 808 | 1.80 | 1.73 | -0.07 [-0.08, -0.05] |
| Temperature, °F | AORC | City air monitors | 209 | 1.83 | 1.71 | -0.12 [-0.14, -0.11] |
| Temperature, °F | AORC | Other networks | 2,896 | 1.56 | 1.50 | -0.06 [-0.08, -0.05] |
| Temperature, °F | ERA5 | Airports | 464 | 2.83 | 2.35 | -0.47 [-0.49, -0.45] |
| Temperature, °F | ERA5 | Mounted to a standard | 808 | 4.08 | 3.22 | -0.87 [-0.90, -0.83] |
| Temperature, °F | ERA5 | City air monitors | 209 | 3.08 | 2.53 | -0.55 [-0.57, -0.52] |
| Temperature, °F | ERA5 | Other networks | 2,900 | 3.45 | 2.75 | -0.71 [-0.74, -0.67] |
| Temperature, °F | GEFS, first hours | Airports | 464 | 3.51 | 2.40 | -1.11 [-1.15, -1.06] |
| Temperature, °F | GEFS, first hours | Mounted to a standard | 808 | 3.91 | 3.12 | -0.78 [-0.83, -0.74] |
| Temperature, °F | GEFS, first hours | City air monitors | 209 | 3.45 | 2.52 | -0.93 [-0.98, -0.89] |
| Temperature, °F | GEFS, first hours | Other networks | 2,900 | 3.66 | 2.74 | -0.92 [-0.96, -0.88] |
| Wind speed, mph | AORC | Airports | 460 | 1.70 | 1.71 | 0.01 [0.00, 0.01] |
| Wind speed, mph | AORC | Mounted to a standard | 791 | 2.46 | 2.12 | -0.34 [-0.36, -0.33] |
| Wind speed, mph | AORC | City air monitors | 174 | 2.37 | 1.89 | -0.48 [-0.50, -0.46] |
| Wind speed, mph | ERA5 | Mounted to a standard | 791 | 3.21 | 2.64 | -0.57 [-0.59, -0.56] |
| Wind speed, mph | ERA5 | City air monitors | 174 | 2.66 | 2.08 | -0.58 [-0.60, -0.55] |
| Wind speed, mph | GEFS, first hours | Mounted to a standard | 791 | 3.39 | 2.59 | -0.80 [-0.83, -0.78] |
| Wind speed, mph | GEFS, first hours | City air monitors | 174 | 2.98 | 2.05 | -0.94 [-0.97, -0.90] |
| Open wind speed, mph | ERA5 | Airports | 462 | 3.27 | 2.91 | -0.36 [-0.37, -0.34] |
| Open wind speed, mph | GEFS, first hours | Airports | 462 | 3.18 | 2.87 | -0.31 [-0.32, -0.30] |
| Open wind gust, mph | ERA5 | Airports | 181 | 4.66 | 3.46 | -1.20 [-1.30, -1.10] |
| Open wind gust, mph | GEFS, first hours | Airports | 181 | 4.81 | 3.59 | -1.22 [-1.33, -1.12] |

A gust here is the highest wind of the 10 minutes before the airport's report. NOAA publishes the peak wind of every
minute at these airports, so the test covers 39,052 hours, whether or not a gust was reported. They come from 12 months,
one in each season of the three years. The estimate that stands in for an unreported gust was learned in the same months,
at other airports.

Direction at a place is the source's own. The table has its mean error in degrees, in hours when the station's wind blew
at 10 mph or more.

| What | Source | Airports | Mounted to a standard | City air monitors |
|---|---|---|---|---|
| Wind direction | AORC | 12.3 | 21.5 | 13.9 |
| Wind direction | ERA5 | 18.6 | 25.4 | 18.8 |
| Wind direction | GEFS, first hours | 19.0 | 24.8 | 19.0 |
| Open wind direction | ERA5 | 18.6 | not measured | not measured |
| Open wind direction | GEFS, first hours | 18.7 | not measured | not measured |

With `hrrr=True`, HRRR joins the other sources from August 2014 on. The next table compares that with the default at the
same stations and hours. Each period has its own mix of sources, and every mix was scored in July 2021 to June 2024. The
rows for direction cover winds of 10 mph or more.

| What | Mix for | Stations | Default | With HRRR | Difference |
|---|---|---|---|---|---|
| Open wind speed, mph | All years | Airports | 2.91 | 2.70 | -0.21 [-0.22, -0.21] |
| Open wind gust, mph | All years | Airports | 3.46 | 3.19 | -0.27 [-0.31, -0.22] |
| Open wind direction, degrees | All years | Airports | 18.6 | 15.5 | -3.2 [-3.4, -2.9] |
| Temperature, °F | Through 2015 | Mounted to a standard | 3.22 | 2.65 | -0.57 [-0.61, -0.54] |
| Temperature, °F | Through 2015 | City air monitors | 2.54 | 2.02 | -0.52 [-0.54, -0.50] |
| Wind speed, mph | Through 2017 | Mounted to a standard | 2.64 | 2.46 | -0.18 [-0.19, -0.18] |
| Wind speed, mph | Through 2017 | City air monitors | 2.08 | 1.92 | -0.16 [-0.17, -0.15] |
| Wind speed, mph | From 2018 | Mounted to a standard | 2.12 | 2.14 | 0.03 [0.02, 0.03] |
| Wind speed, mph | From 2018 | City air monitors | 1.89 | 1.77 | -0.12 [-0.13, -0.12] |
| Wind direction, degrees | Through 2017 | Mounted to a standard | 25.4 | 21.3 | -4.0 [-4.3, -3.8] |
| Wind direction, degrees | Through 2017 | City air monitors | 18.8 | 13.6 | -5.2 [-5.8, -4.7] |
| Wind direction, degrees | From 2018 | Mounted to a standard | 21.5 | 20.7 | -0.8 [-0.9, -0.7] |
| Wind direction, degrees | From 2018 | City air monitors | 13.9 | 12.9 | -1.0 [-1.1, -0.9] |

HRRR has improved since 2014, so its earlier years gain less. At airports left out, the open wind's miss falls by 0.08 to
0.14 mph in 2014 to 2019, and its direction by 1.2 to 2.2 degrees.

Three things make these errors look different from what your place will have:

- AORC takes in airports' readings, so its error at airports is flattered. City air monitors are the fairer test.
- Strong gusts come out too low. In hours when the true gust was 25 mph or more, ERA5's corrected one was 6.8 mph lower
  on average.
- Part of every error is the station's own: where its instrument stands, how it is kept, and the minutes it averages.

## What limits this test

- While I looked for revisions of NBM, I printed NBM's own errors through December 2024, which covers the first half of
  the first final year. The [choices](choices.md) say what I did with them. I had read no score of this model from
  either final year.
- Stations report mostly from airports, cities, and roads. High mountains and open water have few, so the errors there
  are the least certain.
- These years were read twice. No number from the first reading entered into a choice, but only the first reading was made
  by someone who had never seen a score from them. The two agree to within 0.01 °F and 0.01 mph.
- The final years are two. The gain over NBM was larger in them than in the development years (0.17 against 0.13 °F at
  stations left out), and I don't know which is the better guide to the next year.
