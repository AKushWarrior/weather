# Results on years and stations the model never saw

I scored the model once on two final test years, July 2024 to June 2026, after every choice in the [choices made before
the final test](choices.md) was committed. It trained only on the years before each one, with a gap of 16 days. About a
fifth of the stations, in whole clusters, were left out of training altogether.

The model passes each test it was built for:

- It beats raw GEFS and its own first stage on temperature and wind in every lead band, at stations it trained on and at
  stations left out.
- It beats calibrated NBM in all four lead bands that NBM reaches, so no band falls back to NBM.
- Its central 80 percent intervals hold 78 to 80 percent of outcomes in every lead band.

Two results count against it. A station's own NBM bulletin forecasts that station's wind better than the model does when
the model has never seen the station, and its temperature better in the first three days. And the last stage of the wind
model, which helped on the development years, made the final years slightly worse.

## Terms

- GEFS is NOAA's Global Ensemble Forecast System, version 12. Raw GEFS is its forecast at the point, unchanged.
- NBM is NOAA's National Blend of Models. Calibrated NBM has its past errors taken out. At a station left out, it is the
  forecast carried from the bulletins of the stations around it.
- Stage 1 is a weighted mean of GEFS, NBM, and the climate, with no trees and no station history.
- The score is the continuous ranked probability score (CRPS), which reads like an average miss in the same units and
  also charges for being too sure or too vague. The chance of precipitation uses log loss. Lower is better in both.
- Brackets hold 95 percent intervals from resampling the 105 weeks in which the forecasts were issued.

## All lead times together

The table has the model's score minus each other forecast's, so a negative number is a gain. About 460 of the airports
were left out, and the test has 4.3 million forecasts of temperature.

| Variable | Stations | Minus raw GEFS | Minus stage 1 | Minus NBM |
|---|---|---|---|---|
| Temperature, °F | Left out | -0.873 [-0.909, -0.840] | -0.159 [-0.171, -0.147] | -0.174 [-0.185, -0.163] |
| Temperature, °F | Trained on | -0.864 [-0.898, -0.832] | -0.179 [-0.193, -0.166] | -0.196 [-0.208, -0.184] |
| Wind speed, mph | Left out | -0.537 [-0.554, -0.521] | -0.054 [-0.058, -0.051] | -0.060 [-0.064, -0.055] |
| Wind speed, mph | Trained on | -0.950 [-0.975, -0.925] | -0.116 [-0.120, -0.112] | -0.105 [-0.111, -0.100] |
| Wind direction, degrees | Left out | -3.69 [-3.81, -3.57] | -0.79 [-0.82, -0.75] | -2.31 [-2.38, -2.25] |
| Wind direction, degrees | Trained on | -4.40 [-4.53, -4.28] | -1.61 [-1.65, -1.57] | -2.33 [-2.40, -2.26] |
| Chance of precipitation | Left out | -0.090 [-0.096, -0.085] | -0.002 [-0.003, -0.002] | -0.012 [-0.013, -0.011] |
| Chance of precipitation | Trained on | -0.105 [-0.114, -0.097] | -0.004 [-0.004, -0.003] | -0.013 [-0.014, -0.012] |
| Precipitation, 0.01 inch | Left out | -0.150 [-0.160, -0.139] | -0.006 [-0.007, -0.005] | no amount |
| Precipitation, 0.01 inch | Trained on | -0.180 [-0.195, -0.164] | -0.009 [-0.010, -0.008] | no amount |

For temperature and wind, every interval against raw GEFS and stage 1 also excludes zero within each lead band. The
closest is wind at stations left out, 7 to 11 days ahead: -0.041 [-0.048, -0.035] mph against stage 1.

## By lead time, at stations left out

| Variable | Lead | Model | Raw GEFS | Stage 1 | Calibrated NBM | Model minus NBM |
|---|---|---|---|---|---|---|
| Temperature, °F | 7 to 23 h | 1.560 | 2.902 | 1.726 | 1.732 | -0.168 [-0.179, -0.158] |
| Temperature, °F | 1 to 3 days | 1.777 | 2.982 | 1.941 | 1.941 | -0.162 [-0.174, -0.150] |
| Temperature, °F | 3 to 7 days | 2.460 | 3.328 | 2.666 | 2.664 | -0.198 [-0.214, -0.181] |
| Temperature, °F | 7 to 11 days | 3.595 | 4.179 | 3.746 | 3.737 | -0.166 [-0.195, -0.140] |
| Temperature, °F | 11 to 16 days | 4.477 | 4.845 | 4.584 | | none |
| Wind speed, mph | 7 to 23 h | 1.651 | 2.239 | 1.715 | 1.721 | -0.071 [-0.078, -0.064] |
| Wind speed, mph | 1 to 3 days | 1.750 | 2.312 | 1.809 | 1.812 | -0.063 [-0.070, -0.056] |
| Wind speed, mph | 3 to 7 days | 2.045 | 2.545 | 2.109 | 2.106 | -0.061 [-0.068, -0.053] |
| Wind speed, mph | 7 to 11 days | 2.342 | 2.852 | 2.383 | 2.384 | -0.043 [-0.050, -0.036] |
| Wind speed, mph | 11 to 16 days | 2.437 | 2.961 | 2.480 | | none |
| Wind direction, degrees | 7 to 23 h | 20.42 | 26.19 | 21.68 | 22.71 | -2.286 [-2.364, -2.215] |
| Wind direction, degrees | 1 to 3 days | 22.11 | 27.28 | 23.30 | 24.55 | -2.431 [-2.516, -2.347] |
| Wind direction, degrees | 3 to 7 days | 27.82 | 31.60 | 28.69 | 30.16 | -2.333 [-2.418, -2.244] |
| Wind direction, degrees | 7 to 11 days | 35.52 | 37.82 | 35.91 | 37.58 | -2.193 [-2.347, -2.021] |
| Wind direction, degrees | 11 to 16 days | 38.77 | 40.18 | 38.99 | | none |
| Chance of precipitation | 7 to 23 h | 0.138 | 0.277 | 0.142 | 0.156 | -0.018 [-0.020, -0.017] |
| Chance of precipitation | 1 to 3 days | 0.154 | 0.262 | 0.158 | 0.167 | -0.013 [-0.014, -0.012] |
| Chance of precipitation | 3 to 7 days | 0.193 | 0.271 | 0.196 | 0.204 | -0.011 [-0.013, -0.010] |
| Chance of precipitation | 7 to 11 days | 0.231 | 0.298 | 0.231 | 0.237 | -0.007 [-0.009, -0.005] |
| Chance of precipitation | 11 to 16 days | 0.250 | 0.308 | 0.251 | | none |
| Precipitation, 0.01 inch | 7 to 23 h | 0.614 | 0.832 | 0.625 | | none |
| Precipitation, 0.01 inch | 1 to 3 days | 0.639 | 0.821 | 0.650 | | none |
| Precipitation, 0.01 inch | 3 to 7 days | 0.717 | 0.856 | 0.723 | | none |
| Precipitation, 0.01 inch | 7 to 11 days | 0.791 | 0.906 | 0.794 | | none |
| Precipitation, 0.01 inch | 11 to 16 days | 0.803 | 0.899 | 0.805 | | none |

NBM ends 11 days out, and its bulletins have no amount of precipitation in a form I could use. The model's gain over
stage 1 on the chance of precipitation can't be told from zero 7 to 11 days out.

## By lead time, at stations trained on

| Variable | Lead | Model | Raw GEFS | Stage 1 | Calibrated NBM | Model minus NBM |
|---|---|---|---|---|---|---|
| Temperature, °F | 7 to 23 h | 1.215 | 2.611 | 1.434 | 1.427 | -0.215 [-0.226, -0.203] |
| Temperature, °F | 1 to 3 days | 1.534 | 2.730 | 1.722 | 1.714 | -0.182 [-0.194, -0.169] |
| Temperature, °F | 3 to 7 days | 2.360 | 3.186 | 2.567 | 2.575 | -0.211 [-0.228, -0.195] |
| Temperature, °F | 7 to 11 days | 3.638 | 4.184 | 3.778 | 3.795 | -0.175 [-0.204, -0.145] |
| Temperature, °F | 11 to 16 days | 4.547 | 4.903 | 4.690 | | none |
| Wind speed, mph | 7 to 23 h | 1.294 | 2.353 | 1.443 | 1.423 | -0.129 [-0.136, -0.122] |
| Wind speed, mph | 1 to 3 days | 1.431 | 2.461 | 1.555 | 1.539 | -0.109 [-0.115, -0.102] |
| Wind speed, mph | 3 to 7 days | 1.807 | 2.710 | 1.938 | 1.918 | -0.111 [-0.120, -0.102] |
| Wind speed, mph | 7 to 11 days | 2.172 | 3.045 | 2.260 | 2.240 | -0.071 [-0.080, -0.062] |
| Wind speed, mph | 11 to 16 days | 2.280 | 3.165 | 2.365 | | none |
| Wind direction, degrees | 7 to 23 h | 15.57 | 22.28 | 17.96 | 17.65 | -2.108 [-2.172, -2.044] |
| Wind direction, degrees | 1 to 3 days | 18.20 | 23.99 | 20.56 | 20.87 | -2.707 [-2.779, -2.635] |
| Wind direction, degrees | 3 to 7 days | 25.85 | 30.24 | 27.68 | 28.46 | -2.661 [-2.764, -2.558] |
| Wind direction, degrees | 7 to 11 days | 35.82 | 38.70 | 36.77 | 37.49 | -1.817 [-2.026, -1.608] |
| Wind direction, degrees | 11 to 16 days | 39.42 | 41.65 | 39.93 | | none |
| Chance of precipitation | 7 to 23 h | 0.137 | 0.294 | 0.144 | 0.156 | -0.019 [-0.020, -0.017] |
| Chance of precipitation | 1 to 3 days | 0.155 | 0.279 | 0.161 | 0.170 | -0.014 [-0.016, -0.013] |
| Chance of precipitation | 3 to 7 days | 0.196 | 0.287 | 0.200 | 0.208 | -0.012 [-0.013, -0.010] |
| Chance of precipitation | 7 to 11 days | 0.233 | 0.315 | 0.235 | 0.239 | -0.006 [-0.008, -0.005] |
| Chance of precipitation | 11 to 16 days | 0.249 | 0.320 | 0.249 | | none |
| Precipitation, 0.01 inch | 7 to 23 h | 0.713 | 0.976 | 0.731 | | none |
| Precipitation, 0.01 inch | 1 to 3 days | 0.759 | 0.978 | 0.773 | | none |
| Precipitation, 0.01 inch | 3 to 7 days | 0.850 | 1.012 | 0.856 | | none |
| Precipitation, 0.01 inch | 7 to 11 days | 0.910 | 1.049 | 0.913 | | none |
| Precipitation, 0.01 inch | 11 to 16 days | 0.928 | 1.042 | 0.929 | | none |

## Against a station's own NBM bulletin

NBM knows the history of the stations it issues bulletins for. The model has none at a station left out, so this is a
harder test than the ones before it. The table has the model's score minus the bulletin's.

| Variable | 7 to 23 h | 1 to 3 days | 3 to 7 days | 7 to 11 days |
|---|---|---|---|---|
| Temperature, °F | +0.119 [+0.105, +0.134] | +0.075 [+0.061, +0.090] | -0.090 [-0.106, -0.074] | -0.100 [-0.129, -0.072] |
| Wind speed, mph | +0.167 [+0.155, +0.178] | +0.160 [+0.149, +0.171] | +0.097 [+0.088, +0.107] | +0.071 [+0.063, +0.080] |
| Wind direction, degrees | -0.180 [-0.281, -0.083] | -1.341 [-1.433, -1.254] | -2.113 [-2.212, -2.019] | -2.039 [-2.205, -1.856] |
| Chance of precipitation | -0.017 [-0.019, -0.016] | -0.012 [-0.014, -0.011] | -0.011 [-0.012, -0.009] | -0.007 [-0.009, -0.005] |

The bulletin is better on wind speed at every lead time, and on temperature in the first three days. The model is better
on direction, precipitation, and temperature past three days. At a station the model trained on, it beats the bulletin
on all four.

## Coverage

The table has the share of outcomes inside the central 80 percent interval. The target set beforehand was 77 to 83
percent.

| Variable | Stations | 7 to 23 h | 1 to 3 days | 3 to 7 days | 7 to 11 days | 11 to 16 days |
|---|---|---|---|---|---|---|
| Temperature | All | 79.5 | 79.8 | 79.2 | 78.9 | 78.0 |
| Temperature | Trained on | 79.3 | 79.7 | 79.3 | 79.0 | 78.1 |
| Temperature | Left out | 80.1 | 80.1 | 79.1 | 78.4 | 77.7 |
| Wind speed | All | 79.4 | 79.6 | 78.6 | 79.0 | 79.4 |
| Wind speed | Trained on | 79.6 | 80.0 | 79.0 | 79.5 | 79.8 |
| Wind speed | Left out | 78.7 | 78.4 | 77.1 | 77.2 | 77.6 |
| Wind direction | All | 79.7 | 80.3 | 80.2 | 80.0 | 80.4 |
| Wind direction | Trained on | 79.7 | 80.3 | 80.1 | 79.8 | 80.1 |
| Wind direction | Left out | 79.8 | 80.2 | 80.5 | 80.5 | 81.4 |
| Precipitation | All | 80.1 | 80.3 | 80.0 | 80.2 | 80.3 |
| Precipitation | Trained on | 80.1 | 80.3 | 80.0 | 80.2 | 80.3 |
| Precipitation | Left out | 80.1 | 80.4 | 80.3 | 80.4 | 80.1 |

At stations left out, wind sits near the low end of that range from 3 to 11 days out.

## What each stage adds

| Variable | Stage 2 minus 1 | Stage 3 minus 2 | Stage 4 minus 3 |
|---|---|---|---|
| Temperature, °F | -0.0534 [-0.0581, -0.0480] | -0.1213 [-0.1322, -0.1098] | -0.0004 [-0.0045, +0.0040] |
| Wind speed, mph | -0.0640 [-0.0669, -0.0609] | -0.0414 [-0.0442, -0.0388] | +0.0027 [+0.0015, +0.0039] |
| Wind direction, degrees | -0.7070 [-0.7375, -0.6754] | -0.6943 [-0.7182, -0.6704] | -0.0357 [-0.0420, -0.0299] |
| Chance of precipitation | -0.0011 [-0.0013, -0.0010] | -0.0024 [-0.0026, -0.0022] | none |
| Precipitation, 0.01 inch | none | -0.0082 [-0.0090, -0.0073] from 1 | none |

The stages were chosen on the development years, and I keep that choice. On the final years, stage 4 gained nothing for
temperature and cost wind 0.003 mph, against a gain of 0.008 mph on the development years. Neither difference is large
enough to notice in a forecast.

## Places away from airports

The local layer adapts the airport model to other places. This table compares the forecast with and without it at
stations left out, up to three days ahead. The last column has the share of outcomes inside the central 80 percent
interval, in percent.

| Variable | Stations | Number | Without | With | Difference | Inside |
|---|---|---|---|---|---|---|
| Temperature, °F | Airports | 463 | 1.67 | 1.65 | -0.027 [-0.030, -0.023] | 85.3 |
| Temperature, °F | Mounted to a standard | 807 | 2.24 | 2.15 | -0.095 [-0.108, -0.082] | 78.6 |
| Temperature, °F | City air monitors | 188 | 1.91 | 1.83 | -0.079 [-0.090, -0.069] | 83.5 |
| Temperature, °F | Other networks | 2,945 | 2.06 | 1.95 | -0.111 [-0.118, -0.104] | 81.8 |
| Wind speed, mph | Airports | 462 | 1.70 | 1.70 | 0.006 [0.002, 0.010] | 83.7 |
| Wind speed, mph | Mounted to a standard | 791 | 2.16 | 1.91 | -0.255 [-0.271, -0.240] | 76.8 |
| Wind speed, mph | City air monitors | 158 | 1.85 | 1.57 | -0.278 [-0.300, -0.259] | 80.2 |
| Wind direction, degrees | Airports | 462 | 21.28 | 21.32 | 0.042 [0.032, 0.053] | 83.9 |
| Wind direction, degrees | Mounted to a standard | 791 | 31.34 | 30.75 | -0.596 [-0.625, -0.566] | 77.8 |
| Wind direction, degrees | City air monitors | 158 | 27.80 | 27.65 | -0.142 [-0.172, -0.114] | 79.3 |

A test in which a network's average difference is given to both forecasts asks more of the layer. It passes that one
too, by 0.02 to 0.05 mph and 0.04 to 0.09 °F at each kind of place away from airports. At airports, the layer makes wind
worse by 0.006 mph.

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
- The final years are two. The gain over NBM was larger in them than in the development years (0.17 against 0.10 °F at
  stations left out), and I don't know which is the better guide to the next year.
