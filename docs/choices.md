# Choices made before the final test years were read

I chose every setting on three development years and wrote the choices here before reading a score from the two final
years. A test year runs from July through June, and each one is forecast by a model trained only on what came before
it.

| Test years | Use |
|---|---|
| July 2021 to June 2024 | Development: every choice in this file |
| July 2024 to June 2026 | Final: read once after these choices were committed, and once more after the changes near the end of this file |

About 20 percent of the stations, in whole clusters, are left out of training. They are called unseen here.

## Stages

The rule comes from the specification: a stage that does not beat the one before it on out-of-sample score is removed.
The table has the change in score that each stage brings, with a 95 percent interval from resampling the weeks of the
forecast runs. The score is the continuous ranked probability score (CRPS) for temperature and wind and log loss for
precipitation. Lower is better, so a negative change is a gain.

| Variable | Stage 2, place | Stage 3, trees | Stage 4, shape | Kept |
|---|---|---|---|---|
| Temperature, °F | -0.045 [-0.048, -0.043] | -0.068 [-0.074, -0.063] | -0.001 [-0.004, +0.001] | all four |
| Wind speed, mph | -0.058 [-0.063, -0.054] | -0.045 [-0.049, -0.041] | -0.008 [-0.009, -0.007] | all four |
| Precipitation | -0.0003 [-0.0005, -0.0000] | -0.0005 [-0.0006, -0.0004] | none exists | first three |

Two of these are weak. Stage 4 does not change the temperature score by an amount I can resolve. For precipitation,
stages 2 and 3 together gain 0.0008, where the gain over calibrated NBM is 0.010, and both made the 2021 test
year slightly worse.

## Wind direction

Direction was chosen after the other three variables, on the same development years and by the same rule, and before I
read its score from a final test year. Its score is the CRPS measured around the circle, in degrees.

| Stations | Stage 2, place | Stage 3, trees | Stage 4, spread | Kept |
|---|---|---|---|---|
| Left out | -0.12 [-0.14, -0.10] | -0.35 [-0.37, -0.33] | -0.07 [-0.08, -0.06] | all four |
| Trained on | -0.62 [-0.66, -0.59] | -0.42 [-0.45, -0.40] | -0.08 [-0.09, -0.07] | all four |

- The model beats calibrated NBM at unseen stations in all four lead bands NBM reaches, by 1.9 to 2.2 degrees, so no
  band falls back to NBM. A station's own NBM bulletin beats the model there in the first day, by 0.40 [0.34, 0.46].
- The bend that the ground gives the wind, taken from NOAA's 2.5 km analysis, is an input. It lowers the score at unseen
  stations by 0.59 [0.57, 0.62]. NBM's wind is carried between stations without it, because the bend moved the carried
  wind further from what the hidden stations' bulletins said (1.62 mph against 1.57).
- The local layer is kept. At unseen stations it changes the score by -0.87 [-0.92, -0.82] at stations mounted to a
  standard and by -0.13 [-0.16, -0.11] at city air monitors. At airports it costs 0.05 [0.04, 0.06].
- At places away from airports the central 80 percent interval holds 78 to 80 percent of directions with the layer, and
  67 to 76 percent without it.

## Precipitation amount

The chance of precipitation and its amount are fitted together, and the amount is scored as the CRPS of the total in
inches. NBM's bulletins have no amount in a form I could use, so the comparison is with raw GEFS, stage 1, and the
climate. The trees of stage 3 are kept. The table is for stations left out, in hundredths of an inch.

| Forecast | CRPS | Model minus this one |
|---|---|---|
| Model, stage 3 | 0.755 | |
| Stage 1 | 0.760 | -0.005 [-0.006, -0.004] |
| Climate | 0.852 | -0.097 [-0.107, -0.087] |
| Raw GEFS | 0.902 | -0.147 [-0.155, -0.139] |

The central 80 percent interval holds 80 percent of totals in every lead band.

## Models for forecasts from past dates

A model that serves issue times before July 2021 has no NBM to learn from, so its stages are chosen on its own scores,
one choice for all such models. Temperature and precipitation keep three stages, and wind speed and direction keep
four. Each model is scored on years it did not learn from, at the stations it was trained on. The table has the
range over the seven models that serve July 1999 to June 2021.

| Variable | Raw GEFS | Stage 1 | Model |
|---|---|---|---|
| Temperature, °F | 3.80 to 3.90 | 3.27 to 3.51 | 2.86 to 3.06 |
| Wind speed, mph | 2.66 to 2.85 | 2.07 to 2.17 | 1.85 to 1.95 |
| Wind direction, degrees | 31.3 to 34.7 | 29.5 to 30.3 | 28.0 to 29.0 |
| Chance of precipitation, log loss | 0.39 to 0.42 | 0.21 to 0.23 | 0.21 to 0.23 |

Issue times before 2000, and those from January to September 23, 2020, start from NOAA's older reforecast, whose model
dates from 2012. A model of their own was taught on that reforecast's runs from 2000 to 2019. On the runs of 2020 it
scores 2.85 °F and 1.89 mph, against 4.18 and 2.87 for the runs as published.

## Past weather

I chose the sources of past weather by their error at airports left out, year by year. The numbers are mean absolute
errors after correction.

| Source | 2000 to 2015 | 2016 to 2017 | 2018 to 2019 | 2020 to 2023 |
|---|---|---|---|---|
| AORC, temperature, °F | 2.81 | 1.44 | 1.30 | 1.26 |
| ERA5, temperature, °F | 2.51 | 2.43 | 2.45 | 2.48 |
| AORC, wind speed, mph | 3.12 | 3.14 | 2.14 | 1.69 |
| ERA5, wind speed, mph | 2.88 | 2.91 | 2.88 | 2.89 |

AORC therefore serves temperature from 2016 and the wind at the place from 2018, and ERA5 serves the years before. I
accepted two losses to keep each record simple. A mix of both sources would have cut the temperature error before 2016
from 2.51 to 2.33 °F. Correcting AORC's wind to the airports, too, would have cut its error in 2018 and 2019 from 2.34
to 2.14 mph.

- The open wind comes from ERA5 in every year. AORC's cells hold their own trees and buildings, and its change of
  source in 2018 would look like a change in the wind.
- AORC takes in airports' readings, so its error at an airport left out of my training is flattered. City air monitors
  are the fairer test, because as far as I can tell AORC does not take them in.
- The gust comes from ERA5's own gust, corrected in the same way. Airports report a gust in only 15 percent of hours. My
  first version counted the other hours as the mean wind, and against the true peaks it missed by 4.4 mph and leaned 3.5
  mph low. NOAA's one-minute file shows that the gust in those hours passes the mean wind by 3 to 7 mph. An estimate
  learned from it now fills them, and the miss is 3.5 mph.
- Sixteen airports correct each hour: the nearest that reported in it, among the 64 nearest. With eight, the error was
  within 0.4 percent of that.
- Direction at the place is the source's own. Neither the airports of the hour nor a layer like the one for speed brought
  it closer to the readings at stations left out. In winds of 10 mph or more, that layer made ERA5's direction worse by
  0.5 to 0.7 degrees.

HRRR is an option because of its size: 50 GB for a year, against 1.5 GB for the other sources. I chose how to use it at
stations left out, in July 2021 to June 2024, and checked the choice in each year from 2014.

- It is read one hour ahead. HRRR's own analysis has taken in airports' readings, which flatters it at an airport. The
  forecast an hour later has let go of most of that.
- Its share is 65 percent beside ERA5. The error is flat around that point: at airports the open wind misses by 2.71 mph
  with a share of 50 percent, 2.70 with 65, and 2.71 with 80.
- Its wind is brought to ERA5's level in each cell, for each version of HRRR. As published, its second version slowed the
  mean wind at the typical city monitor by about 10 percent, measured against ERA5, and its third put that back. At one
  monitor in ten the first of those changes passed 18 percent. Bringing the level to ERA5's costs 0.05 to 0.08 mph at
  airports, because HRRR's own level holds some true differences between places. With a scale fitted for each station, the
  wind before that step and the wind after it tie.
- AORC keeps the larger share of the wind at the place from 2018, and all of the temperature from 2016.
- AORC stays out of the open wind for the reason above. It would have improved the direction at city monitors by another
  degree.

## Where NBM is used instead

`predict` can fall back to a calibrated National Blend of Models (NBM), NOAA's own blend, in lead bands where the model
does not beat it. No band needs that. At unseen stations the model beats calibrated NBM, carried there from its
neighbors, in all four lead bands that NBM reaches, for all three variables. A station's own NBM bulletin is a harder
benchmark. It beats the model at unseen stations in the first three days, by 0.14 to 0.18 °F and 0.13 to 0.15 mph,
because NBM has that station's history and the model does not.

## Local layer

Kept for temperature and wind. The rule is that it must beat the airport model at unseen stations away from airports,
even after both are told the average difference of each station's network. Over the three development years it does,
by 0.103 °F [0.095, 0.110] and 0.070 mph [0.067, 0.073].

A caller gets the layer without any network's average. The table compares that forecast with the airport model's at
unseen stations, up to three days ahead.

| Stations | Temperature, °F | Wind speed, mph |
|---|---|---|
| Mounted to a standard | -0.133 [-0.150, -0.116] | -0.282 [-0.294, -0.269] |
| City air monitors | -0.075 [-0.084, -0.066] | -0.250 [-0.266, -0.235] |
| Other networks | -0.113 [-0.121, -0.106] | not used for wind |
| Airports | -0.023 [-0.026, -0.020] | -0.005 [-0.008, -0.001] |

Its intervals run wide in places. At airports and city monitors, the central 80 percent interval holds 84 to 85 percent
of temperatures.

Refitting the layer around a caller's points changed nothing on six unlike sets in the 2021 and 2022 test years:
mountain, coast, city, plains, one county, and the whole country. I kept the step, because it cannot change a forecast
unless it gains by 1.64 standard errors at places left out, and because it is how a caller's features enter.

## Other settings

- NBM's wind is corrected for revisions by its contrast with the Global Ensemble Forecast System (GEFS) in the same
  run. Correcting it from verified forecasts scored worse and would need a live history.
- A model's recent errors at each station are not used, because a live forecast cannot supply them. Leaving them out
  raises the temperature score by 0.02 °F in the 2021 test year and by 0.002 °F or less in the other two.
- Trees learn at a rate of 0.06. I tried 0.15 on wind in the 2021 and 2022 test years. It trains faster, but in the
  2022 test year it was worse at unseen stations by 0.008 mph.
- A calm wind report counts as a range from 0 to 2.9 mph.

## Changes made after the first reading of the final years

I read the final test years once, and then changed three things. Each change came from the development years alone, and no
number from the final years entered into it. I committed this section before scoring the changed model on the final
years. Those scores are a second reading of the same years, and the [results](results.md) give both.

1. The correction for revisions of NBM is made apart for four times of day and four spans of lead time, with a slope from
   west to east. After the revision of January 2023, one number for the whole country and day had left NBM's wind about
   0.6 mph too low by day and 0.3 mph too high by night, over the first two days. The wind score at stations left out
   fell from 2.072 to 2.069 mph in the second development year and from 2.024 to 2.011 mph in the third.
2. The number of trees is the one with the lowest error over all 900 rounds. The old rule stopped at the first 40 rounds
   without a gain. After one year of training the error is nearly flat, so that rule stopped early by chance. Waiting for
   100 rounds didn't cure it: in the first development year the same settings gave 18 trees in one run and 655 in another,
   and scores of 2.978 and 2.926 °F at stations left out. With the rule kept here, two runs gave 2.929 and 2.926 °F,
   against 2.968 °F before the change. It also took 0.02 degrees off the error in direction in the third year. Every other
   change is no larger than two runs of the same settings can differ by, which is about 0.006 °F for temperature.
3. HRRR joins the forecast for windows that start up to 45 hours after the GEFS run. The next section has its scores.

A limit of 2,500 trees in place of 900 lowered the wind score by 0.007 mph at stations trained on, and changed nothing
at stations left out (+0.0008 [-0.0000, +0.0016]). I kept 900, because most places have no station.

## HRRR in the first two days

HRRR took its present form in December 2020, so its part of the model learns from the 2021 test year on and was scored on
the 2022 and 2023 test years. The tables compare the forecast without it and with it, by hours after the start of the
GEFS run. Stations away from airports were all left out of training. Every difference is a gain, and every interval
excludes zero, so I kept it for all five.

| Variable | Stations | Without, 7 to 23 h | With | Difference | Without, 24 to 45 h | With | Difference |
|---|---|---|---|---|---|---|---|
| Temperature, °F | Airports left out | 1.626 | 1.486 | -0.140 [-0.147, -0.133] | 1.781 | 1.686 | -0.094 [-0.104, -0.084] |
| Temperature, °F | Airports trained on | 1.237 | 1.176 | -0.060 [-0.064, -0.057] | 1.451 | 1.397 | -0.054 [-0.059, -0.049] |
| Temperature, °F | Mounted to a standard | 2.033 | 1.808 | -0.225 [-0.245, -0.206] | 2.122 | 1.940 | -0.182 [-0.199, -0.167] |
| Temperature, °F | City air monitors | 1.731 | 1.581 | -0.150 [-0.172, -0.128] | 1.840 | 1.714 | -0.126 [-0.149, -0.101] |
| Temperature, °F | Other networks | 1.793 | 1.641 | -0.152 [-0.166, -0.140] | 1.893 | 1.774 | -0.119 [-0.133, -0.105] |
| Wind speed, mph | Airports left out | 1.663 | 1.540 | -0.124 [-0.132, -0.116] | 1.718 | 1.642 | -0.076 [-0.088, -0.066] |
| Wind speed, mph | Airports trained on | 1.304 | 1.218 | -0.086 [-0.095, -0.077] | 1.407 | 1.339 | -0.068 [-0.077, -0.059] |
| Wind speed, mph | Mounted to a standard | 1.947 | 1.772 | -0.175 [-0.187, -0.163] | 1.967 | 1.824 | -0.144 [-0.154, -0.134] |
| Wind speed, mph | City air monitors | 1.621 | 1.360 | -0.261 [-0.283, -0.239] | 1.608 | 1.379 | -0.229 [-0.247, -0.212] |
| Wind direction, degrees | Airports left out | 20.66 | 19.36 | -1.30 [-1.37, -1.22] | 22.02 | 21.30 | -0.72 [-0.80, -0.64] |
| Wind direction, degrees | Airports trained on | 15.85 | 15.51 | -0.34 [-0.37, -0.31] | 17.62 | 17.43 | -0.18 [-0.22, -0.14] |
| Wind direction, degrees | Mounted to a standard | 30.83 | 29.04 | -1.79 [-1.91, -1.67] | 31.32 | 30.24 | -1.08 [-1.17, -0.99] |
| Wind direction, degrees | City air monitors | 29.57 | 28.30 | -1.27 [-1.48, -1.07] | 30.73 | 29.87 | -0.86 [-1.01, -0.69] |
| Chance of precipitation | Airports left out | 0.148 | 0.140 | -0.009 [-0.010, -0.007] | 0.154 | 0.150 | -0.004 [-0.006, -0.003] |
| Chance of precipitation | Airports trained on | 0.147 | 0.138 | -0.009 [-0.010, -0.008] | 0.160 | 0.155 | -0.005 [-0.006, -0.005] |
| Precipitation, 0.01 inch | Airports left out | 0.605 | 0.580 | -0.025 [-0.030, -0.020] | 0.618 | 0.608 | -0.011 [-0.015, -0.006] |
| Precipitation, 0.01 inch | Airports trained on | 0.754 | 0.717 | -0.038 [-0.043, -0.033] | 0.810 | 0.791 | -0.018 [-0.022, -0.015] |

The next table has the percentage of outcomes inside the central 80 percent interval.

| Variable | Stations | Without, 7 to 23 h | With | Without, 24 to 45 h | With |
|---|---|---|---|---|---|
| Temperature | Airports left out | 81.8 | 78.6 | 80.8 | 77.7 |
| Temperature | Airports trained on | 79.4 | 78.2 | 78.8 | 78.6 |
| Temperature | Mounted to a standard | 78.3 | 79.0 | 77.6 | 78.1 |
| Temperature | City air monitors | 83.2 | 83.6 | 82.3 | 82.6 |
| Temperature | Other networks | 82.1 | 81.7 | 81.4 | 80.9 |
| Wind speed | Airports left out | 80.3 | 77.1 | 79.8 | 75.9 |
| Wind speed | Airports trained on | 78.8 | 79.2 | 78.7 | 79.0 |
| Wind speed | Mounted to a standard | 81.2 | 76.2 | 80.8 | 75.7 |
| Wind speed | City air monitors | 81.7 | 79.2 | 81.6 | 78.3 |
| Wind direction | Airports left out | 79.4 | 77.0 | 79.0 | 76.4 |
| Wind direction | Airports trained on | 79.0 | 77.2 | 78.3 | 77.1 |
| Wind direction | Mounted to a standard | 73.4 | 76.5 | 76.2 | 76.7 |
| Wind direction | City air monitors | 77.6 | 81.3 | 78.9 | 80.4 |

With HRRR, the intervals for wind speed and direction are too narrow at most stations left out. They hold about 76 to 77
percent, and at airports left out about 76 percent past the first day. I aimed for 77 to 83. The temperature intervals
were narrower still at first, at 74 to 75 percent at airports left out. I had set their width after each year's average
error was taken out, but a new year brings an error of its own. Leaving that error in raised them to about 78 percent
and lowered the score by 0.004 °F.

I also tried teaching HRRR's own forecast on other weeks as well as other stations, so that its weight in the mix came
from errors more like a new year's. That lowered the wind score away from airports by 0.007 to 0.008 mph in both test
years, and raised it by 0.002 mph at airports and 0.001 to 0.006 °F for temperature. I left it out.

## What I had already seen

While I looked for revisions of NBM, I printed NBM's own monthly errors through December 2024, which covers the first
half of the first final test year. Those errors showed me that its wind changed in January 2023 and May 2024, and I
wrote the correction because of them. Both changes fall inside the development years, and so do the runs that set the
correction's threshold. I had read no score of this model from a final test year.