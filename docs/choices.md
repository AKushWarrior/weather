# Choices made before the final test years were read

I chose every setting on three development years and wrote the choices here before reading a score from the two final
years. A test year runs from July through June, and each one is forecast by a model trained only on what came before
it.

| Test years | Use |
|---|---|
| July 2021 to June 2024 | Development: every choice in this file |
| July 2024 to June 2026 | Final: read once, after this file was committed |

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

## Where NBM is used instead

`predict` can fall back to a calibrated National Blend of Models (NBM), NOAA's own blend, in lead bands where the model
does not beat it. No band needs that. At unseen stations the model beats calibrated NBM, carried there from its neighbors, in all four lead bands
that NBM reaches, for all three variables. A station's own NBM bulletin is a harder benchmark. It beats the model at
unseen stations in the first three days, by 0.14 to 0.18 °F and 0.13 to 0.15 mph, because NBM has that station's
history and the model does not.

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

## What I had already seen

While I looked for revisions of NBM, I printed NBM's own monthly errors through December 2024, which covers the first
half of the first final test year. Those errors showed me that its wind changed in January 2023 and May 2024, and I wrote
the correction because of them. Both changes fall inside the development years, and so do the runs that set the
correction's threshold. I had read no score of this model from a final test year.
