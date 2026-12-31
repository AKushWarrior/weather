# weather

This Python library trains a weather model for the places you name. You give latitudes and longitudes in the lower 48
states, and features of those places if you have them. You get a model that does three things:

- It forecasts temperature, wind speed, wind direction, and precipitation, from about 6 hours to 15 days ahead. Each
  forecast is a full probability distribution. It can also forecast from a past date, as it would have looked then.
- It gives the weather at each place at this moment, from airports' newest reports, forecasts, and radar.
- It reconstructs past weather at each place by the hour, back to 1979.

The data is open, you need no account or key, and commercial use is free. Most of it comes from the National Oceanic and
Atmospheric Administration (NOAA).

I tested the model on two years after the ones it learned from, July 2024 to June 2026, at airports left out of its
training. These are its scores 1 to 3 days ahead, where lower is better. They read like an average miss in the units
shown.

| Variable | This model | Raw global model | Calibrated NBM |
|---|---|---|---|
| Temperature, °F | 1.78 | 2.98 | 1.94 |
| Wind speed, mph | 1.74 | 2.31 | 1.80 |
| Wind direction, degrees | 22.1 | 27.3 | 24.5 |
| Precipitation, 0.01 inch | 0.64 | 0.82 | no amount |

The global model is NOAA's ensemble forecast (GEFS), and NBM is NOAA's National Blend of Models, carried to the place
from the stations around it. Where NBM issues a bulletin for the very station you care about, that bulletin is better on
wind, by 0.16 mph at this range.

In about the first two days, NOAA's 3 km model (HRRR) improves on that. From 7 to 23 hours after the global model's run
starts, it takes the temperature score from 1.59 to 1.45 °F, the wind's from 1.66 to 1.54 mph, and the direction's from
20.4 to 19.2 degrees. The [results](docs/results.md) have every lead time, with intervals. I read those two years twice,
and the results say what changed in between.

## Install

The library needs Python 3.12 or later.

```bash
pip install https://github.com/AKushWarrior/weather/archive/refs/heads/main.zip
```

The first call downloads the shared model and a relief map of the country (97 MB together) to `~/.cache/weather`. To
keep them elsewhere, set the `WEATHER_CACHE` environment variable. Other parts come when you first use them: 17 MB for a
forecast of the next two days, 14 to 49 MB for a forecast from a past date, and 39 MB for
past weather and the weather now.

These files come from the [`store-2` release](https://github.com/AKushWarrior/weather/releases/tag/store-2). To build them
yourself, follow the [guide to training](docs/training.md).

## Forecast your places

This example trains a model for three places and forecasts the next two days, every three hours.

```python
from datetime import UTC, datetime, timedelta

from weather import train_weather_model

places = [(41.8790, -87.6360), (39.6433, -106.3781), (37.7750, -122.4190)]    # Chicago, Vail, San Francisco
model = train_weather_model(places)

start = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) + timedelta(hours=3)
forecast = model.forecast_current([start + timedelta(hours=h) for h in range(0, 48, 3)])

forecast.temperature.mean                   # °F, one row for each time and one column for each place
forecast.wind_speed.quantile([0.1, 0.9])    # mph
forecast.temperature.cdf(32)                # the chance of a temperature of at most 32 °F
forecast.wind_direction.mean                # where the wind comes from, in degrees clockwise from north
forecast.wind_direction.chance(225, 315)    # the chance that it comes from between southwest and northwest
forecast.precipitation.chance               # the chance of at least 0.01 inch
forecast.precipitation.mean                 # inches
forecast.to_frame()                         # all of it as one table
```

Each forecast is for the three hours that begin at the time you ask for: the average temperature and wind, and the total
precipitation. On my laptop, training took 6 seconds for six places and 24 seconds for a grid of 400. A forecast took 25
to 60 seconds in both cases, because it reads the newest run of NOAA's global model and the latest station readings.

A forecast also reads NOAA's 3 km model, the High-Resolution Rapid Refresh (HRRR), as far as it reaches. That is 45 hours
after the start of the global model's run, or about a day and a half after you ask. In this example, 12 of the 16 times
have it. It is the largest download: 430 MB here, beside 220 MB for everything else, and 30 seconds longer. To do
without it, pass `hrrr=False`. The `forecast_from` column of the table names the sources of each row.

## The weather now

`current` returns one row for each place: the temperature, both winds, and whether rain or snow is falling.

```python
model.current()
```

Airports report at least once an hour, and many report every 20 minutes. The call takes each airport's newest report and
measures how far it is from what two forecasts expected there at that minute. It then carries those differences to your
place, so a report from half an hour ago still counts for the change since. `falling` comes from NOAA's radars, which
publish a new picture every two minutes, and from the reports nearby.

I tested it in July 2022 to June 2024 at stations left out of its training, with an airport's report within 50 km:

| Miss at airports, on average | `current` | Nearest airport's report |
|---|---|---|
| Temperature | 1.6 °F | 2.5 °F |
| Wind speed | 2.3 mph | 2.9 mph |
| Wind direction, at 10 mph or more | 14 degrees | 22 degrees |

Farther from an airport the gap widens. At city air monitors whose nearest usable report was 120 km away, `current` missed
the temperature by 2.0 °F and the nearest report by 5.8.

The first call of the hour reads two forecasts and takes about 10 seconds. Later calls take about one. The columns that
end in `_time` say when the readings behind each value were taken.

A program that can't run Python can use `model.current_table(start, end)`. It returns, for each hour up to a day ahead,
what the forecasts expect at your places and at the airports around them, and the weight of each airport. The program then
needs only the airports' reports and the arithmetic that the method's docstring gives.

## Forecast from a past date

`forecast_historical` repeats a forecast from what was known at an earlier time.

```python
model.forecast_historical(datetime(2010, 9, 9, 17), [datetime(2010, 9, 12, 17)])
```

For an issue time from July 2005 on, it uses a version of the model that learned only from earlier years. NOAA's archive
begins too late to teach a version for the years before that, so those forecasts use weights that saw later years, and
`forecast.weights_saw_later` is then true. Runs go back to December 1984, with a few days missing.

For many combinations of place, issue time, and target time, pass a table to `forecast_batch`. It reads each run once
and returns your table with the forecasts beside it, row for row.

```python
model.forecast_batch({"location": [0, 2], "issue_time": [datetime(2010, 9, 9, 17), datetime(2023, 9, 7, 17)],
                      "target_time": [datetime(2010, 9, 12, 17), datetime(2023, 9, 10, 17)]})
```

## Past weather

`history` returns what happened, as closely as the archives can tell for a place with no station of its own.

```python
model.history(datetime(2010, 9, 12), datetime(2010, 9, 13))    # every hour, for every place
model.history_batch({"location": [0, 2], "time": [datetime(2010, 9, 12, 17), datetime(2023, 9, 10, 17)]}, gusts=True)
```

It starts from hourly analyses of the atmosphere and corrects them with airports' readings from the same hour and with
what your place's ground does to the weather. At a place within 1 km of a station, the station's own readings stand. I
checked it at city air monitors that it had not learned from:

| Miss, on average | Earlier years | Later years, through 2025 |
|---|---|---|
| Temperature | 2.5 °F through 2015 | 1.7 °F from 2016 |
| Wind speed | 2.1 mph through 2017 | 1.9 mph from 2018 |
| Wind direction, at 10 mph or more | 19 degrees through 2017 | 14 degrees from 2018 |

A finer analysis serves the later years. It is published once a year, so 2026 has the errors of the earlier ones. The
columns `temperature_from` and `wind_from` name the source of each hour. The open wind has one source in every year
apart from the last three months or so, and it suits a comparison across years.

With `gusts=True`, `open_wind_gust` is the highest wind over open ground in the 10 minutes before the hour's report, and
`uncorrected_wind_gust` is the gust as the source gives it. Gusts are read only when you ask for them, because their
files are large. A year takes about 1.5 GB of transfer however many places you have, and 16 GB more with gusts, so ask
for the hours you need.

With `hrrr=True`, hours from August 2014 on also draw on NOAA's 3 km forecast for the hour ahead. The wind gains most. At
the same city monitors, its direction misses by 14 degrees in place of 19 through 2017, and by 13 in place of 14 from
2018. The open wind's speed at airports misses by 2.7 mph in place of 2.9. Each hour you ask for takes about 6 MB, and a
full year about 50 GB.

## Two winds

Forecasts and past weather both have two winds, 10 m above the ground:

- `wind_speed` and `wind_direction` describe the wind at the place, as its own ground, trees, and buildings leave it.
- `open_wind_speed` and `open_wind_direction` describe the wind over open, level ground there, as an airport would
  measure it.

Use the first for what people at the place feel. Use the second as the input to a calculation that adds the
surroundings itself, or the shelter is counted twice.

## Describe your places

Coordinates already give the model height, slope, water, land cover, climate, and the stations nearby. Pass `features`
for what coordinates can't show. A feature can be a number, text, or true or false, and `None` marks a missing value.
Give codes that stand for categories as text, because whole numbers are read as amounts. The same category must appear
at several places, or the model has nothing to compare and leaves it out.

```python
features = {"setting": ["city", "mountain", "city"], "sensor_height_m": [10, 2, None], "on_a_roof": [True, False, False]}
model = train_weather_model(places, features)
```

A feature needs outcomes to learn from. For a trait of the site itself, such as a sensor's height, pass readings from
the site:

```python
observations = [
    (0, datetime(2026, 7, 1, 12), "temperature", 71.2),   # place, time in UTC, variable, value
    (0, datetime(2026, 7, 1, 12), "wind_speed", 4.0),
]
model = train_weather_model(places, features, observations=observations)
```

Each place and variable needs at least 24 hours with readings. Without any, a table of features learns only from
training stations within 5 km of your places. A feature you can compute anywhere learns from many more, so pass it as a
function of latitude and longitude. A feature that doesn't help gets zero weight, and the report says so. The
[guide to the model](docs/model.md) covers what each way can teach it.

## Check the model

`print(model.report)` shows how the model scored on years and stations it never saw, against NOAA's global model and its
National Blend of Models (NBM). It also lists the nearest stations to each place, whether the model was tuned to your
places, the effect of each feature, and how far past weather is from the readings at stations left out.

`model.save(path)` and `WeatherModel.load(path)` write and read one file that holds no code.

## Limits

- It covers the lower 48 states. It has no snow depth, and it gives gusts for the past only.
- Forecasts are tied to version 12 of NOAA's Global Ensemble Forecast System (GEFS). When NOAA replaces that version,
  they stop with an error until the model is trained again.
- NBM ends 11 days out. Past that, the model has only GEFS and the climate to work from.
- `wind_speed` assumes a place less open than an airfield. For a place as open as one, such as a pier or a bare field,
  use `open_wind_speed`.
- Refitting to your places rarely changes the forecast. A place gets its local forecast from its own ground and the
  stations around it.

## Data and credits

The forecasts and most of the readings come from NOAA:

- The Global Ensemble Forecast System (GEFS), version 12, its reforecast, and the older reforecast that began in 1984
- The National Blend of Models (NBM)
- The High-Resolution Rapid Refresh (HRRR)
- Hourly station readings from the Global Historical Climatology Network (GHCNh) and the National Weather Service API
- The UnRestricted Mesoscale Analysis (URMA) and the Analysis of Record for Calibration (AORC)
- The Meteorological Assimilation Data Ingest System (MADIS), which gathers other networks' stations
- Airports' newest reports from the Aviation Weather Center, and radar from the Multi-Radar/Multi-Sensor System (MRMS)

Past weather also uses ERA5, from the copy that the National Center for Atmospheric Research keeps. It contains modified
Copernicus Climate Change Service information. Neither the European Commission nor the European Centre for Medium-Range
Weather Forecasts is responsible for any use made of it here.

Terrain comes from the U.S. Geological Survey's 3D Elevation Program, and land cover from its National Land Cover
Database. Readings in cities and suburbs come from the U.S. Environmental Protection Agency's Air Quality System and
the state, local, and tribal agencies that report to it.

I thank those agencies and every network that shares its stations through MADIS. The networks ask that their readings
not be passed on without word to NOAA, so this package publishes what was learned from them and none of the readings.
None of these agencies endorses this library.

## More

- [How the model works](docs/model.md)
- [Results on years and stations it never saw](docs/results.md)
- [Choices made before the final test](docs/choices.md)
- [How to train it yourself](docs/training.md)

The code is under the [MIT license](LICENSE).
