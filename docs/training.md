# Train the model yourself

Most callers never need this page, because `train_weather_model` downloads a fit of the shared model. To change its
settings, its training years, or its stations, build the training store and fit the model again.

The jobs run on [Modal](https://modal.com), next to the archives in `us-east-1`. They read about 3 TB, mostly GEFS
fields, and write a store to a Modal volume named `weather-store`.

A test year runs from July through June and is named by the year it starts in, so 2021 stands for July 2021 to
June 2022.

## Build the store

A piece that exists is skipped, so you can run any of these commands again to fill what failed.

1. Choose the stations and describe the ground around them:

   ```bash
   modal run jobs/extract.py::prepare
   ```

2. Read the forecasts, the NBM bulletins, and the station observations:

   ```bash
   modal run --detach jobs/extract.py::extract
   ```

3. Read the stations away from airports and the analysis behind the relief map:

   ```bash
   modal run --detach jobs/extract.py::local
   ```

4. Choose which of those stations to learn from, and read GEFS there. Run it once for each source:

   ```bash
   modal run --detach jobs/extract.py::places --which places
   modal run --detach jobs/extract.py::places --which cities
   ```

5. Measure how the ground bends the wind:

   ```bash
   modal run --detach jobs/extract.py::bend
   ```

6. Turn the store into training cases, and then into the cases of wind direction:

   ```bash
   modal run --detach jobs/train.py::cases
   modal run --detach jobs/train.py::directions
   ```

7. Read the analyses of past weather at a sample of hours. The first two commands read AORC. The third compares the mean
   wind of each version of HRRR with ERA5's, cell by cell. The fourth reads ERA5, HRRR, and the first hours of GEFS runs
   at AORC's hours:

   ```bash
   modal run --detach jobs/extract.py::analysis
   modal run --detach jobs/extract.py::analysis --early
   modal run --detach jobs/extract.py::levels
   modal run --detach jobs/extract.py::guesses
   ```

8. Read what HRRR's runs say of the training cases of the first two days:

   ```bash
   modal run --detach jobs/extract.py::near
   ```

## Score the stages

These commands train the model on what came before each test year, and score it there.

```bash
modal run --detach jobs/train.py::score --name dev --seasons 2021,2022,2023 --variables t,wind,wet,direction
modal run --detach jobs/train.py::local --name dev --seasons 2021,2022,2023
modal run --detach jobs/train.py::local_directions --name dev --seasons 2021,2022,2023
```

Make every choice on these years. Then score the final two once, by running the same three commands with `--name final`
and `--seasons 2024,2025`.

HRRR's part in the first two days learns from forecasts of the models for all five test years, so it goes last. Run it
after step 3 of the next section, which writes the choice of stages. The first command gathers those forecasts and
scores nothing. The second scores the step on two development years, and on the final ones with `--score 2024,2025`:

```bash
modal run --detach jobs/train.py::near --development dev --final final --only cases
modal run --detach jobs/train.py::near --only score --score 2022,2023
```

This command scores the corrections of past weather on the same development years:

```bash
modal run --detach jobs/train.py::history --name history
```

These commands read the peak wind of every minute at airports, learn from it what a gust was when none was reported, and
score the corrected gusts. If the second prints other numbers than `weather.past` holds in `_UNREPORTED`, put them there
and fit the corrections again:

```bash
modal run --detach jobs/gusts.py::peaks
modal run jobs/gusts.py::fit
modal run jobs/gusts.py::score --name history
```

These commands collect what was known at a sample of hours and score the weather of the moment at stations left out:

```bash
modal run --detach jobs/current.py::read
modal run --detach jobs/current.py::score --name history
```

## Write the files callers download

1. Fit the corrections of past weather on every year:

   ```bash
   modal run --detach jobs/train.py::history --name history --whole
   ```

2. Fit the models that serve issue times before July 2021:

   ```bash
   modal run --detach jobs/train.py::editions --name editions
   ```

3. Make the relief map, train on every year, attach the local layer, apply the choices from the development years, and add
   the scores from the final ones:

   ```bash
   modal run --detach jobs/train.py::release --development dev --final final --history history
   ```

4. Fit the models that serve issue times since July 2021 again, with no airport left out:

   ```bash
   modal run --detach jobs/train.py::score --name every --seasons 2021,2022,2023,2024,2025 --variables t,wind,wet,direction --changes '{"unseen": 0.0}'
   modal run --detach jobs/train.py::local --name every --seasons 2021,2022,2023,2024,2025 --changes '{"unseen": 0.0}'
   modal run --detach jobs/train.py::local_directions --name every --seasons 2021,2022,2023,2024,2025 --changes '{"unseen": 0.0}'
   ```

5. Write the models for forecasts from past dates, which take their stages from step 3:

   ```bash
   modal run --detach jobs/train.py::pasts --development every --final every --editions editions
   ```

6. Fit HRRR's part for each test year from the second on, and for forecasts issued today:

   ```bash
   modal run --detach jobs/train.py::near --only fit
   ```

The files go to the `release` folder of the volume:

| File | Holds | Read by |
|---|---|---|
| `pooled-1.npz` | The shared model and its scores | `train_weather_model` |
| `atlas-1.npz` | The relief map | `train_weather_model` |
| `past-1984-1.npz` and 7 more, and `past-2021-2.npz` and 4 more | The models for past issue times | `forecast_historical` |
| `history-2.npz` | The corrections of past weather | `history`, `current` |
| `near-newest-1.npz`, and `near-2022-1.npz` and 3 more | What HRRR adds to the first two days | Forecasts issued now, and past ones since July 2022 |

To use a store on your own disk, copy the volume and pass its folder:

```python
from weather import TrainConfig, train_weather_model

model = train_weather_model(locations, config=TrainConfig(store="/path/to/store"))
```

The first call with a new setting trains the shared model, which needs about 64 GB of memory. The fit is kept in the
`models` folder of the store and read back after that. Put the other files in the same folder.
