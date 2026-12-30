# Train the model yourself

Most callers never need this page, because `train_weather_model` downloads a fit of the shared model. To change its
settings, its training years, or its stations, build the training store and fit the model again.

The jobs run on [Modal](https://modal.com), next to the archives in `us-east-1`. They read about 3 TB, mostly GEFS
fields, and write a store to a Modal volume named `weather-store`.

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

5. Turn the store into training cases:

   ```bash
   modal run --detach jobs/train.py::cases
   ```

## Score the stages

These commands train the model on the seasons before each one named, and score it there. A season is named by the year
it starts in July.

```bash
modal run --detach jobs/train.py::score --name dev --seasons 2021,2022,2023
modal run --detach jobs/train.py::local --name dev --seasons 2021,2022,2023
```

Make every choice on these seasons. Then score the final two once, under another name:

```bash
modal run --detach jobs/train.py::score --name final --seasons 2024,2025
modal run --detach jobs/train.py::local --name final --seasons 2024,2025
```

## Write the files callers download

This command makes the relief map, trains on every season, attaches the local layer, applies the choices from the
development seasons, and adds the scores from the final ones. It writes `atlas-1.npz` and `pooled-1.npz` to the
`release` folder of the volume.

```bash
modal run --detach jobs/train.py::release --development dev --final final
```

To use a store on your own disk, copy the volume and pass its folder:

```python
from weather import TrainConfig, train_weather_model

model = train_weather_model(locations, config=TrainConfig(store="/path/to/store"))
```

The first call with a new setting trains the shared model, which needs about 64 GB of memory. The fit is kept in the
`models` folder of the store and read back after that.
