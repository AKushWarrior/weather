# How the model works

The model corrects NOAA's own forecasts. It reads the Global Ensemble Forecast System (GEFS) and the National Blend of
Models (NBM), learns the errors they make at each kind of place, and returns a full distribution for each window. It
does not simulate the atmosphere.

One model covers the whole country and every lead time. A thin layer on top of it is fitted to your points when you
call `train_weather_model`.

## What is forecast

A window lasts three hours and can start at any hour. For each window the model gives the mean temperature, the mean
wind speed 10 m above the ground, and the probability that at least 0.01 inch of precipitation falls.

A GEFS run counts as available 7 hours after it starts, because that is about how long NOAA takes to publish it. A
window can start from 7 to 381 hours after the run does, which is about 1 hour to 15 days after you ask.

## The model every location shares

It learns from about 2,200 airport stations. Four stages build on each other:

1. The parent is a regression whose coefficients vary smoothly with lead time. It weighs a station's climate, GEFS, and
   NBM, and is fitted by the score the forecasts are judged on.
2. The place stage adds each station's lasting error and its latest reading. Both are carried to points between
   stations by kriging, which is a weighted average that favors stations nearby and at a similar height.
3. Gradient-boosted trees predict what is left from the state of the air and the ground.
4. The shape stage adjusts the distribution in each lead band so that its intervals cover what they claim.

Half of the training cases are read as if their station did not exist, with everything about it carried from its
neighbors. Your points are nearly always in that position.

NOAA revises NBM about once a year, and a revision can shift its wind by 2 to 4 mph overnight. The model compares NBM
with GEFS across all stations in each run. When the two stand further apart than weather makes them, the extra
difference is removed before the model reads NBM.

## The local layer

Airports are flat, open, and often at the edge of town. The local layer learns how other places differ from them. It
trains on about 12,000 stations in mountains, valleys, cities, and suburbs, and on the fine pattern of temperature and
wind in NOAA's 2.5 km analysis. For wind it has about 3,000 of those stations, because the rest do not mount the
instrument to a standard.

Each station's difference from the airport model is written on a few terms: the time of day, the season, and how calm
the air is. The layer predicts those terms from the ground around a point (height, slope, water, buildings, and trees)
and carries what is left from nearby stations.

A station's record mixes its place with its instrument. The layer separates them by comparing networks that stand on
the same kinds of ground. A difference that one network has and others lack is counted as that network's habit and
left out of your forecast. A difference that all networks share against airports is counted as the place's.

That last rule is a judgment, and it matters most for wind. I tested it by leaving out each network and predicting it
from the others. It helped at 8 of 11 networks and hurt at three: two of tide stations and one of farm masts, which all
stand in the open. At a site as open as an airfield, `open_wind_speed` is the better forecast.

A location within 1 km of a station takes that station's own record and gets no local layer, so its two winds are the
same.

The layer trains on the first three days of each forecast and is applied at every lead time.

## The fit to your points

`train_weather_model` refits the layer to the 1,500 training places nearest your points, in two ways:

- The effect of the ground can differ from the national one, as the effect of height does on a foggy coast.
- The features you give can carry effects of their own.

Each change is judged on small blocks of training places that were left out. It is kept only when its gain is more than
1.64 standard errors.

Expect the national layer to stand. I tried six unlike sets of points in two seasons, and no set's ground differed
enough to change it. What makes a forecast local is the layer reading your points' own ground and the stations around
them. The `tuning` table in the report has the error before and after for your set.

## What features can teach it

A feature needs outcomes to learn from, and there are three ways to supply them. Which one fits depends on what the
feature describes.

| You give | Learned from | Suits |
|---|---|---|
| A function of latitude and longitude | Up to 1,500 training places, where the function is read | Anything you can map |
| A table with one row for each location | Training places within 5 km of a location, at least 30 of them | Traits of the area, such as a land use |
| A table and `observations` | Your own readings | Traits of the site, such as a sensor's height |

A number is one term, and each level of a category is another. Every term is pulled toward zero, and the pull is chosen
at places left out. Features that do not help get zero weight, and the report says so.

Expect little from a feature that has no readings behind it, because the layer already knows the ground. As a test, I
hid height from the national layer and gave it back as a feature. It was found on mountain and coastal sets, and it cut
the layer's temperature error at coastal places it had not seen from 1.81 to 1.80 °F. A feature of pure noise got zero
weight in all six trials.
