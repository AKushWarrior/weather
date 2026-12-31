# How the model works

The model corrects NOAA's own forecasts. It reads the Global Ensemble Forecast System (GEFS), the National Blend of
Models (NBM), and, for about the first two days, the High-Resolution Rapid Refresh (HRRR). It learns the errors they
make at each kind of place and returns a full distribution for each window. It does not simulate the atmosphere.

One model covers the whole country and every lead time. A thin layer on top of it is fitted to your points when you
call `train_weather_model`.

## What is forecast

A window lasts three hours and can start at any hour. For each window the model gives four things:

- The mean temperature
- The mean wind speed 10 m above the ground
- The direction the wind comes from
- The total precipitation: the chance that at least 0.01 inch falls, and the distribution of the amount if it does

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
difference is removed before the model reads NBM. The comparison is made apart for four times of day and four spans of
lead time, with a slope from west to east, because a revision doesn't shift the wind alike everywhere. The one of January
2023 raised it by 2.6 mph at 06 UTC and by 1.7 mph at 18 UTC in the first two days, by more in the East than in the West,
and by 3.5 to 4.3 mph from the fourth day on. It lasted until May 2024.

## Wind direction

A direction has no top or bottom, so it has a model of its own, built in the same four stages. It works on the wind as a
vector. Its forecast is a distribution around the circle: a most likely direction and how tightly the chance gathers
around it.

The parent weighs the wind vectors of GEFS, NBM, and the climate. It then turns them the way the ground does. That turn
comes from NOAA's 2.5 km analysis, which shows how each valley and shore bends the wind that blows over the country
around it. Trees then correct the direction and its spread from the state of the air and the ground.

The distribution is for the wind when it has a direction. Stations report none when the air is calm.

## The first two days

GEFS has one value for about every 50 km. NOAA's High-Resolution Rapid Refresh (HRRR) has one for every 3 km, so it sees
hills, shores, and lines of storms that GEFS can't. Its longest runs reach 48 hours. A last step reads them for windows
that start up to 45 hours after the GEFS run.

HRRR errs in ways of its own, and they stay much the same from year to year. It runs cold on city nights, for example. So
trees first turn it into a forecast for the point: they read HRRR's fields around it, the hour, the season, and the
ground, and learn from readings what HRRR gets wrong. The step then moves the finished forecast of the stages before it
toward this one. How far depends on lead time, time of day, season, and on how far apart the two are. The step moves whole
distributions, for all four things the model forecasts. An airport with its own record, open ground, and a place each have
weights of their own.

The weights have no constant for temperature and wind. An earlier version had one, and it learned to cancel an error that
the other stages made in its first training year. They stopped making most of that error, and the constant went on
canceling it, which left city nights 1 °F too cold.

The width of the distribution comes from the step's own errors on forecasts it did not learn from. For temperature, each
year's average error stays in them, because the next year will have one of its own.

Two runs of HRRR go in: the one that starts with the GEFS run, and one that starts 4 hours later and reaches the first
windows, those that start up to 19 hours after the GEFS run. Both are out by the time a forecast can use that GEFS run.

HRRR took its present form in December 2020, and the step learns only from forecasts made since then. It serves issue
times from July 2022 on. Each test year has a version that learned from the years before it. If NOAA's archive lacks a
run, that window keeps the forecast of the earlier stages. The `forecast_from` field names what each row drew on, such as
`GEFS, NBM, HRRR`. To go without HRRR, pass `hrrr=False`.

## Forecasts from past dates

A model that has learned from the years after a forecast knows more than anyone did then. `forecast_historical`
therefore picks a version that learned only from earlier years, with a gap of 16 days so that no outcome is shared.
There are 13 such versions, and this table says what taught the one that serves each issue time.

| Forecast issued | Learned from |
|---|---|
| 1999 and before | Later years: 2000 to 2019 |
| 2000 to June 2005 | Later years: July 2005 to June 2019 |
| July 2005 to June 2021 | The years before, refitted every three years |
| Since July 2021 | The years before, refitted every year |

The first two rows are exceptions. NOAA's reforecast starts in 2000, so nothing comes before it to learn from, and
`weights_saw_later` is true for those forecasts. The scores of these versions are in the [results](results.md).

Two things about the past differ from a forecast today. Before September 2020 the runs come from a reforecast with five
members, which NOAA made afterward with the model of 2020. And NBM enters only from July 2021, because its archive is short.

The versions that serve issue times since July 2021 are second fits. The first fits left out a fifth of the airports, and
the [results](results.md) are their scores. I then fitted the same years again on every airport, as for current forecasts.
The second fits can't be scored in the same way, because no airport is left that they haven't learned from. So I compared
the two at 41 places in cities, against past weather from `history`, in July 2022 to June 2026. Neither fit had learned from
the dates it forecast. At the nine places whose nearest airports had been left out, the average miss of the wind on days
three to seven fell from 2.02 to 1.78 mph, and the temperature's from 3.19 to 2.90 °F. At the other 32, both changed by
0.03 or less.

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

Because the layer is fitted to all your places together, a place's forecast depends a little on the others you train with
it. I trained two places alone, as a pair, and among 41. The temperature moved by up to 0.2 °F and the wind by up to 0.03
mph.

Expect the national layer to stand. I tried six unlike sets of points in two test years, and no set's ground differed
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

## The weather now

`current` uses the corrections of past weather on what is known at this moment. It works in five steps:

1. Read two forecasts for the hours around now: the newest GEFS run and an HRRR run at least two hours old. Correct each
   for its usual difference from airports, as for past weather, and average them with 65 percent HRRR. The result is what
   an airport at any point is expected to read.
2. Subtract what was expected from each airport's newest report, at the minute it was taken. Reports up to two hours old
   count.
3. Carry those differences to each place by kriging, from the 16 airports that say most about it, and add them to what is
   expected there now.
4. Add what the ground of the place does to temperature and speed, from the same local layer as past weather.
5. Work out the chance that something is falling from the share of radar cells within about 2 km that show it and from the
   eight nearest airports that can sense it. From a chance of 40 percent up, `falling` names rain or snow. The temperature
   and the nearby reports decide which.

The forecasts carry the change since each report, so its age matters little. An allowance for age, which gave older
reports less weight, changed the error by less than 0.01 °F and 0.01 mph, so there is none.

`wind_direction` equals `open_wind_direction`. The adjustment that `history` makes for a place was no closer to the readings
than the direction carried from airports.

## Past weather

`history` is a separate product with the same local layer. It joins several sources, because none is the best everywhere:

| What | Years | Source |
|---|---|---|
| Open wind (speed, direction, and gust) | All | ERA5, corrected to the airports of that hour |
| Temperature at the place | Through 2015 | ERA5, corrected to the airports and then to the place |
| | Since 2016 | NOAA's 1 km analysis (AORC), corrected to the place |
| Wind at the place | Through 2017 | ERA5, corrected to the airports and then to the place |
| | Since 2018 | AORC, corrected to the place |
| Precipitation | All | AORC, as published |

AORC changes its own source over the years. Its hourly wind is no better than a coarse analysis before 2018, and it then
begins to take in the readings of most airports. ERA5 is one system from 1979 on. The open wind uses ERA5 in every year,
because a change of source inside a record looks like a change in the weather.

ERA5 describes cells 28 km wide, so two corrections come first. Each airport's usual difference from ERA5, by hour,
season, and strength of wind, is carried to the point by kriging. Then the differences that remain in the hour itself
are carried from the 16 nearest airports that reported.

ERA5 and AORC run months behind. The most recent hours use the first hours of GEFS runs in place of ERA5, corrected in
the same two steps, and URMA's hourly precipitation. The columns `temperature_from`, `wind_from`, and `open_wind_from`
name the source of each row.

With `gusts=True`, the table also has `open_wind_gust`: the highest wind over open ground in the 10 minutes before the
hour's report, which is what an airport means by a gust. An airport reports one only when the wind rises and falls by
enough, in about 15 percent of hours. In the other hours the airport's gust is estimated from its mean wind and the
source's gust, by a formula learned from NOAA's record of the peak wind in every minute. The same two corrections then
apply. In the strongest hours the result falls short of the true gust, because an estimate made from stations around a
point is smoother than a reading at it.

ERA5's archive adds a month's gust after its wind, and the gust comes from GEFS until then. The column `wind_gust_from`
says which. The column `uncorrected_wind_gust` is the gust as that source gives it. ERA5's and GEFS's are not on one
scale.

With `hrrr=True`, NOAA's High-Resolution Rapid Refresh (HRRR) joins from August 2014 on. It is a forecast on a 3 km grid
that starts again every hour, and `history` reads the forecast for one hour ahead. HRRR is corrected in the same two steps
as ERA5, and the results are averaged:

| What | Years | Shares |
|---|---|---|
| Open wind (speed, direction, and gust) | Since August 2014 | 65 percent HRRR, 35 percent ERA5 |
| Temperature at the place | August 2014 through 2015 | 65 percent HRRR, 35 percent ERA5 |
| Wind at the place | August 2014 through 2017 | 65 percent HRRR, 35 percent ERA5 |
| | Since 2018 | 60 percent AORC, 20 percent HRRR, 20 percent ERA5 |

GEFS takes ERA5's part in the most recent hours, and a source that lacks an hour leaves it to the others. The `_from`
columns then name every source, such as `ERA5+HRRR`, and `uncorrected_wind_gust` is HRRR's.

HRRR's mean wind in a cell depends on the trees and buildings that its version puts there, and three new versions have
changed them. Taken as published, that would look like a change in the wind. So each version's wind is first multiplied,
cell by cell, by the ratio of ERA5's mean wind to its own over the same hours, a sample from the version's whole life.
HRRR then adds the weather of the hour, and the level stays ERA5's in every year.

A location within 1 km of a station returns that station's own readings wherever it has them.
