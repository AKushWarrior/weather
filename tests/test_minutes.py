from datetime import datetime

import numpy as np

from weather import cases, minutes, past


def test_the_peak_of_the_minutes_before_a_report(monkeypatch):
    def line(local, utc, speed, peak, clear="35L60+"):
        return f"03017KDEN DEN{local}{utc}".ljust(32) + "0.063  N                  0.050  N".ljust(40) + f"{243:3d}{speed:5d}{236:5d}{peak:5d}   {clear}"

    # Denver is 7 hours behind UTC. The 18th hour's report covers the minutes from 17:45 through 17:54.
    text = [line(f"2022031510{m:02d}", f"17{m:02d}", 10, {44: 60, 50: 22, 55: 70}.get(m, 12)) for m in range(30, 60)]
    text += ["", "a line of another kind", line("202203151130", "1830", 5, 6, "")]
    monkeypatch.setattr(minutes.net, "get", lambda url: "\n".join(text).encode())
    hour = cases.hours_since(datetime(2022, 3, 15, 18))
    found = minutes.peaks("KDEN", 2022, 3, [hour, hour + 1])
    assert [h for h, _ in found] == [hour]
    np.testing.assert_allclose(found[0][1], 22 * 1.15078)


def test_a_gust_that_was_not_reported_is_estimated():
    nan = np.nan
    seen = past.readings(*(np.array([row]) for row in ([50.0] * 5, [0, 10, 20, nan, 12], [nan, 90, 90, nan, 90], [nan, nan, 31, nan, nan])))
    seen["gust"][0, 4] = nan  # a place whose gusts are not used
    out = past.with_gusts("ERA5", seen, np.array([[5.0, 20, 40, 20, 20]]))["gust"][0]
    first, calm, share, theirs = past._UNREPORTED["ERA5"]
    np.testing.assert_allclose(out, [first + calm + 5 * theirs, 10 + first + 10 * share + 20 * theirs, 31, nan, nan])
    assert seen["gust"][0, 1] == 10
