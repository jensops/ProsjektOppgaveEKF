# The filter settings, explained simply

This explains what the settings in the solution do, in plain words. It covers the best result (`submission_base3.csv`, 1.797 m on Kaggle). The complete list of every setting is in `NavEKF15_SDC2023_dokumentasjon_v2.docx`.

## The idea in short

The phone has two ways of knowing where the car is.

- **Motion sensors.** They feel how the car speeds up and turns. From that you can work out where the car has moved since the last second. This is smooth, but it slowly drifts away from the truth.
- **Satellites.** They tell roughly where the car is. This does not drift, but it jumps around by several metres.

The Kalman filter mixes the two. Every second it first guesses the new position from the motion sensors, then nudges the guess towards what the satellites say.

How hard it nudges depends on trust. Almost every setting below answers one question: **how much do we trust this piece of information?** A small number means "trust it a lot". A large number means "trust it a little".

## Part 1: Settings inside the Kalman filter

### How much we trust the motion sensors

These are in `insgnss_tools/NavEKF15.py`. They are the values the filter came with, and they were not changed.

| Setting | Value | In plain words |
|---|---|---|
| `aNoiseSigma_mps2` | 0.5 m/s² | How noisy the acceleration sensor is from one moment to the next |
| `wNoiseSigma_rps` | 0.1 °/s | How noisy the turn sensor (gyro) is from one moment to the next |
| `aMarkovSigma_mps2`, `aMarkovTau_s` | 0.1 m/s², 100 s | The acceleration sensor is always a little bit off. This says how much, and how slowly that error changes |
| `wMarkovSigma_rps`, `wMarkovTau_s` | 0.015 °/s, 50 s | The same for the turn sensor |

### How unsure the filter is at the start

When the filter starts it knows very little, so it starts out unsure and becomes more certain as measurements come in.

| Setting | Value | In plain words |
|---|---|---|
| `pErrSigma_Init_m` | 10 m | The start position may be 10 m wrong |
| `vErrSigma_Init_mps` | 1 m/s | The start speed may be 1 m/s wrong |
| `attErrSigma_Init_rad` | 20° | How the phone is tilted may be 20° wrong |
| `hdgErrSigma_Init_rad` | 90° | Which way the car points may be 90° wrong |

### How much we trust the satellites

Each satellite gives three kinds of measurement. These settings are in `sdc2023_ekf/sdc2023_tc.py`.

| Measurement | What it tells | Trust | In plain words |
|---|---|---|---|
| Pseudorange (`PR_SIGMA_M`) | Distance to the satellite | 2 to 9 m | Rough. Modern signals (L5) are trusted to 2 m, the oldest (GLONASS) only to 9 m |
| Doppler (`dopSigma_mps`) | How fast the car moves | 0.15 m/s | Good |
| Carrier phase (`phSigma_m`) | How much the distance changed since last second | 0.02 m | Extremely precise, down to 2 cm |

Three more settings adjust this trust for each measurement:

- **Weak signal means less trust** (`cn0Ref_dbhz` = 35). Below this signal strength the measurement counts less.
- **The phone's own opinion counts** (`prUncGain` = 1.0). The phone reports how unsure it is about each distance, and that is added in.
- **Standing still** (`ZUPT_V_NOISE_MPS` = 0.05 m/s). When the car stands still, the filter is told the speed is zero and trusts that almost completely.

### Which satellites are ignored or turned down

| Setting | Value | In plain words |
|---|---|---|
| `elMin_deg` | 10° | Satellites low on the horizon are ignored. Their signals often bounce off buildings |
| `cn0Min_dbhz` | 20 | Very weak signals are ignored |
| `robustK` | 1.0 | A measurement that disagrees with the other satellites counts less. The more it disagrees, the less it counts |

### Extra unknowns the filter keeps track of

The original filter keeps track of 15 things: position, speed, direction and the errors in the two motion sensors. Two more kinds of unknown were added.

- **A starting offset for each satellite** (`usePhase`). The carrier phase tells very precisely how much the distance changed, but not what the distance was to begin with. The filter estimates that missing start value for every satellite. If the signal is lost for a moment and the count is broken (`slipThresh_m` = 1.0 m), the filter starts that satellite over.
- **Clock differences between signal types** (`isbStates`). The phone's clock is wrong, and each type of signal is wrong by a slightly different amount. These differences stay almost the same through a trip, so the filter learns them once and reuses them. Before this, they were worked out from scratch every second.

## Part 2: Corrections outside the Kalman filter

These are not part of the filter. They clean up the data before the filter, or tidy the result after.

### Fixing odd behaviour in some phones

| Setting | In plain words |
|---|---|
| `DOPPLER_LAG_S` | The Xiaomi Mi 8 reports speed a quarter of a second too late. The speed is moved back in time |
| `PHASE_FLIP` | Five Samsung models report the carrier phase with the wrong sign. It is flipped back |
| `NO_GLO_PHASE` | Seven Samsung models give unreliable carrier phase from GLONASS satellites. It is not used |

### Base station

A base station is a satellite receiver that stands still at a place whose position is known exactly. It sees almost the same errors from the atmosphere and the satellites as the phone does. Because its position is known, its errors can be measured and then subtracted from the phone's measurements.

Two stations are used: one for the San Francisco Bay Area and one for Los Angeles. The correction is smoothed over 150 seconds (`SMOOTH_S`), so that noise from the base station itself does not get through.

### Two passes with screening

The filter is run over the whole trip twice.

1. First run: get a result.
2. Compare every measurement with that result. Throw away distances that are more than 5 m off (`prefilterP_m`) and speeds that are more than 1 m/s off (`prefilterD_mps`).
3. Second run: run the filter again without the bad measurements.

This needs the whole trip to be finished first, so it would not work live in a car.

### Filling the gaps in the Kaggle file

Kaggle wants a position for every second, also before the car starts driving, when the filter is not yet running. For those seconds a simpler backup is used: the phone's own position, smoothed over two minutes (`SMOOTH_WIN` = 121 s). About 95.5 % of the positions in the file come from the filter and 4.5 % from the backup.

## What each step gave

The number is the error on Kaggle in metres. Lower is better.

| Step | Where it belongs | Error |
|---|---|---|
| The phone's own position | Starting point | 4.862 |
| Kalman filter using each satellite, with carrier phase | Inside the filter | 3.600 |
| Learning the clock differences | Inside the filter | 3.132 |
| Base station | Outside the filter | 2.406 |
| Flipping the sign on the Samsung phones | Outside the filter | 2.372 |
| Two passes with screening | Outside the filter | 1.797 |

The Kalman filter alone takes the error from 4.86 m to 3.13 m. The corrections outside the filter take it from 3.13 m to 1.80 m.

## Why the satellites are trusted much more than the motion sensors

In this solution the satellites decide where the car is. The motion sensors only fill in what happens between the satellite measurements. There are four reasons.

- **The motion sensors in a phone are cheap, and their errors grow fast.** To get position from an acceleration sensor you have to add up its readings twice: first to get speed, then to get position. A small error is therefore multiplied by time twice. With an error of 0.1 m/s², which is what the filter assumes for this sensor, the position is 5 cm wrong after 1 second, 5 m wrong after 10 seconds and 180 m wrong after one minute.
- **A small tilt error does the same damage.** The acceleration sensor also feels gravity. If the filter believes the phone is tilted 1° differently than it really is, a little of gravity is mistaken for the car speeding up. That alone gives about 9 m of error after 10 seconds.
- **The satellites do not drift.** A satellite measurement is just as good after an hour as after a second. It may be several metres off, but the error does not build up. There are also many of them: around 30 distances every second, plus speed (Doppler) and the very precise carrier phase.
- **A new satellite measurement arrives every second.** The motion sensors therefore only have to carry the filter for one second at a time. Over one second they are good, about 5 cm. Over longer stretches, such as a tunnel, they quickly become worse than the satellites.

The settings show the same thing. The acceleration sensor is given a noise of 0.5 m/s², which is a lot, while the carrier phase is trusted to 2 cm and Doppler to 0.15 m/s.

The results show it too. Every step that improved the Kaggle score was about using the satellite data better. In this solution the settings for the motion sensors are still the values the filter came with.

The motion sensors are still needed. They make the track smooth, they give the direction the car points, and they carry the filter through short gaps where satellites are lost.

The reference track in the Google data (the "ground truth") is made with a professional motion sensor that is far more expensive and far more precise than the one in a phone. That kind of sensor can go for minutes without satellites. A phone cannot.

## Your own recordings compared with the Google data

Your own recordings (`phone_data`, `phone_data2`, `Rustbyggdata`) were made with an iPhone 13 and last about 1, 4 and 3 minutes. The Google data comes from Android phones.

The big difference is the satellite data. The Google data has the raw measurement from every single satellite. An iPhone does not give these out. It only gives the finished position that the phone has already worked out.

| Data | Your own recordings (iPhone 13) | Google data (Android) |
|---|---|---|
| Acceleration sensor | Yes, 100 times per second | Yes, about 50 times per second |
| Turn sensor (gyro) | Yes, 100 times per second | Yes |
| Compass sensor (magnetometer) | Yes | Yes, but not used |
| Air pressure (barometer), for height | Yes | No |
| Phone's own tilt and direction | Yes | No |
| Finished position from the phone | Yes, once per second, with speed and direction | Yes, once per second |
| Distance to each satellite (pseudorange) | No | Yes |
| Speed from each satellite (Doppler) | No | Yes |
| Carrier phase from each satellite | No | Yes |
| Signal strength and satellite positions | No | Yes |
| Reference track to check against | No | Yes, in the training trips |

What this means:

- **The best version of the filter only works on the Google data.** It needs the measurement from each satellite. That covers everything under "How much we trust the satellites" and "Extra unknowns", and also the base station and the two passes.
- **On your own recordings only the simple version can run.** It uses the phone's finished position and speed as the measurement, together with the motion sensors.
- **The error cannot be measured on your own recordings.** There is no reference track, so you can only look at the map and judge whether the track seems right.
- **The extra sensors exist only in your own recordings.** Air pressure and the phone's own tilt and direction could be tried there, but the result cannot be compared with the Kaggle numbers.

One more difference: the position from an iPhone is already cleaned up by Apple, using things like wifi and maps as well as satellites. The position in the Google data comes from satellites only.
