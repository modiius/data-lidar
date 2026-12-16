# Use of AI

Claude Code (Anthropic) wrote the code, tests, notebooks and texts in this repository. The authors decided what the
package does, which data it covers and how it is shared; Claude Code worked out the details. It also looked up the
citations and licences on the web.

How Claude Code checked its work:

- Automatic tests on small made-up data (`tests/`), for example `grid_subsample` against a plain Python loop and the
  cylinders against a direct distance computation.
- Both datasets were built completely from the raw zips and compared with tiles from an earlier implementation of the
  same rules. Urb3DCD: the same points and labels in all 15 tiles, coordinates equal to 0.13 mm. Klagenfurt: the same,
  except for 2 points of date 2 that lie on a tile border and are now in the neighbouring tile.
- On all test and validation tiles, the test cylinders (step 25 m) cover every date-2 point.
- On the training tiles, the mix of classes from `TrainCylinders` matches a separate simulation of the original rule
  (3,000 cylinders). Workers and epochs do not repeat each other's samples, and the same seed gives the same samples.
- Siamese KPConv with the original trained weights, fed only by this package (step 25 m), scores 80.3 % mean IoU over
  the 6 change classes on the Urb3DCD-V2 test tiles (1 m points). Published: 80.12 %, mean of 3 runs.
- `predict` gives the same labels as adding up the predictions one point at a time (in `tests/`).
- The line numbers in the links to the original code were compared with the original files.
- In a fresh environment, the package was installed, both datasets were downloaded from Hugging Face (identical to the
  uploaded tiles, byte for byte) and all notebooks were run.
- The C2C notebook gives the same scores as an earlier separate script (added IoU 0.442 Urb3DCD, 0.321 Klagenfurt).

Not checked: training a model with this package.
