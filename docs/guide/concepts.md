# How negative selection works

The immune system makes T-cells at random, then destroys those that react to
the body's own cells. The survivors react only to what is foreign. Negative
selection does the same with data.

```{eval-rst}
.. plot:: plots/concept.py
   :alt: Three panels. Normal points form two arcs. Circles of different sizes fill the space around the arcs without touching them. New points inside a circle are marked non-self, and a point on an arc is marked self.

   ``VDetector`` on two-dimensional data.
```

1. **Scale.** Features are scaled to [0, 1] on the training data.
2. **Generate.** Candidate detectors are placed in a box around that data.
3. **Censor.** Candidates that match a self sample are removed or shrunk.
4. **Detect.** A new sample that matches a surviving detector is non-self.

The detectors in this package differ mainly in steps 2 and 3: where candidates
come from, what shape they have, and how they avoid self.

```{eval-rst}
.. plot:: plots/gallery.py
   :alt: Six panels with the same two arcs of normal points. The shaded non-self region follows the arcs closely for VDetector, FBNSA and VORNSA, and coarsely for RNSA, GridNSA and FuzzyNSA.

   Regions that six detectors recognise as non-self, with default settings.
```

## Terms

Self
: Normal data. Everything passed to `fit`, except rows labelled as anomalies.

Non-self
: Anything else.

Self radius
: Distance around each self sample that detectors may not enter. It controls
  how much variation counts as normal.

Coverage
: Share of the non-self space that detectors recognise.

Hole
: Non-self space that no detector covers, so anomalies there are missed.

## What a score means

For detectors made of spheres, the score is the depth of a sample inside its
best-matching detector:

$$
\text{score}(x) = \max_j \left( r_j - \lVert x - c_j \rVert \right)
$$

where $c_j$ and $r_j$ are the center and radius of detector $j$.

- Above 0, at least one detector matches, so the sample is non-self.
- At or below 0, no detector matches.
- Samples outside the box are always non-self.

Detectors with other shapes use a similar margin, so 0 is the native cut-off for
all of them. Scores of different detector classes are not on the same scale.

## What it assumes

- **The training data is clean.** An anomaly in the training data teaches the
  model that its surroundings are normal. `ORNSA` tolerates a few.
- **The training data is complete.** Normal behaviour that is missing from it
  is flagged.
- **The features matter.** All features count equally, so irrelevant ones
  blur the distances.
- **There are few features.** Space grows exponentially with their number, and
  a fixed number of detectors covers ever less of it.
