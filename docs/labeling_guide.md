# Labeling guide (keep it identical across all labelers)

Classes (order matters, it is the class id): 0 person, 1 helmet, 2 no_helmet, 3 vest, 4 no_vest.

| Class | Label when | Do NOT label |
|---|---|---|
| person | any human who is >= ~40% visible, tight box on the visible body | reflections, posters, mannequins |
| helmet | head wearing a hard hat; tight box around the hat + visible head | caps, beanies, bicycle helmets |
| no_helmet | head clearly visible WITHOUT a hard hat (bare head, cap, hood, beanie) | heads too small/blurred to decide (skip, note it) |
| vest | torso wearing a high-visibility vest (any colour: orange/yellow/green), box on the vest | plain orange jackets / t-shirts (these are no_vest) |
| no_vest | torso clearly visible WITHOUT a hi-vis vest | torso hidden by another object/person |

Rules
- One head label and one torso label per person where visible; never both helmet and no_helmet on one head.
- Label occluded people/PPE only if you can tell the class; otherwise leave it out (and be consistent).
- Include hard cases ON PURPOSE in the recorded scenes: look-alike items (yellow cap, orange jacket), overlapping workers,
  people far from the camera, dim light, backlight.
- Split BY CLIP: clipA -> train, clipB -> val, clipC -> test (+ MOT ground truth), clipD -> demo only.

Recording checklist (civil-engineering lab vests/helmets, phone camera)
- Camera 4-8 m high (stairs/balcony), 1080p, 25 fps, fixed tripod. 4 clips x ~2 minutes.
- Scripted scenes: worker enters zone without helmet for ~6 s (alert); crosses for ~1 s (no alert); two workers overlap;
  compliant worker; no_vest only; someone leaves and re-enters; dim / backlit take.
- Write down the intended events (who, when, what) - this is the ground truth for alert-logic evaluation.

MOT ground truth (clipC): label ONLY the person class with track IDs in CVAT (use track interpolation, ~25 frame key
spacing), export as "MOT 1.1" -> data/local/clipC_mot/gt/gt.txt.
