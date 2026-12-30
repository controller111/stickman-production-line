# Delivery checks — every delivery, evidence in the delivered file

Standing instruction from the user (via Main, 4:11 PM): no fault passes without becoming a rule.
Report each line with evidence before sending anything. If a line cannot be evidenced, the
delivery is not ready.

1. EVERY BEAT PRESENT — list each named beat and the timestamp where it happens in the delivered
   file. (Failure: the walk was missing from a cut and the cut was sent anyway.)
2. NO STATIC ENGINE SHOT — per engine shot, frame-to-frame mean absolute difference; report the
   minimum and the longest run of frames under 1.0. No run over 4 frames. In a graded-dark shot
   the absolute threshold cannot fire: measure relative to the shot's own mean (a run below 20%
   of the mean) AND track the character's silhouette travel in px.
3. EVERY ACTION HAS ITS OBJECT IN FRAME — for every contact beat, the pixel where the hand meets
   the object, in the delivered file, and the object visible in that frame.
4. SEQUENCE IS CAUSE AND EFFECT — nothing approached and abandoned, nothing done twice, no return
   to a previous position without a reason on screen.
5. AUDIO IS THE APPROVED FILE — filename, speech onset, loudest peak, RMS, every gap over 0.4 s.
6. CAPTIONS — no line overruns the next; a removed phrase appears nowhere in the delivery.
7. PLATES DO NOT MOVE, THE ENGINE DOES NOT SIT — state which shots are plates and which engine.
8. NAME MY OWN FAULTS in the delivery message, with timestamps, before Main finds them.
9. NEVER DESCRIBE AS DONE WHAT I HAVE NOT MEASURED IN THE DELIVERED FILE. Measure the mp4, not the
   render timeline.

Measure with: /opt/instinct/media/bin/ffmpeg, gray 320x180 decode for motion, rgb24 for pixels.

10. NO DUPLICATED OBJECT — before adding anything to a set, confirm the set does not already have
    it, and report the count of that object in the delivered frame. (Failure: a second switch plate
    was painted beside the one already in the artwork; the press shot showed two.)
    Contact beats: the object must be the ORIGINAL one where the art already has it, and the
    measurement is the LEADING FINGERTIP on the rocker, not the glove's bounding box (the box
    includes the fingers curled back and reads ~20 px short of contact).

11. DIRECTION OF TRAVEL — MEASURED BY A GATE, NOT BY EYE. `tools/checks/walk_direction.py
    --file <delivered mp4> --shots <shot list>` measures, in every frame of every walk segment:
    the horizontal motion of her body (centroid of her skin pixels) and the side her face points to
    (the face is the side the ponytail is NOT on). It prints PASS/FAIL per segment and exits 1 if
    any segment's travel and facing disagree, or if she does not travel at all. NO BUILD IS
    DELIVERED WITHOUT THIS EXIT CODE AT 0. The shot list also declares the intended facing, and the
    gate fails when the pixels disagree with the declaration.
    (Failure, twice: the walk back kept the same profile she had walking in, so it read as her going
    backwards. The user caught it both times, the second time after a build that passed every other
    check. On the v13 minute the gate then found it in FOUR of the six walk segments, not one:
    shots 4, 5, 11 and 13 travel one way while she faces the other.)
12. ONE CONTINUOUS POSITION PER SEGMENT — inside a travelling segment, report her position relative
    to a fixed object in the set at the first frame, the last frame and at every cut. Any jump is a
    fault. (Failure: the return read as two setups with her on opposite sides of the coffee table.)

13. CHARACTER INTEGRITY IN EVERY FRAME — in every engine shot, confirm his hair and his face are
    mounted, and name the frame where I checked it. A shot where she is not recognisably her is a
    fault whatever else is right about it. (Failure: the front view rendered the bare engine head —
    a yellow block with two dots — because the sheet's head was only ever mounted on the side view.
    Fix: mount the sheet's front block too, GM.mount(row, col) + GM.install('front', ...), after
    the Engines exist so install_head() does not wipe it; nudge CROP['front'] until the jaw sits on
    the collar.)

14. THE PICTURE NEVER CUTS THE AUDIO — measure the concatenated picture and cut the track at the
    picture's own length; never plan a total and trim both to it, never use -shortest. Report the
    delivered picture duration and the audio's exact end against it. (Failure: picture 1420 frames,
    track 59.27 s, so the mux dropped the last 0.1 s of narration.)
15. NO DEAD HOLD TO FILL TIME — the first minute ends where the film actually cuts next, on a new
    image, not on a long look at a plate. (Failure: a 12.41 s face hold used to absorb the time the
    turn would have taken.)

16. NO ENTRY FROM BEHIND SET — she is either already in frame when a shot starts, or she enters
    through a gap the plate actually draws. A cut that puts her where the set should be in front of
    her is a fault, whatever the motion measures. Check every first frame of every shot she is in
    against the set's own depth: which drawn object is nearer the camera than she is.
    (Failure: she was composited over the coffee table and the sofa at 5.5 s and read as rising up
    out of the furniture; the user's words were that she appears out of nowhere.)

17. EVERY WALK HAS A WRITTEN REASON — the shot list carries, beside each walk, where she is going
    and why she goes now. A walk with no destination is cut, not animated. Count the walks in the
    minute and name each one's destination before building.
    (Failure: four unmotivated walks in one minute, back and forth, and the user said plainly that
    she should just stand and look at the TV.)
