# The girl's whole faces — his expression sheet

`Meta_AI_girl_expressions_mouths_transparent_4096_20261229_044510-68929029.png`
4096 x 6912 px, RGBA with a transparent background, 16,642,452 bytes, md5 `be5b040f02553f82b9a84f0dd8a50d11`.

Committed exactly as he sent it. Nothing in this file is cut, rescaled, retouched or renamed by the
pipeline, and no tool in this repo has written to it.

## What it is

Seventy-two WHOLE FACES. Each cell is one complete face — skin, features and hair together — cut
just below the jaw. The whole face changes from cell to cell; this is not a wig layer plus a pair of
eyes plus a mouth. The hair is drawn into every face, so an expression and its hairstyle arrive
together. The mouth is drawn into the face as well: there is no separate mouth layer in this sheet.

## The grid, measured off the alpha channel

The sheet divides evenly: 6 columns x 12 rows, origin at the top-left corner of the image.

| | |
| --- | --- |
| columns | 6, cell width 4096 / 6 = 682.67 px (683, 683, 682, 683, 683, 682 by rounding) |
| rows | 12, cell height 6912 / 12 = 576 px exactly |
| cell origin (row 1, col 1) | (0, 0) |
| cell (row r, col c), 1-based | x from round((c-1) * 682.667) to round(c * 682.667), y from (r-1) * 576 to r * 576 |
| ink | every one of the 72 cells carries ink; none is empty |

The cells are uniform, so the grid is the division above, not a fit to the ink. The ink, however, is
not clipped to those cells: there is ink within 30 px of every one of the eleven row boundaries, and
the first cell's ink starts 68 px in from the left edge and 55 px down from the top. So a cell is
located by the grid, but the face inside it should be taken as the ink belonging to that cell, with a
margin either side of the boundary, rather than as a hard crop on the line.

## Which rows are which

| rows | view | hair |
| --- | --- | --- |
| 1-4 | front | first hairstyle (fringe, ponytail) — 24 faces |
| 5-8 | side | first hairstyle, same 24 expressions |
| 9-10 | front | second hairstyle (no fringe, swept back) — 12 faces |
| 11-12 | side | second hairstyle, same 12 expressions |

Rows pair up across the views: a front face in row 1 has its side counterpart in row 5, row 2 with
row 6, and so on; rows 9 and 10 pair with rows 11 and 12. That pairing is the useful part for a turn:
the same expression exists in both views.

## Using it

Read a cell with the grid above and nothing else. Because the face is whole, mounting one is a single
paste onto the head position, not a stack of layers, and a front face and a side face of the same
expression are already drawn to the same head, so a change of view does not change her face.
