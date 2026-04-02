# ray_cast (single):
EKSEMPEL:
Lad os sige robotten står ved (0.5, 0) og kigger mod nord-øst med en sensor i retningen 45° (π/4).

Trin 1: Beregn retningsvektoren
dx = cos(π/4) = 0.7071
dy = sin(π/4) = 0.7071

Trin 2: Trin 2: Beregn t og u for hvert segment
Lad os teste mod tre segmenter for at se alle mulige udfald. Der er 12 i alt.
Segment A — Top-væggen: fra (1.40, 1.22) til (-1.40, 1.22)
seg_dx = -2.80,  seg_dy = 0

fx = 1.40 - 0.5 = 0.90
fy = 1.22 - 0.0 = 1.22

denom = dx × seg_dy - dy × seg_dx
      = 0.7071 × 0 - 0.7071 × (-2.80)
      = 1.98

t = (fx × seg_dy - fy × seg_dx) / denom
  = (0.90 × 0 - 1.22 × (-2.80)) / 1.98
  = 3.416 / 1.98
  = 1.725

u = (fx × dy - fy × dx) / denom
  = (0.90 × 0.7071 - 1.22 × 0.7071) / 1.98
  = -0.2263 / 1.98
  = -0.114

Trin 3: Tjek om hittet er gyldigt
Nu kommer den afgørende del. Vi har t og u, men det betyder ikke at strålen rent faktisk 
rammer segmentet. Der er tre betingelser der alle skal være opfyldt:

Betingelse 1 — Ikke parallel: |denom| > 1e-12. Dette er i praksis om |denom| > 0.
denom = 1.98, så det er fint. Strålen og segmentet er ikke parallelle. ✓

Betingelse 2 — Fremad: t > 0
t = 1.725, altså positiv. Krydspunktet er foran robotten, ikke bagved den. Hvis t var negativ, 
ville det betyde at væggen er "bag" sensoren, og det giver vi ikke mening. ✓

Betingelse 3 — På segmentet: 0 ≤ u ≤ 1
u = -0.114. Det er negativt — altså uden for segmentet. ✗
Hvad betyder det geometrisk? u angiver hvor på segmentet krydspunktet ligger. u = 0 
er ved P1 (1.40, 1.22), u = 1 er ved P2 (-1.40, 1.22). En negativ u betyder at krydspunktet 
ligger forbi P1, altså til højre for væggens højre ende. Strålen rammer den uendelige linje som 
væggen ligger på, men ikke selve væggen.

Resultat for segment A: Ugyldigt hit → sæt til ∞


# ray_cast_multi:
Dette er blot for flere arrays. Eksempel på udregning:
Lad os sige robotten står ved (0, 0) og har 3 sensorer (i virkeligheden 8, men 3 gør eksemplet 
overskueligt). Vi tester mod 4 vægsegmenter (i virkeligheden 12).

Trin 1: Beregn retningsvektorer for alle sensorer
Sensorerne peger i retningerne 0°, 90° og 45°:
angles = [0, π/2, π/4]
dx = [cos(0), cos(π/2), cos(π/4)] = [1.000, 0.000, 0.707]
dy = [sin(0), sin(π/2), sin(π/4)] = [0.000, 1.000, 0.707]
Disse er 1D-arrays med shape (3,).

Trin 2: Reshape til 2D for broadcasting
Her sker magien. Vi omformer arrays så NumPy kan beregne alle kombinationer på én gang:
dx_2d = dx[:, np.newaxis]  # shape (3,) → (3, 1)
dy_2d = dy[:, np.newaxis]  # shape (3,) → (3, 1)

seg_dx = self._seg_dx[np.newaxis, :]  # shape (4,) → (1, 4)
seg_dy = self._seg_dy[np.newaxis, :]  # shape (4,) → (1, 4)


Visuelt ser det sådan ud:

dx_2d (3,1):        seg_dy (1,4):

[1.000]             [seg_dy₀  seg_dy₁  seg_dy₂  seg_dy₃]
[0.000]
[0.707]

Trin 3: Beregn denom via broadcasting

Når NumPy ganger `(3,1) × (1,4)` strækker den automatisk begge arrays:

denom = dx_2d × seg_dy - dy_2d × seg_dx    → shape (3, 4)


Lad os sige vores 4 segmenter er:

| Segment | Beskrivelse | seg_dx | seg_dy |
|---------|------------|--------|--------|
| 0 | Top-væg (vandret) | -2.80 | 0.00 |
| 1 | Højre væg (lodret) | 0.00 | -2.44 |
| 2 | Bund-væg (vandret) | 2.80 | 0.00 |
| 3 | Venstre væg (lodret) | 0.00 | 2.44 |

Så beregningen for hver celle [i, j] er `dx_i × seg_dy_j - dy_i × seg_dx_j`:

seg 0      seg 1      seg 2      seg 3
(-2.80,0)  (0,-2.44)  (2.80,0)   (0,2.44)

ray 0 (→)  [ 1×0-0×(-2.80)   1×(-2.44)-0×0   1×0-0×2.80   1×2.44-0×0  ]
ray 1 (↑)  [ 0×0-1×(-2.80)   0×(-2.44)-1×0   0×0-1×2.80   0×2.44-1×0  ]
ray 2 (↗)  [.707×0-.707×(-2.80) .707×(-2.44)-.707×0  .707×0-.707×2.80  .707×2.44-.707×0]

Hvilket giver:

denom (3,4):
             seg 0    seg 1    seg 2    seg 3
ray 0 (→)  [  0.00   -2.44    0.00    2.44  ]
ray 1 (↑)  [  2.80    0.00   -2.80    0.00  ]
ray 2 (↗)  [  1.98   -1.73   -1.98    1.73  ]

Bemærk at denom = 0 dukker op præcis hvor stråle og segment er parallelle: 
ray 0 (vandret) mod seg 0 og seg 2 (begge vandrette), og ray 1 (lodret) mod seg 1 
og seg 3 (begge lodrette). Det giver geometrisk mening.

Trin 4: Beregn t og u for alle 12 kombinationer

# distance_to_boundary:
Denne metode finder den korteste afstand fra et punkt til den nærmeste væg. Den bruges til kollisionsdetektion — ikke til sensorer (det er ray casting). Matematikken er fundamentalt anderledes: ray casting spørger "hvor langt i denne retning?", mens distance_to_boundary spørger "hvor langt til det nærmeste uanset retning?"

Koden
def distance_to_boundary(self, x, y):
    fx = x - self._seg_x1
    fy = y - self._seg_y1

    seg_len_sq = np.where(self._seg_len_sq < 1e-12, 1e-12, self._seg_len_sq)

    t = np.clip(
        (fx * self._seg_dx + fy * self._seg_dy) / seg_len_sq,
        0.0, 1.0
    )

    proj_x = self._seg_x1 + t * self._seg_dx
    proj_y = self._seg_y1 + t * self._seg_dy
    dists = np.sqrt((x - proj_x) ** 2 + (y - proj_y) ** 2)
    return float(np.min(dists))
```

### Konceptet: Punkt-til-segment afstand

For hvert af de 12 vægsegmenter skal vi finde det punkt *på segmentet* der er tættest på robotten, og derefter måle afstanden. Der er tre mulige tilfælde:
```
Tilfælde 1: Projektion lander PÅ segmentet
                    ● Robot (x, y)
                    |
                    |  ← korteste afstand (vinkelret)
                    ↓
    P1 ●━━━━━━━━━━━◆━━━━━━● P2
                  tættest punkt

Tilfælde 2: Projektion lander FØR segmentet
    ● Robot
     \
      \  ← korteste afstand (til P1)
       ↓
    P1 ●━━━━━━━━━━━━━━━━━━● P2

Tilfælde 3: Projektion lander EFTER segmentet
                              ● Robot
                             /
               korteste →   /
                           ↓
    P1 ●━━━━━━━━━━━━━━━━━━● P2

Eksempel: Robot ved (0.5, 1.0)
Lad os bruge 3 segmenter for overskuelighed:

Segment     Beskrivelse     P1      P2
    0       Top-væg     (1.40, 1.22)    (-1.40, 1.22)
    1       Højre væg (over mål)    (1.40, 1.22)    (1.40, 0.375)
    2       Bund-væg    (-1.40, -1.22)  (1.40, -1.22)

Trin 1: Beregn f — vektor fra segmentstart til robotten
fx = x - self._seg_x1    # 0.5 - [1.40, 1.40, -1.40] = [-0.90, -0.90, 1.90]
fy = y - self._seg_y1    # 1.0 - [1.22, 1.22, -1.22] = [-0.22, -0.22, 2.22]

For segment 0 (top-væg): f = (-0.90, -0.22) — robotten er til venstre for og lidt under segmentets startpunkt.

Trin 2: Beregn t — projektionsparameteren
t = (fx * self._seg_dx + fy * self._seg_dy) / seg_len_sq

Her sker det afgørende. Det er en **ortogonal projektion** af punktet ned på segmentets linje.

Lad os beregne segment-retningsvektorerne:
seg 0 (top-væg):    seg_dx = -1.40 - 1.40 = -2.80,   seg_dy = 1.22 - 1.22 = 0.00
seg 1 (højre væg):  seg_dx = 1.40 - 1.40  =  0.00,   seg_dy = 0.375 - 1.22 = -0.845
seg 2 (bund-væg):   seg_dx = 1.40 - (-1.40) = 2.80,  seg_dy = -1.22 - (-1.22) = 0.00

Og seg_len_sq (kvadreret længde):
seg 0: (-2.80)² + 0² = 7.84
seg 1: 0² + (-0.845)² = 0.714
seg 2: 2.80² + 0² = 7.84

Nu selve projektionen — tælleren er et **prikprodukt**:
seg 0: fx·dx + fy·dy = (-0.90)·(-2.80) + (-0.22)·(0.00) = 2.52
seg 1: fx·dx + fy·dy = (-0.90)·(0.00) + (-0.22)·(-0.845) = 0.186
seg 2: fx·dx + fy·dy = (1.90)·(2.80) + (2.22)·(0.00) = 5.32

Division:

t_raw = [2.52/7.84, 0.186/0.714, 5.32/7.84]
      = [0.321,     0.260,        0.679]

Hvad betyder t geometrisk?
t er den brøkdel af segmentet, hvor projektionen lander. Præcis som u i ray casting:

t = 0.0 → projektionen er ved P1 (segmentets start)
t = 0.5 → projektionen er ved midtpunktet
t = 1.0 → projektionen er ved P2 (segmentets slut)

For segment 0 (top-væg): t = 0.321 betyder at det tætteste punkt er 32.1% af vejen fra P1 til P2. Siden top-væggen går fra (1.40, 1.22) til (-1.40, 1.22), er det tætteste punkt ved x = 1.40 + 0.321 × (-2.80) = 0.50. Det giver perfekt mening — robotten er ved x = 0.5, og top-væggen er vandret, så den vinkelrette projektion lander direkte ovenover robotten.

Trin 3: Clamp t til [0, 1]
t = np.clip(t_raw, 0.0, 1.0)

I dette eksempel er alle t-værdier allerede mellem 0 og 1, så clamp'en gør ingenting:
t = [0.321, 0.260, 0.679]

Men forestil dig at robotten var ved (2.0, 1.0) — langt til højre. For top-væggen (som starter ved x = 1.40) ville t_raw blive negativ, fordi projektionen lander bag segmentets start. Clamp'en tvinger t = 0, og det tætteste punkt bliver P1 selv. Uden clamp'en ville vi finde det tætteste punkt på den uendelige linje gennem segmentet — som kunne være langt væk fra det faktiske segment.
Det er hele forskellen mellem punkt-til-linje og punkt-til-segment afstand. Clamp'en sikrer at vi holder os til segmentet.

Trin 4: Beregn det tætteste punkt på hvert segment
proj_x = self._seg_x1 + t * self._seg_dx
proj_y = self._seg_y1 + t * self._seg_dy

seg 0: proj = (1.40 + 0.321·(-2.80), 1.22 + 0.321·0.00) = (0.50, 1.22)
seg 1: proj = (1.40 + 0.260·0.00, 1.22 + 0.260·(-0.845)) = (1.40, 1.00)
seg 2: proj = (-1.40 + 0.679·2.80, -1.22 + 0.679·0.00) = (0.50, -1.22)

Visuelt:
         proj₀ = (0.50, 1.22)
    ━━━━━━◆━━━━━━━━━━━━━━━   ← top-væg
           |
           | 0.22m
           |
           ● Robot (0.5, 1.0)
                         \
                          \ 0.90m
                           \
                            ◆ proj₁ = (1.40, 1.00)   ← højre væg
                            |
    ━━━━━━◆━━━━━━━━━━━━━━━  ← bund-væg
      proj₂ = (0.50, -1.22)


Trin 5: Beregn euklidisk afstand til hvert tætteste punkt
dists = np.sqrt((x - proj_x) ** 2 + (y - proj_y) ** 2)

seg 0: √((0.5 - 0.50)² + (1.0 - 1.22)²) = √(0 + 0.0484) = 0.220 m
seg 1: √((0.5 - 1.40)² + (1.0 - 1.00)²) = √(0.81 + 0)   = 0.900 m
seg 2: √((0.5 - 0.50)² + (1.0 - (-1.22))²) = √(0 + 4.928) = 2.220 m

Trin 6: Tag minimum
return float(np.min(dists))    # min(0.220, 0.900, 2.220) = 0.220 m
Robotten er 0.22 meter fra den nærmeste væg (top-væggen, direkte ovenover).

Kollisionscheck
Tilbage i robot.py:
wall_dist = self.pitch.distance_to_boundary(self.x, self.y)  # 0.220
if wall_dist < self._robot_radius:  # 0.220 < 0.0704?
    self.alive = False              # Nej → robotten lever


Robottens krop har radius 0.0704m. Kanten af kroppen er ved 0.220 - 0.0704 = 0.15m fra væggen. Sikkert.

Hvis robotten var ved (0.5, 1.16), ville distance_to_boundary returnere 0.06m, som er *mindre* end 0.0704m → **kollision → død**.

### Hvorfor prikprodukt og ikke krydsproduktet?

I ray casting brugte vi **krydsprodukt** (denom = dx × seg_dy - dy × seg_dx) til at finde *skæringspunkter* mellem to linjer.

I distance_to_boundary bruger vi **prikprodukt** (fx · seg_dx + fy · seg_dy) til at *projicere* et punkt ned på en linje. Det er to helt forskellige geometriske operationer:

- Krydsprodukt svarer: "Hvor krydser disse to linjer hinanden?"
- Prikprodukt svarer: "Hvor på denne linje er jeg tættest på dette punkt?"

### Hvorfor dividere med seg_len_sq i stedet for seg_len?

Formlen for projektion af **f** ned på segmentvektor **s** er:

t = (f · s) / |s|²
