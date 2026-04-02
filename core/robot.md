# get_sensor_readings:
Vi normaliserer inputtet til mellem [0,1].

Der er tre grunde:
1. Neurale netværk arbejder bedst med normaliserede inputs. Netværket bruger tanh-aktivering, som er mest følsom omkring 0 og mætter (flader ud) ved store værdier. Hvis sensorerne gav rå afstande i meter (0.005 til 0.25), ville alle inputs være tæt på 0, og netværket ville have svært ved at skelne mellem dem. Med normalisering til [0, 1] udnytter vi tanh's følsomme zone optimalt.
2. Det gør evolutionen nemmere. EA'en optimerer vægtene i intervallet [-2, 2]. Hvis inputs var i meter (0.005–0.25) og vægte i [-2, 2], ville det første lag producere meget små værdier (f.eks. 0.25 × 2.0 = 0.5), og netværket ville have begrænset udtryksevne. Med inputs i [0, 1] giver en vægt på 2.0 et output på 2.0, som skubber tanh til 0.96 — tæt på mætning. Så hele spektret af vægte fra -2 til +2 bliver meningsfuldt. Uden normalisering skulle evolutionen finde meget større vægte for at opnå samme effekt, og søgerummet ville effektivt være større.
3. Det abstraherer fra den fysiske sensor. En rå Khepera IV IR-sensor returnerer en ikke-lineær spænding (0–1023 ADC-værdi) der falder eksponentielt med afstand. Ved at normalisere til [0, 1] i simulatoren afkobler vi controlleren fra den specifikke sensors fysik. Hvis du senere ændrer max_range fra 0.25m til 0.50m, returnerer sensorerne stadig værdier i [0, 1] — bare med en anden fysisk skala. Netværkets vægte behøver ikke ændres for at håndtere det nye interval.
Kort sagt: uden normalisering ville den samme controller opføre sig helt anderledes hvis du ændrede sensorens rækkevidde. Med normalisering er controlleren robust over for den slags parameterændringer.

# _ray_circle_distance:
@staticmethod
En normal metode i en klasse ser sådan ud:
def get_sensor_readings(self, other_robots=None):
    self.x    # ← bruger robotens data
    self.pitch  # ← bruger robotens pitch

self giver metoden adgang til den specifikke robots tilstand. Men _ray_circle_distance bruger intet fra robotten:
@staticmethod
def _ray_circle_distance(ox, oy, angle, cx, cy, radius):
    # ingen self
    # kun de 6 argumenter
```

Den er ren matematik — giv mig en stråle og en cirkel, jeg giver dig en afstand. Den behøver ikke vide hvilken robot der kalder den, hvad dens position er, eller noget andet om objektet. Alt den skal bruge får den som argumenter.

`@staticmethod` fortæller Python: "denne funktion bor i Robot-klassen (fordi den logisk hører til robotter), men den bruger ikke `self`." Man *kunne* gøre den til en fri funktion udenfor klassen, og den ville virke identisk. Den er i klassen for organisering, ikke for funktionalitet.

Understregen i `_ray_circle_distance` er Python-konvention for "privat" — den er kun tænkt til intern brug af klassen, ikke noget andre moduler bør kalde direkte.

---

### Hvad den løser

`ray_cast_multi` finder afstand til **vægge** (linjesegmenter). Men andre robotter er **cirkler**, ikke linjer. Så vi har brug for en anden formel: stråle-cirkel skæring.

Spørgsmålet er: "Denne sensor skyder en stråle fra (ox, oy) i retning `angle` — rammer den en cirkulær robot med centrum (cx, cy) og radius `radius`?"

---

### Geometrien
```
                    ● Robot B (cx, cy)
                   ╱ ╲
                  ╱   ╲  radius
                 ╱     ╲
    Robot A ●━━━━━━━━━━━━━━━━━━━━━━→  sensor-stråle
           (ox,oy)
```

Der er tre mulige situationer:
```
1) Strålen rammer cirklen (2 skæringspunkter):

         ╭──●──╮
    ●━━━━╋━━━━━╋━━━━→
         ╰─────╯
         t1    t2

2) Strålen rører cirklen (1 skæringspunkt, tangent):

         ╭─────╮
    ●━━━━━━━━━━◆━━━→
         ╰─────╯
         t1 = t2

3) Strålen misser helt:

         ╭─────╮
         │  ●  │
    ●━━━━╰━━━━━╯━━━→
              
    Ingen skæring

Koden linje for linje
@staticmethod
def _ray_circle_distance(ox, oy, angle, cx, cy, radius):
    dx = cos(angle)
    dy = sin(angle)
Strålens retningsvektor, præcis som i ray casting mod vægge.
fx = ox - cx
    fy = oy - cy
```

**f** er vektoren fra cirklens centrum til strålens startpunkt. Bemærk retningen: fra cirkel til stråle, ikke omvendt. Det er vigtigt for formlen.
```
         ● B (cx, cy)
        ↗
    f ╱
     ╱
    ● A (ox, oy) ━━━→ (dx, dy)
```

---

### Udledning af formlen

En cirkel med centrum (cx, cy) og radius r er defineret ved:
```
(px - cx)² + (py - cy)² = r²
```

Ethvert punkt (px, py) der opfylder dette ligger på cirklen. Strålen er:
```
px = ox + t·dx
py = oy + t·dy
```

Vi substituerer strålen ind i cirkelligningen. Først erstatter vi `(px - cx)` med `(ox + t·dx - cx)`, som er det samme som `(fx + t·dx)`:
```
(fx + t·dx)² + (fy + t·dy)² = r²
```

Udvid begge led:
```
fx² + 2·t·fx·dx + t²·dx²  +  fy² + 2·t·fy·dy + t²·dy² = r²
```

Saml efter potenser af t:
```
t²·(dx² + dy²) + t·(2·fx·dx + 2·fy·dy) + (fx² + fy² - r²) = 0

Det er en andengradsligning i t: at² + bt + c = 0:
a = dx * dx + dy * dy       # altid 1.0 (enhedsvektor)
    b = 2 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - radius * radius

Lad os forstå hvad hvert led betyder:
a = dx² + dy²: Længden af retningsvektoren i anden. Fordi (cos θ)² + (sin θ)² = 1, er a altid 1. Man kunne hardcode det, men det gør koden mere generel.

b = 2(f · d): Prikproduktet af f og retningen, gange 2. Det fanger "hvor hurtigt nærmer strålen sig cirklens centrum?" Hvis strålen peger direkte mod centrum, er b stort og negativt. Hvis den peger væk, er b positivt.

c = |f|² - r²: Afstanden fra strålestart til cirkelcentrum (i anden) minus radius i anden. Hvis strålen starter inde i cirklen, er c < 0. Hvis den starter udenfor, er c > 0.

Diskriminanten
discriminant = b * b - 4 * a * c
```

Fra den almindelige løsningsformel for andengradsligninger:
```
t = (-b ± √(b² - 4ac)) / 2a

Diskriminanten b² - 4ac afgør om der er løsninger:
if discriminant < 0:
        return None
Negativ diskriminant: Ingen reel løsning → strålen misser cirklen helt. Geometrisk betyder det at strålen passerer for langt fra cirklens centrum til at ramme den.

De to løsninger
sqrt_disc = sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2 * a)
    t2 = (-b + sqrt_disc) / (2 * a)
```

Når diskriminanten er ≥ 0, er der to løsninger (eller én, hvis diskriminant = 0):
```
         ╭──●──╮
    ●━━━━╋━━━━━╋━━━━→
         t1    t2
    ind i     ud af
    cirklen   cirklen
Epsilon-værdien 1e-6 (i stedet for bare > 0) undgår at strålen detekterer sin egen robots krop som en skæring ved t ≈ 0.

Konkret eksempel
Robot A ved (0.5, 0.0), sensor peger mod højre (angle = 0). Robot B ved (1.2, 0.1), body_radius = 0.0704.

dx = cos(0) = 1.0
dy = sin(0) = 0.0

fx = 0.5 - 1.2 = -0.7
fy = 0.0 - 0.1 = -0.1

a = 1.0² + 0.0² = 1.0
b = 2 × ((-0.7)×1.0 + (-0.1)×0.0) = 2 × (-0.7) = -1.4
c = (-0.7)² + (-0.1)² - 0.0704² = 0.49 + 0.01 - 0.00496 = 0.495

discriminant = (-1.4)² - 4 × 1.0 × 0.495 = 1.96 - 1.98 = -0.02

Negativ! → return None. Strålen misser. Det giver mening: strålen peger vandret mod højre fra (0.5, 0.0), og robot B's centrum er ved y = 0.1. Strålen passerer 0.1m under centrum, og med radius kun 0.0704m rammer den ikke.

Lad os flytte robot B til (1.2, 0.0) — direkte på strålens vej:
fx = -0.7, fy = 0.0

a = 1.0
b = 2 × (-0.7 × 1.0 + 0.0 × 0.0) = -1.4
c = 0.49 + 0.0 - 0.00496 = 0.485

discriminant = 1.96 - 1.94 = 0.02   ✓ positiv!

sqrt_disc = 0.1414
t1 = (1.4 - 0.1414) / 2 = 0.629
t2 = (1.4 + 0.1414) / 2 = 0.771
t1 = 0.629m og t2 = 0.771m. Strålen rammer cirklen ved 0.629m fra Robot A. Returner 0.629.
Sanity check: Afstanden fra A til B's centrum er 0.7m. Radius er 0.0704m. Så den nærmeste kant er 0.7 - 0.0704 = 0.630m. Vores t1 = 0.629m — matcher (lille forskel pga. afrunding). ✓

Hvordan det bruges
Tilbage i get_sensor_readings:
d = self._ray_circle_distance(
    self.x, self.y, float(angle),
    other.x, other.y, other._robot_radius
)
if d is not None and d < distances[i]:
    distances[i] = d

Hvis ray-circle returnerer et hit, og det er tættere end den væg sensoren allerede har fundet via ray_cast_multi, erstat med den kortere afstand. Så sensoren rapporterer altid det nærmeste objekt — hvad enten det er en væg eller en anden robot.

# update
Denne metode tager det neurale netværks ønske (hjulkommandoer) og omsætter det til fysisk bevægelse. Den kører én gang per kontrolstep (hvert 0.1 sekund simuleret tid).

Trin 1: Clamp NN-output
self.left_wheel = float(np.clip(self.left_wheel, -1.0, 1.0))
self.right_wheel = float(np.clip(self.right_wheel, -1.0, 1.0))
Tanh giver allerede værdier i [-1, +1], så dette er en ren sikkerhedsforanstaltning. Hvis nogen ved en fejl satte robot.left_wheel = 5.0 manuelt, fanger clamp'en det her. I normal drift gør den ingenting.

Trin 2: Rate limiting (MÅSKE TILFØJE NOGET MED ACCELERATION????)
dl = np.clip(self.left_wheel - self.left_wheel_actual,
             -self._max_cmd_delta, self._max_cmd_delta)
dr = np.clip(self.right_wheel - self.right_wheel_actual,
             -self._max_cmd_delta, self._max_cmd_delta)
self.left_wheel_actual += dl
self.right_wheel_actual += dr

Det er her forskellen mellem *ønske* og *virkelighed* håndteres. Lad os følge et konkret eksempel over flere steps.

Robotten står stille (`left_wheel_actual = 0.0`), og NN'et vil pludselig have fuld fart frem (`left_wheel = +1.0`):
Step 0:  ønske = +1.0,  actual = 0.00
         dl = clip(1.0 - 0.00, -0.15, +0.15) = +0.15
         actual = 0.00 + 0.15 = 0.15

Step 1:  ønske = +1.0,  actual = 0.15
         dl = clip(1.0 - 0.15, -0.15, +0.15) = +0.15
         actual = 0.15 + 0.15 = 0.30

Step 2:  actual = 0.45
Step 3:  actual = 0.60
Step 4:  actual = 0.75
Step 5:  actual = 0.90
Step 6:  dl = clip(1.0 - 0.90, -0.15, +0.15) = +0.10
         actual = 0.90 + 0.10 = 1.00  ✓ nået!

Det tager ~7 steps (0.7 sekunder simuleret tid) at gå fra stillestående til fuld fart. Det modellerer fysisk inerti — en rigtig motor kan ikke skifte øjeblikkeligt.

Hvad hvis NN'et skifter mening halvvejs? Ved step 3 (actual = 0.60) vil den pludselig have -1.0:
Step 3:  ønske = -1.0,  actual = 0.60
         dl = clip(-1.0 - 0.60, -0.15, +0.15) = -0.15
         actual = 0.60 - 0.15 = 0.45

Step 4:  actual = 0.30
Step 5:  actual = 0.15
...
Step 13: actual ≈ -1.0

Det tager ~10 steps at gå fra 0.60 til -1.0. Netværket kan ikke bare "slamme i bremsen" — det skal planlægge sine manøvrer i forvejen. Det tvinger evolutionen til at finde controllere der er forudseende, ikke bare reaktive.


Trin 3: Skalering til fysisk hastighed
left_cmd = self.left_wheel_actual * self._max_wheel_speed
right_cmd = self.right_wheel_actual * self._max_wheel_speed

`left_wheel_actual` er i [-1, +1]. Gang med `max_wheel_speed` (14.3 rad/s) for at få den fysiske hjulrotation:

actual = 0.15  →  0.15 × 14.3 = 2.145 rad/s
actual = 1.00  →  1.00 × 14.3 = 14.3 rad/s (max)
actual = -0.50 →  -0.50 × 14.3 = -7.15 rad/s (halv fart baglæns)

Trin 4: Motor noise (valgfrit)
if self._motor_noise > 0:
    left_actual = left_cmd * (1 + self._rng.normal(0, self._motor_noise))
    right_actual = right_cmd * (1 + self._rng.normal(0, self._motor_noise))
else:
    left_actual = left_cmd
    right_actual = right_cmd
Med default motor_noise = 0.0 springes dette over. Hvis det var f.eks. 0.05, ville en kommando på 14.3 rad/s blive ganget med en tilfældig faktor fra N(1, 0.05), altså typisk mellem 0.85 og 1.15. Så den faktiske hastighed ville svinge mellem ~12.2 og ~16.4 rad/s. Det modellerer upræcise motorer i en rigtig robot.

Trin 5: Beregn antal substeps
ratio = self._timestep / self._physics_timestep   # 0.1 / 0.01 = 10
num_substeps = int(round(ratio))                   # 10
```

Kontrolsteppet er 0.1s, men vi integrerer fysikken i mindre bidder á 0.01s. Hvorfor? Fordi Euler-integration er en tilnærmelse, og den er bedre med små tidsskridt.

Forestil dig en robot der drejer hurtigt. Med ét stort step á 0.1s:
```
Ét step á 0.1s:

    ● robot her
    ↓ bevæg 0.1s i retning θ
    ● ny position

    Robotten bevæger sig i en LIGE linje,
    selvom den drejer imens. Den "skærer hjørnet."
```

Med 10 substeps á 0.01s:
```
10 substeps á 0.01s:

    ● → ● → ● → ● → ●
                       ↘
                        ● → ● → ● → ●
                                     ↓
                                     ●

    Robotten følger en kurve, fordi retningen
    opdateres mellem hvert lille step.

Jo mindre substeps, jo tættere på den sande kurve.
Validerings-checket:
if not np.isclose(num_substeps * self._physics_timestep, self._timestep, atol=1e-12):
    raise ValueError("timestep must be a multiple of physics_timestep")
Sikrer at 0.1 / 0.01 giver et helt tal. Hvis nogen satte timestep = 0.15 og physics_timestep = 0.04, ville ratio = 3.75, og vi ville miste tid eller få ujævne steps. Fejlen fanger det tidligt.

Trin 6: Differentialdrev kinematik (substep-loop)
for _ in range(num_substeps):
    v = self._R * (left_actual + right_actual) / 2.0
    omega = self._R * (right_actual - left_actual) / (2.0 * self._L)

    self.x += np.cos(self.q) * v * self._physics_timestep
    self.y += np.sin(self.q) * v * self._physics_timestep
    self.q += omega * self._physics_timestep
Det er hele fysik-modellen. Tre linjer der styrer al bevægelse. Lad os tage dem én ad gangen.

Lineær hastighed v
v = R × (ωL + ωR) / 2
```

R = 0.021m (hjulradius). `left_actual` og `right_actual` er hjulhastigheder i rad/s.

Formlen siger: den lineære hastighed er **gennemsnittet** af de to hjuls hastigheder, ganget med hjulradius. Intuitivt:
```
Begge hjul fremad med 14.3 rad/s:
v = 0.021 × (14.3 + 14.3) / 2 = 0.021 × 14.3 = 0.30 m/s  (fuld fart)

Venstre fremad, højre baglæns:
v = 0.021 × (14.3 + (-14.3)) / 2 = 0.021 × 0 = 0.0 m/s  (spinner på stedet)

Venstre 14.3, højre 7.15:
v = 0.021 × (14.3 + 7.15) / 2 = 0.021 × 10.725 = 0.225 m/s  (fremad, men drejer)

Rotationshastighed omega
omega = R × (ωR - ωL) / (2 × L)
```

L = 0.0527m (halv akselafstand). Formlen siger: rotationen afhænger af **forskellen** mellem hjulene, normaliseret af akselafstanden.
```
Begge hjul lige hurtige:
ω = 0.021 × (14.3 - 14.3) / (2 × 0.0527) = 0  (kører lige ud)

Højre hurtigere end venstre:
ω = 0.021 × (14.3 - 7.15) / (2 × 0.0527)
  = 0.021 × 7.15 / 0.1054
  = 1.424 rad/s  (drejer mod venstre / counterclockwise)

Højre fremad, venstre baglæns (spin):
ω = 0.021 × (14.3 - (-14.3)) / (2 × 0.0527)
  = 0.021 × 28.6 / 0.1054
  = 5.697 rad/s  (hurtig rotation)

Bemærk konventionen: ωR - ωL positivt → positiv omega → counterclockwise drejning (mod venstre). Det følger standard matematisk konvention, hvor positive vinkler er counterclockwise.

Positionsopdatering
self.x += cos(self.q) * v * dt
self.y += sin(self.q) * v * dt
self.q += omega * dt
```

`self.q` er robotens heading (retning den peger). `cos(q)` og `sin(q)` konverterer den lineære hastighed v til x- og y-komponenter:
```
q = 0 (peger mod højre):
  dx = cos(0) × v × dt = 1.0 × v × dt    (bevæger sig i +x)
  dy = sin(0) × v × dt = 0.0              (ingen y-bevægelse)

q = π/2 (peger opad):
  dx = cos(π/2) × v × dt = 0.0
  dy = sin(π/2) × v × dt = 1.0 × v × dt  (bevæger sig i +y)

q = π/4 (peger 45° op-højre):
  dx = cos(π/4) × v × dt = 0.707 × v × dt
  dy = sin(π/4) × v × dt = 0.707 × v × dt
```

#### Konkret substep-eksempel

Robot ved (0.5, 0.3), heading q = 0 (peger mod højre). Begge hjul kører fremad med 14.3 rad/s.
```
v = 0.021 × (14.3 + 14.3) / 2 = 0.300 m/s
ω = 0.021 × (14.3 - 14.3) / (2 × 0.0527) = 0.0 rad/s

dt = 0.01s:
  x = 0.5 + cos(0) × 0.300 × 0.01 = 0.5 + 0.003 = 0.503
  y = 0.3 + sin(0) × 0.300 × 0.01 = 0.3 + 0.000 = 0.300
  q = 0 + 0 × 0.01 = 0.0
```

Robotten flytter 3mm mod højre per substep. Over 10 substeps (ét kontrolstep): 3cm mod højre.

Nu med drejning — venstre hjul 14.3, højre hjul 7.15:
```
v = 0.021 × (14.3 + 7.15) / 2 = 0.225 m/s
ω = 0.021 × (7.15 - 14.3) / (2 × 0.0527) = -1.424 rad/s  (drejer clockwise)

Substep 0 (q = 0.000):
  x = 0.500 + cos(0.000) × 0.225 × 0.01 = 0.5023
  y = 0.300 + sin(0.000) × 0.225 × 0.01 = 0.3000
  q = 0.000 + (-1.424) × 0.01 = -0.0142

Substep 1 (q = -0.0142):
  x = 0.5023 + cos(-0.0142) × 0.225 × 0.01 = 0.5045
  y = 0.3000 + sin(-0.0142) × 0.225 × 0.01 = 0.2999
  q = -0.0142 + (-1.424) × 0.01 = -0.0285

Substep 2 (q = -0.0285):
  x = 0.5045 + cos(-0.0285) × 0.225 × 0.01 = 0.5068
  y = 0.2999 + sin(-0.0285) × 0.225 × 0.01 = 0.2998
  q = -0.0285 + (-1.424) × 0.01 = -0.0427

...efter 10 substeps:
  x ≈ 0.522, y ≈ 0.298, q ≈ -0.142 rad (-8.1°)
Robotten kurver svagt nedad (clockwise), fordi det venstre hjul kører hurtigere og "skubber" den højre side fremad. Headingen ændrer sig -0.0142 rad per substep, og fordi den opdateres mellem hvert substep, følger positionen en kurve — ikke en lige linje.

Trin 7: Heading wrap
self.q = float((self.q + np.pi) % (2 * np.pi) - np.pi)

Problemet
Heading q er en vinkel i radianer. En fuld cirkel er 2π ≈ 6.283. Hvis robotten drejer konstant clockwise, falder q hvert substep:
q = 0 → -0.5 → -1.0 → -2.0 → -3.0 → -3.14 (= -π)

Hvad sker der ved næste substep? q = -3.3. Det er stadig en gyldig vinkel, men nu har vi to tal der betyder det samme:
-3.3 rad  og  +2.98 rad  er SAMME retning
Fordi en cirkel "wrapper rundt" — hvis du drejer 190° clockwise, er det det samme som 170° counterclockwise. 

Uden wrapping ville q bare vokse og vokse:
q = -10.0   (har drejet næsten 2 fulde omgange)
q = -100.0  (har drejet ~16 omgange)
q = -50000.0 (efter lang simulation)
cos(-50000) og sin(-50000) virker stadig matematisk, men floating-point præcision forværres ved store tal. Og det er umuligt at debugge — hvad betyder q = -50000?


Løsningen: hold q i [-π, +π]
Intervallet [-π, +π] dækker alle mulige retninger præcis én gang:
q = 0      → peger mod højre
q = +π/2   → peger opad
q = +π     → peger mod venstre
q = -π/2   → peger nedad
q = -π     → peger mod venstre (samme som +π)

Formlen trin for trin
self.q = float((self.q + np.pi) % (2 * np.pi) - np.pi)
Lad os tage den i tre dele med et konkret eksempel: q = -3.5 (robotten har drejet lidt forbi -π).

Del 1: Skift intervallet op
self.q + np.pi
-3.5 + 3.14159 = -0.3584
Vi lægger π til, så intervallet [-π, +π] bliver til [0, 2π]. Det gør modulo-operationen nemmere, fordi modulo i Python opfører sig pænest med positive tal.

Del 2: Modulo 2π
(-0.3584) % (2 * np.pi)
= (-0.3584) % 6.2832
= 5.9248
Modulo "wrapper" tallet ind i [0, 2π]. Python's modulo giver altid et positivt resultat når divisoren er positiv, så -0.3584 bliver til 6.2832 - 0.3584 = 5.9248.

Del 3: Skift intervallet ned igen
5.9248 - np.pi
= 5.9248 - 3.14159
= 2.7832
```

Vi trækker π fra igen, så [0, 2π] bliver til [-π, +π]. Resultat: q = 2.7832 rad ≈ 159°.

### Verificering

Originalt: q = -3.5 rad = -200.5°

Det er det samme som at dreje 360° - 200.5° = 159.5° den anden vej.

Resultat: q = 2.7832 rad = 159.5°. ✓ Samme retning, bare udtrykt i [-π, +π].

### Flere eksempler
```
q = -3.5   →  +2.78  (drejet forbi -π, wrapper til positiv side)
q = +4.0   →  -2.28  (drejet forbi +π, wrapper til negativ side)
q = +0.5   →  +0.5   (allerede i [-π, +π], uændret)
q = +3.14  →  +3.14  (præcis π, uændret)
q = -3.14  →  -3.14  (præcis -π, uændret)
q = +6.28  →  ≈ 0.0  (én fuld omgang, tilbage til start)
q = -100.0 →  +2.83  (mange omgange, wrappet til én retning)


### Det samlede flow
NN output: (left_wheel, right_wheel) i [-1, +1]
    ↓ clip (sikkerhedsnet)
    ↓ rate limit (max ±0.15 ændring per step)
actual commands i [-1, +1]
    ↓ × 14.3 rad/s
fysiske hjulhastigheder i [-14.3, +14.3] rad/s
    ↓ motor noise (0 i default)
    ↓ 10× substep loop:
    │   v = R(ωL + ωR)/2        → lineær hastighed
    │   ω = R(ωR - ωL)/(2L)     → rotationshastighed
    │   x += cos(q)·v·dt        → flyt
    │   y += sin(q)·v·dt        → flyt
    │   q += ω·dt               → drej
    ↓ wrap heading til [-π, +π]
robot har ny position og retning