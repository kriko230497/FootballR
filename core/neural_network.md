# forward:
def forward(self, sensor_readings):
    x = np.array(sensor_readings)
    hidden = np.tanh(x @ self.weights1 + self.bias1)
    output = np.tanh(hidden @ self.weights2 + self.bias2)
    return output[0], output[1]
```

Kun 4 linjer kode, men der sker meget. Lad os tage det helt ned på tal-niveau.

---

### Udgangspunkt

Netværket er 8 → 4 → 2. Det betyder:
```
weights1: (8, 4) matrice — 32 tal
bias1:    (4,) vektor    — 4 tal
weights2: (4, 2) matrice — 8 tal
bias2:    (2,) vektor    — 2 tal
                    Total: 46 tal
```

Lad os sige evolutionen har fundet disse vægte:
```
weights1 (8×4):
              h₀     h₁     h₂     h₃
    S0:    [ 0.10, -0.30,  0.50,  0.20]
    S1:    [ 0.20,  0.80, -0.10,  0.40]
    S2:    [ 0.80,  1.20,  0.30, -0.50]
    S3:    [ 1.50,  0.60, -0.80,  0.10]
    S4:    [ 1.50, -0.60,  0.80,  0.10]
    S5:    [ 0.80, -1.20, -0.30, -0.50]
    S6:    [ 0.20, -0.80,  0.10,  0.40]
    S7:    [ 0.10,  0.30, -0.50,  0.20]

bias1:     [-0.30,  0.10, -0.20,  0.00]

weights2 (4×2):
              Left   Right
    h₀:    [ 0.50, -0.80]
    h₁:    [ 1.20,  0.30]
    h₂:    [-0.40,  0.40]
    h₃:    [ 0.60,  0.60]

bias2:     [-0.10,  0.10]
```

Og sensorerne giver disse readings (robot nær top-væggen):
```
x = [1.00, 1.00, 0.48, 0.12, 0.16, 0.60, 1.00, 1.00]
     S0    S1    S2    S3    S4    S5    S6    S7
    (bag) (←)   (↙)  (front)(front)(↗)  (→)  (bag)

S3 = 0.12 og S4 = 0.16 — noget er tæt på foran.


Linje 1: Konverter til numpy array
x = np.array(sensor_readings)
```

Fra Python-liste til numpy array. Nødvendigt for `@`-operatoren (matrixmultiplikation).
```
x = [1.00, 1.00, 0.48, 0.12, 0.16, 0.60, 1.00, 1.00]
     shape: (8,)

Linje 2: Første lag
hidden = np.tanh(x @ self.weights1 + self.bias1)
```

Der sker tre ting her: matrixmultiplikation, bias-addition, og tanh. Lad os tage dem separat.

#### Del A: x @ weights1

`@` er matrixmultiplikation. Med x shape (8,) og weights1 shape (8, 4) får vi output shape (4,) — én værdi per hidden neuron.

For hidden neuron h₀ (første kolonne i weights1):
```
z₀ = S0·w₀₀ + S1·w₁₀ + S2·w₂₀ + S3·w₃₀ + S4·w₄₀ + S5·w₅₀ + S6·w₆₀ + S7·w₇₀
```

Med tal:
```
z₀ = 1.00·0.10 + 1.00·0.20 + 0.48·0.80 + 0.12·1.50 + 0.16·1.50 + 0.60·0.80 + 1.00·0.20 + 1.00·0.10
   = 0.10      + 0.20      + 0.384     + 0.18      + 0.24      + 0.48      + 0.20      + 0.10
   = 1.884
```

Hvad skete der her? Hver sensor blev ganget med sin vægt, og det hele blev summeret. Sensorerne med **store vægte** (S3 og S4 har w = 1.50) dominerer summen. Men fordi S3 = 0.12 (noget tæt på), bidrager den kun 0.12 × 1.50 = 0.18. Hvis S3 var 1.0 (intet tæt på), ville bidraget være 1.50 — meget større.

Intuitivt: h₀ har lært at "lytte" til de forreste sensorer. Når de er lave (noget tæt på), trækker de summen ned. Når de er høje (frit), skubber de summen op.

Samme beregning for de andre tre hidden neurons:
```
z₁ = 1.00·(-0.30) + 1.00·0.80 + 0.48·1.20 + 0.12·0.60 + 0.16·(-0.60) + 0.60·(-1.20) + 1.00·(-0.80) + 1.00·0.30
   = -0.30 + 0.80 + 0.576 + 0.072 + (-0.096) + (-0.72) + (-0.80) + 0.30
   = -0.168
```
```
z₂ = 1.00·0.50 + 1.00·(-0.10) + 0.48·0.30 + 0.12·(-0.80) + 0.16·0.80 + 0.60·(-0.30) + 1.00·0.10 + 1.00·(-0.50)
   = 0.50 + (-0.10) + 0.144 + (-0.096) + 0.128 + (-0.18) + 0.10 + (-0.50)
   = -0.004
```
```
z₃ = 1.00·0.20 + 1.00·0.40 + 0.48·(-0.50) + 0.12·0.10 + 0.16·0.10 + 0.60·(-0.50) + 1.00·0.40 + 1.00·0.20
   = 0.20 + 0.40 + (-0.24) + 0.012 + 0.016 + (-0.30) + 0.40 + 0.20
   = 0.688
```

Resultat af matrixmultiplikation:
```
x @ weights1 = [1.884, -0.168, -0.004, 0.688]

Del B: + bias1
x @ weights1 + self.bias1
```
```
[1.884, -0.168, -0.004, 0.688] + [-0.30, 0.10, -0.20, 0.00]
= [1.584, -0.068, -0.204, 0.688]

Bias forskyder hele summen op eller ned. For h₀ trækker bias -0.30 fra, så neuronen kræver et stærkere signal for at "aktivere". Det er som en tærskel — uden bias ville h₀ altid give positivt output, fordi sensorinputs er ikke-negative. Bias giver netværket mulighed for at sætte grænsen for hvornår en neuron "fyrer."
Tænk på det sådan: uden bias er spørgsmålet "er den vægtede sum positiv?" Med bias = -0.30 er spørgsmålet "er den vægtede sum over 0.30?" Det giver mere kontrol.

Del C: tanh()
np.tanh([1.584, -0.068, -0.204, 0.688])
```
```
h₀ = tanh(1.584)  = 0.920    ← stærkt positivt (tæt på +1)
h₁ = tanh(-0.068) = -0.068   ← svagt negativt (næsten 0, lineært område)
h₂ = tanh(-0.204) = -0.201   ← svagt negativt
h₃ = tanh(0.688)  = 0.596    ← moderat positivt
```

Bemærk forskellen: h₀'s input var 1.584 og output blev 0.920 — tanh komprimerede det. h₁'s input var -0.068 og output blev -0.068 — næsten identisk, fordi tanh er næsten lineær nær 0.
```
hidden = [0.920, -0.068, -0.201, 0.596]
          shape: (4,)


Linje 3: Andet lag
output = np.tanh(hidden @ self.weights2 + self.bias2)
```

Præcis samme struktur som første lag, bare med hidden (4,) i stedet for x (8,), og weights2 (4, 2) i stedet for weights1 (8, 4).

#### Del A: hidden @ weights2

For venstre hjul (første kolonne i weights2):
```
z_left = h₀·w₀₀ + h₁·w₁₀ + h₂·w₂₀ + h₃·w₃₀
       = 0.920·0.50 + (-0.068)·1.20 + (-0.201)·(-0.40) + 0.596·0.60
       = 0.460     + (-0.082)      + 0.080              + 0.358
       = 0.816
```

For højre hjul (anden kolonne):
```
z_right = h₀·w₀₁ + h₁·w₁₁ + h₂·w₂₁ + h₃·w₃₁
        = 0.920·(-0.80) + (-0.068)·0.30 + (-0.201)·0.40 + 0.596·0.60
        = -0.736        + (-0.020)      + (-0.080)       + 0.358
        = -0.479
```

#### Del B: + bias2
```
[0.816, -0.479] + [-0.10, 0.10]
= [0.716, -0.379]
```

#### Del C: tanh()
```
left  = tanh(0.716)  = 0.614
right = tanh(-0.379) = -0.362

Linje 4: Returner
return output[0], output[1]
# return 0.614, -0.362
```

To tal. Venstre hjul: +0.614 (fremad, moderat fart). Højre hjul: -0.362 (baglæns, langsom).

Resultatet: robotten drejer mod højre, fordi venstre hjul kører fremad og højre kører baglæns. Den svinger væk fra det, den detekterede foran sig. Præcis den adfærd evolutionen belønner.

---

### Hvad lærte netværket?

Kig på vægtmønstrene. I weights1, kolonne h₀:
```
S0: 0.10  S1: 0.20  S2: 0.80  S3: 1.50  S4: 1.50  S5: 0.80  S6: 0.20  S7: 0.10
(bag)     (←)       (↙)      (front)   (front)    (↗)       (→)       (bag)
```

h₀ har store vægte på de forreste sensorer og små på de bagerste. Den er en **"er der noget foran mig?"**-neuron.

I weights1, kolonne h₁:
```
S0: -0.30  S1: 0.80  S2: 1.20  S3: 0.60  S4: -0.60  S5: -1.20  S6: -0.80  S7: 0.30

Positive vægte på venstre side (S1, S2), negative på højre side (S4, S5, S6). Den er en "er der mere frit til venstre eller højre?"-neuron. Hvis venstre-sensorerne er høje (frit) og højre-sensorerne er lave (blokeret), giver h₁ positivt output.
Og i weights2 sender h₁ sit output med vægt +1.20 til venstre hjul og +0.30 til højre. Så når h₁ er positiv (mere frit til venstre), kører venstre hjul hurtigere — hvilket drejer robotten mod højre, væk fra den åbne side. Det lyder forkert, men det er fordi h₁'s fortegn afhænger af den specifikke situation.
Pointen er: evolutionen har ikke designet disse fortolkninger bevidst. Den prøvede tilfældige vægte, scorede dem, og avlede de bedste videre. Over 30 generationer opstod vægtmønstre der tilfældigvis fungerer som "foran-detektor" og "venstre-højre-sammenligner." Det er emergent adfærd — strukturen kom fra selektion, ikke fra programmering.


# set_weights()
Evolutionsalgoritmen kender ikke til matricer, lag eller neurale netværk. Den arbejder bare med en flad liste af 46 tal. set_weights tager den liste og skærer den op i de rigtige former.

---

### Hvad EA'en ser

EA'en har en population af individer. Hvert individ er bare en 1D-vektor:
```
individ = [0.31, -1.72, 0.05, ..., -0.88, 0.44]    ← 46 tal i [-2, 2]
```

EA'en ved intet om hvad disse tal betyder. Den prøver forskellige kombinationer, scorer dem, og avler de bedste videre. For EA'en er position 0 og position 45 bare "gen nummer 0" og "gen nummer 45."

---

### Hvad set_weights gør

Den tager de 46 tal og pakker dem ud i rækkefølge:
```
flat_weights:
[0.31, -1.72, 0.05, 0.88, ..., -0.44, 0.12, ..., 0.77, -0.33, 0.50, -0.10]
|____________________________________________|  |_________|  |_________|  |___|
              de første 32                      næste 4       næste 8     sidste 2
              → weights1 (8×4)                  → bias1 (4)   → weights2  → bias2
                                                               (4×2)       (2)
```

Lad os følge det med konkrete tal. Forestil dig at de 46 tal er:
```
index:  0     1     2     3     4     5     6     7     8    ...   31
value: [0.10, 0.20, 0.80, 1.50, -0.30, 0.80, 1.20, 0.60, 0.50, ... 0.20]

Koden:
def set_weights(self, flat_weights):
    flat_weights = np.array(flat_weights, dtype=float)
    expected = self.get_num_weights()
    if len(flat_weights) != expected:
        raise ValueError(...)

    idx = 0

    size1 = self.input_size * self.hidden_size    # 8 × 4 = 32
    self.weights1 = flat_weights[idx:idx + size1].reshape(self.input_size, self.hidden_size)
    idx += size1                                   # idx = 32

    self.bias1 = flat_weights[idx:idx + self.hidden_size]
    idx += self.hidden_size                        # idx = 36

    size2 = self.hidden_size * self.output_size    # 4 × 2 = 8
    self.weights2 = flat_weights[idx:idx + size2].reshape(self.hidden_size, self.output_size)
    idx += size2                                   # idx = 44

    self.bias2 = flat_weights[idx:idx + self.output_size]
                                                   # idx = 46

Trin 1: Validering
flat_weights = np.array(flat_weights, dtype=float)
expected = self.get_num_weights()    # 8×4 + 4 + 4×2 + 2 = 46
if len(flat_weights) != expected:
    raise ValueError(...)
Konverter til numpy array og tjek at der er præcis 46 tal. Hvis EA'en ved en fejl sendte 45 eller 47 tal, fanger vi det her i stedet for at få mystiske fejl senere i forward().

Trin 2: Udpak weights1
idx = 0
size1 = self.input_size * self.hidden_size    # 8 × 4 = 32
self.weights1 = flat_weights[idx:idx + size1].reshape(self.input_size, self.hidden_size)
idx += size1
```

`flat_weights[0:32]` tager de første 32 tal. Det er en flad 1D-vektor:
```
[0.10, 0.20, 0.80, 1.50, -0.30, 0.80, 1.20, 0.60, 0.50, ..., 0.20]
 ↑                                                                ↑
 index 0                                                     index 31
```

`.reshape(8, 4)` folder den om til en 8×4 matrice:
```
               h₀     h₁     h₂     h₃
    S0:    [ 0.10, -0.30,  0.50,  0.20]     ← flat[0:4]
    S1:    [ 0.20,  0.80, -0.10,  0.40]     ← flat[4:8]
    S2:    [ 0.80,  1.20,  0.30, -0.50]     ← flat[8:12]
    S3:    [ 1.50,  0.60, -0.80,  0.10]     ← flat[12:16]
    S4:    [ 1.50, -0.60,  0.80,  0.10]     ← flat[16:20]
    S5:    [ 0.80, -1.20, -0.30, -0.50]     ← flat[20:24]
    S6:    [ 0.20, -0.80,  0.10,  0.40]     ← flat[24:28]
    S7:    [ 0.10,  0.30, -0.50,  0.20]     ← flat[28:32]

Reshape fylder rækkerne op fra venstre mod højre, oppefra og ned. De første 4 tal bliver til første række (S0's vægte til alle 4 hidden neurons), de næste 4 tal bliver til anden række (S1's vægte), osv.
idx rykker frem til 32 — nu ved vi hvor de næste parametre starter.

Trin 3: Udpak bias1
self.bias1 = flat_weights[idx:idx + self.hidden_size]    # flat[32:36]
idx += self.hidden_size                                   # idx = 36
```

Bare de næste 4 tal, ingen reshape nødvendig — bias er allerede 1D:
```
bias1 = [-0.30, 0.10, -0.20, 0.00]     ← flat[32:36]
          b₀     b₁     b₂    b₃

osv.

### Hele udpakningen visuelt
```
flat_weights (46 tal):
┌─────────────────────────────┬──────────┬───────────────────┬──────┐
│          weights1           │  bias1   │     weights2      │bias2 │
│         32 tal              │  4 tal   │      8 tal        │2 tal │
│       index 0-31            │ 32-35    │     36-43         │44-45 │
└─────────────────────────────┴──────────┴───────────────────┴──────┘
              ↓                    ↓              ↓              ↓
         (8,4) matrice         (4,) vektor   (4,2) matrice   (2,) vektor


