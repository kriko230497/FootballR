Udgangspunkt
Robotten har 8 sensorer. Lad os sige den kører langs top-væggen, så de forreste sensorer ser væggen tæt på, og de bagerste ser ingenting:

Rå afstande (meter):  [0.25, 0.25, 0.12, 0.03, 0.04, 0.15, 0.25, 0.25]
                       S0    S1    S2    S3    S4    S5    S6    S7
                      (bag)  (←)  (↙)  (↙↓) (↘↓)  (↗)   (→)  (bag)

S3 og S4 (de forreste) ser væggen tæt på (3-4 cm). S2 og S5 (diagonale) ser den lidt længere væk. Resten ser ingenting inden for rækkevidde.

Normalisering
distances = np.clip(distances, 0.005, 0.25)
return (distances / 0.25).tolist()
```
```
Normaliseret [0,1]:   [1.00, 1.00, 0.48, 0.12, 0.16, 0.60, 1.00, 1.00]
```

0.12 betyder "noget er meget tæt på" (S3). 1.00 betyder "intet inden for rækkevidde."

### Ind i netværket — første lag

Netværket er en simpel funktion: 8 inputs → 4 hidden neurons → 2 outputs.

Lad os zoome ind på **én enkelt hidden neuron** — neuron h₀. Den har 8 vægte (én per sensor-input) plus én bias:
```
w = [w₀, w₁, w₂, w₃, w₄, w₅, w₆, w₇]    (8 vægte fra weights1-matricen, kolonne 0)
b = bias1[0]                                  (1 bias)
```

Lad os sige evolutionen har fundet disse vægte for h₀:
```
w = [0.1, 0.2, 0.8, 1.5, 1.5, 0.8, 0.2, 0.1]
b = -0.3
```

Bemærk mønsteret: de store vægte (1.5) er på S3 og S4 — de forreste sensorer. Denne neuron "lytter" mest til hvad der er foran robotten.

### Beregningen: vægtet sum
```
z = w₀·x₀ + w₁·x₁ + w₂·x₂ + w₃·x₃ + w₄·x₄ + w₅·x₅ + w₆·x₆ + w₇·x₇ + b
```

Med vores tal:
```
z = 0.1·1.00  +  0.2·1.00  +  0.8·0.48  +  1.5·0.12  +  1.5·0.16  +  0.8·0.60  +  0.2·1.00  +  0.1·1.00  +  (-0.3)
  = 0.10      +  0.20      +  0.384     +  0.18      +  0.24      +  0.48      +  0.20      +  0.10      +  (-0.30)
  = 1.584
```

### Tanh-aktivering
```
h₀ = tanh(1.584) = 0.920
```

Hvad gør tanh? Den squasher ethvert tal til intervallet [-1, +1]:
```
Input z:     -4     -2     -1      0     +1     +2     +4
tanh(z):   -0.999  -0.96  -0.76   0.00  +0.76  +0.96  +0.999
                                    ↑
                           Mest følsom her
```

Visuelt:
```
tanh(z)
  +1 ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─  ← mætning
      ╱
     ╱                          ← stejl zone (følsom)
    ╱
   0 ─────────────────────────
  ╱
 ╱
╱
  -1 ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─  ← mætning
      -3    -2    -1     0     +1    +2    +3
```

Vores z = 1.584 giver 0.920 — tæt på +1, men ikke helt mættet. Neuronen "fyrer kraftigt."

### Hvorfor normalisering er afgørende her

Forestil dig hvad der sker **uden** normalisering. Inputs ville være rå meter-værdier:
```
Uden normalisering:   [0.25, 0.25, 0.12, 0.03, 0.04, 0.15, 0.25, 0.25]
```

Samme vægte:
```
z = 0.1·0.25  +  0.2·0.25  +  0.8·0.12  +  1.5·0.03  +  1.5·0.04  +  0.8·0.15  +  0.2·0.25  +  0.1·0.25  + (-0.3)
  = 0.025     +  0.05      +  0.096     +  0.045     +  0.06      +  0.12      +  0.05      +  0.025     +  (-0.30)
  = 0.171
```
```
tanh(0.171) = 0.170
```

Problemet: z = 0.171 er tæt på 0, hvor tanh er næsten lineær. Neuronen skelner dårligt nok mellem "væg tæt på" og "ingen væg." Med normalisering var z = 1.584 og tanh = 0.920 — et meget stærkere, mere differentieret signal.

For at få samme output uden normalisering, skulle vægtene være ~6× større (f.eks. w₃ = 9.0 i stedet for 1.5). Men evolutionen søger i [-2, 2], så den kan slet ikke nå derhen. Søgerummet er for lille til rå meter-værdier, men passer perfekt til [0, 1]-normaliserede inputs.

### Alle 4 hidden neurons

Den samme beregning sker parallelt for h₁, h₂ og h₃ — bare med deres egne vægte. Lad os sige resultaterne er:
```
h₀ = tanh(1.584) = 0.920    ← "noget er tæt på foran"
h₁ = tanh(-0.85) = -0.691   ← "mere åbent til venstre end højre"
h₂ = tanh(0.32)  = 0.309    ← en kombination vi ikke kan tolke intuitivt
h₃ = tanh(-1.90) = -0.956   ← "bagved er frit"

I kode er det hele bare:
hidden = np.tanh(x @ self.weights1 + self.bias1)
# x shape: (8,), weights1 shape: (8,4), bias1 shape: (4,)
# x @ weights1 = (4,), + bias1 = (4,), tanh → (4,)
# hidden = [0.920, -0.691, 0.309, -0.956]
```

### Andet lag — fra hidden til hjulkommandoer

Nu har vi 4 hidden-værdier. Disse fodres ind i det sidste lag, som har 4×2 = 8 vægte plus 2 biases:
```
                    Venstre hjul    Højre hjul
        h₀ (0.920):    w=+0.5         w=-0.8
        h₁ (-0.691):   w=+1.2         w=+1.2
        h₂ (0.309):    w=+0.3         w=+0.3
        h₃ (-0.956):   w=-0.1         w=+0.2
        bias:           -0.1           +0.1
```

Venstre hjul:
```
z_left = 0.5·0.920 + 1.2·(-0.691) + 0.3·0.309 + (-0.1)·(-0.956) + (-0.1)
       = 0.460 + (-0.829) + 0.093 + 0.096 + (-0.1)
       = -0.280

left_wheel = tanh(-0.280) = -0.273
```

Højre hjul:
```
z_right = (-0.8)·0.920 + 1.2·(-0.691) + 0.3·0.309 + 0.2·(-0.956) + 0.1
        = -0.736 + (-0.829) + 0.093 + (-0.191) + 0.1
        = -1.563

right_wheel = tanh(-1.563) = -0.917
```

### Resultatet
```
left_wheel  = -0.273    (langsomt baglæns)
right_wheel = -0.917    (hurtigt baglæns)
```

Hvad betyder det fysisk? Begge hjul kører baglæns, men det højre hjul kører hurtigere baglæns. Det får robotten til at **bakke og dreje til venstre** — væk fra væggen den detekterede foran sig. Det er præcis den slags undvigeadfærd evolutionen prøver at finde.

### Det fulde flow som oversigt
```
Væg 3cm foran robot
        ↓
Rå sensorafstande [0.25, 0.25, 0.12, 0.03, 0.04, 0.15, 0.25, 0.25]
        ↓  ÷ 0.25
Normaliseret       [1.00, 1.00, 0.48, 0.12, 0.16, 0.60, 1.00, 1.00]
        ↓  × weights1 + bias1, derefter tanh
Hidden neurons     [0.920, -0.691, 0.309, -0.956]
        ↓  × weights2 + bias2, derefter tanh
Hjulkommandoer     [-0.273, -0.917]
        ↓  × max_wheel_speed (14.3)
Fysisk hastighed   [-3.90, -13.11] rad/s
        ↓  rate-limited (max ±0.15 ændring per step)
Faktisk kommando   (afhænger af forrige step)
        ↓  differentialdrev kinematik
Robot bakker og drejer væk fra væggen

# Spørgsmål 1: Er [-2, 2] normalt?
Nej, ikke i traditionelle neurale netværk. I gradient-baseret deep learning (backpropagation) sætter man ingen grænser på vægtene. De starter små (typisk tæt på 0, f.eks. fra en normalfordeling med std ~0.01) og gradient descent skubber dem derhen, hvor de skal være. Nogle vægte ender måske på 0.003, andre på -4.7 — der er ingen hard bounds.

Grunden til at vi bruger bounds her er at evolutionære algoritmer kræver det. EA'en skal vide, hvilket rum den søger i. Når den initialiserer en tilfældig population, trækker den uniformt fra [-2, 2]. Når den muterer, reflekterer den værdier tilbage inden for [-2, 2]. Uden bounds ville søgerummet være uendeligt, og EA'en ville spilde tid på at udforske meningsløse regioner (f.eks. vægte på ±1000, hvor tanh er fuldstændig mættet og ufølsom).

Valget af netop 2.0 er en afvejning. Med tanh-aktivering giver et input på ±2 et output på ±0.96 — tæt på mætning men ikke helt. Så [-2, 2] dækker hele det "nyttige" område af tanh. Hvis man valgte [-0.5, 0.5], ville netværket kun kunne producere svage signaler. Hvis man valgte [-10, 10], ville søgerummet være unødigt stort, og evolutionen ville bruge mange generationer på at finde de relevante værdier.

L2-regulariseringen (l2_lambda = 0.001) hjælper yderligere ved at foretrække små vægte, så populationen ikke klumper sig op mod ±2-grænserne.


# Spørgsmål 2: Hvad sker der med tanh-outputtet?
Tanh-outputtet er ikke direkte motorhastigheden. Det gennemgår flere transformationer. Lad os følge tallet -0.917 (højre hjul) hele vejen:
Trin 1 — NN output: tanh giver -0.917. Det er bare et tal i [-1, +1].

Trin 2 — Gem som kommando:
robot.right_wheel = -0.917
Det er det neurale netværks ønske. Men det er ikke hvad der faktisk sker endnu.

Trin 3 — Rate limiting: Lad os sige at forrige step var right_wheel_actual = 0.0 (robotten stod stille). NN'et vil pludselig have -0.917, men:
dr = clip(-0.917 - 0.0, -0.15, +0.15) = -0.15
right_wheel_actual = 0.0 + (-0.15) = -0.15
Robotten kan kun ændre med ±0.15 per step. Så den faktiske kommando er bare -0.15, ikke -0.917. Næste step bliver -0.30, så -0.45, osv. Det tager ~6 steps at nå -0.917.

Trin 4 — Skalering til fysisk hastighed:
right_cmd = -0.15 × 14.3 = -2.145 rad/s
Nu er det en fysisk hjulhastighed i radianer per sekund.

Trin 5 — Kinematik (i substeps):
v = R × (left_cmd + right_cmd) / 2      # lineær hastighed (m/s)
omega = R × (right_cmd - left_cmd) / (2L) # rotationshastighed (rad/s)
```

Disse bruges til at opdatere robotens position og retning.

Så kæden er:
```
tanh output (-0.917)        ← "ønske" i [-1, +1], dimensionsløst
    ↓ rate limiting
actual command (-0.15)      ← begrænset ændring, stadig dimensionsløst
    ↓ × 14.3
fysisk hastighed (-2.145)   ← rad/s, faktisk hjulrotation
    ↓ kinematik
robotbevægelse              ← meter og radianer


