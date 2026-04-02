# def _reflect_bounds(x, low, high):
    if low >= high:
        raise ValueError("low must be < high")
    width = high - low
    y = (x - low) % (2 * width)
    y = np.where(y > width, 2 * width - y, y)
    return low + y

Lad os tage den linje for linje med low = -2, high = 2, width = 4.

Trin 1: Skift ned til 0
y = (x - low) % (2 * width)
```

`x - low` forskyder hele intervallet så den nedre grænse er 0:
```
x = 2.3  →  x - (-2) = 4.3
x = -2.7 →  x - (-2) = -0.7
x = 5.0  →  x - (-2) = 7.0

Nu arbejder vi i intervallet [0, 4] i stedet for [-2, 2].

Trin 2: Modulo 2×width
y = (x - low) % (2 * width)    # % 8
```

`2 * width = 8` fordi en fuld "bounce-cyklus" er: gå op til grænsen (4), bounce tilbage til bunden (4) = 8 i alt.

Tænk på det som en bold der bouncer mellem gulv og loft i en korridor der er 4 meter høj:
```
Loft (4) ─ ─ ─ ─ ─ ─ ─ ─ ─
          ╲      ╱╲      ╱
           ╲    ╱  ╲    ╱
            ╲  ╱    ╲  ╱
             ╲╱      ╲╱
Gulv (0) ─ ─ ─ ─ ─ ─ ─ ─ ─
          0  4  8  12  16
```

Bolden starter ved 0, rammer loftet ved 4, bouncer ned til 0 ved 8, op igen ved 12, osv. Perioden er 8.

Modulo 8 folder enhver position ind i den første periode [0, 8):
```
4.3 % 8 = 4.3    (allerede i [0, 8))
-0.7 % 8 = 7.3   (Python: -0.7 + 8 = 7.3)
7.0 % 8 = 7.0
15.0 % 8 = 7.0

Trin 3: Reflekter den øvre halvdel
y = np.where(y > width, 2 * width - y, y)
```

Nu er y i [0, 8). Vi skal folde den ned til [0, 4]:
```
y ∈ [0, 4]:  beholdes (på vej op mod loftet)
y ∈ (4, 8):  reflekteres (på vej ned fra loftet)
```

Refleksionen er `2 × width - y = 8 - y`:
```
y = 4.3  →  y > 4  →  8 - 4.3 = 3.7
y = 7.3  →  y > 4  →  8 - 7.3 = 0.7
y = 7.0  →  y > 4  →  8 - 7.0 = 1.0
y = 2.0  →  y ≤ 4  →  2.0 (uændret)

Trin 4: Skift op igen
return low + y
```

Forskyd tilbage fra [0, 4] til [-2, 2]:
```
y = 3.7  →  -2 + 3.7 = 1.7
y = 0.7  →  -2 + 0.7 = -1.3
y = 1.0  →  -2 + 1.0 = -1.0
y = 2.0  →  -2 + 2.0 = 0.0
```

---

### Fulde eksempler
```
x = 2.3   →  0.3 over grænsen  →  bouncer til 1.7
x = 2.7   →  0.7 over grænsen  →  bouncer til 1.3
x = -2.5  →  0.5 under grænsen →  bouncer til -1.5
x = 5.0   →  3.0 over grænsen  →  bouncer til -1.0
x = -6.0  →  4.0 under grænsen →  bouncer til 2.0 → 2.0 (præcis grænsen)
x = 0.5   →  inden for [-2, 2] →  0.5 (uændret)
```

Visuelt for de første tre:
```
         -2              0              +2
          |              |              |
  x=-2.5  ●→ bouncer →  ●              |         resultat: -1.5
          |              |       ●←bounce←●  x=2.3  resultat: 1.7
          |              |    ●←bounce←←←●  x=2.7  resultat: 1.3
```

---

### Hvad med store oversving?

Hvis en mutation skubber en vægt fra 1.8 til 5.0 (en vild mutation):
```
x = 5.0
x - low = 5.0 - (-2) = 7.0
y = 7.0 % 8 = 7.0          (inden for [0, 8))
y > 4? ja → 8 - 7.0 = 1.0  (reflekteret)
resultat = -2 + 1.0 = -1.0
```

Bolden fløj 3.0 over den øvre grænse, bouncede fra loftet, og landede ved -1.0. Den har bouncet hele vejen ned og næsten ramt gulvet.

Endnu vildere — x = 11.0:
```
x - low = 11.0 - (-2) = 13.0
y = 13.0 % 8 = 5.0
y > 4? ja → 8 - 5.0 = 3.0
resultat = -2 + 3.0 = 1.0


# initialize_population()
def initialize_population(self, num_weights):
    low, high = self.config.bounds    # (-2.0, 2.0)
    self.population = np.random.uniform(
        low, high,
        size=(self.config.population_size, num_weights)
    )
    self.fitness_values = np.full(self.config.population_size, float('-inf'))

Linje 1: Hent bounds
low, high = self.config.bounds    # (-2.0, 2.0)

Linje 2: Generer tilfældig population
self.population = np.random.uniform(
    low, high,
    size=(self.config.population_size, num_weights)
)
```

`np.random.uniform(-2.0, 2.0, size=(30, 46))` genererer en 2D matrice med 30 rækker og 46 kolonner, hvor hvert tal er trukket uniformt tilfældigt fra intervallet [-2, 2]:
```
population (30 × 46):

             gen0    gen1    gen2    gen3   ...   gen45
individ 0: [ 0.31,  -1.72,   0.05,  0.88,  ...,  -0.44]
individ 1: [-0.95,   1.33,  -0.67,  0.12,  ...,   1.87]
individ 2: [ 1.54,  -0.28,   1.91, -1.45,  ...,   0.33]
    ...
individ 29:[-0.11,   0.77,  -1.88,  0.54,  ...,  -1.22]

gen0 = vægt0 etc.

Hver række er ét individ — et komplet sæt af 46 neurale netværksvægte. Hver kolonne er ét gen — den samme parameter-position på tværs af alle individer.
Uniformt trukket betyder at hvert tal har lige stor sandsynlighed for at lande hvor som helst i [-2, 2]. Ingen bias mod 0 eller mod grænserne. Hele søgerummet dækkes jævnt fra starten.

self.fitness_values = np.full(self.config.population_size, float('-inf'))
```

`np.full(30, -inf)` laver en 1D vektor med 30 elementer, alle sat til minus uendelig:
```
fitness_values = [-inf, -inf, -inf, ..., -inf]    (30 elementer)
```

Minus uendelig betyder "ikke evalueret endnu." Det sikrer at ethvert rigtigt fitness-score (selv 0.001) er bedre end en uberegnet. Uden dette ville default-værdien 0.0 fejlagtigt se ud som et ok resultat.

---

### Hvad populationen faktisk er

Lad os zoome ind på individ 0:
```
individ 0: [0.31, -1.72, 0.05, 0.88, ..., -0.44]
```

Disse 46 tal er et komplet neuralt netværk. Når `set_weights` udpakker dem:
```
[0.31, -1.72, 0.05, 0.88, ...]
 ↓
weights1 (8×4):  de første 32 tal → hvordan sensorer kobles til hidden
bias1 (4):       de næste 4 tal   → tærskler for hidden neurons
weights2 (4×2):  de næste 8 tal   → hvordan hidden kobles til hjul
bias2 (2):       de sidste 2 tal  → tærskler for hjuloutput
```

Ved generation 0 er alle disse vægte tilfældige. Robotten med disse vægte vil opføre sig **fuldstændig tilfældigt** — den har ingen ide om hvordan man undgår vægge. Nogle robotter kører tilfældigvis lidt bedre end andre (overlever lidt længere, kører lidt mere lige), og det er nok til at evolutionen kan begynde at selektere.

---

### Størrelsen af søgerummet

Hvert gen kan tage enhver værdi i [-2, 2] (kontinuert). Med 46 dimensioner er søgerummet et 46-dimensionelt hyperkube med sidelængde 4. Det er et enormt rum — men populationen starter med 30 tilfældige punkter spredt jævnt ud i det.

Visuelt i 2D (forestil dig de andre 44 dimensioner):
```
    +2 ┌─────────────────────┐
       │  ●      ●           │
       │       ●     ●    ●  │
       │  ●              ●   │
       │     ●    ●          │
       │  ●     ●      ●    │
    gen1│       ●   ●        │
       │  ●          ●   ●  │
       │     ●   ●          │
       │  ●        ●     ●  │
       │      ●         ●   │
    -2 └─────────────────────┘
       -2        gen0        +2

30 punkter i 46 dimensioner dækker næsten ingenting af det totale rum. Men evolutionen behøver ikke dække alt — den skal bare finde ét punkt i nærheden af en god løsning, og så finpudser crossover og mutation derfra over de næste 30 generationer

# evaluate_population()
def evaluate_population(self, fitness_func):
        for i in range(self.config.population_size):
            self.fitness_values[i] = fitness_func(self.population[i])
            self.total_evaluations += 1

        best_idx = np.argmax(self.fitness_values)
        if self.fitness_values[best_idx] > self.best_fitness:
            self.best_fitness = self.fitness_values[best_idx]
            self.best_individual = self.population[best_idx].copy()

Evaluates every individual by calling the fitness function (which internally runs 5 simulation trials and averages the scores). After evaluation, updates the global best if any individual beats the previous record. The .copy() is critical — without it, best_individual would be a reference to the population row, which gets overwritten in the next generation.

# tournament_selection()
def tournament_selection(self):
        indices = np.random.choice(
            self.config.population_size,
            size=self.config.tournament_size,  # 3
            replace=False
        )
        tournament_fitness = self.fitness_values[indices]
        winner_idx = indices[np.argmax(tournament_fitness)]
        return self.population[winner_idx].copy()
Pick 3 random individuals (without replacement), compare their fitness values, and return a copy of the fittest. This is a moderate selection pressure — the best individual in any random group of 3 gets selected, but it's not as extreme as always picking the global best (which would kill diversity).

# crossover()
def crossover(self, parent1, parent2):
        if np.random.random() > self.config.crossover_rate:
            return parent1.copy(), parent2.copy()

        mask = np.random.random(len(parent1)) < 0.5
        child1 = np.where(mask, parent1, parent2)
        child2 = np.where(mask, parent2, parent1)
        return child1, child2

Linje 1: Skal vi overhovedet krydse?
if np.random.random() > self.config.crossover_rate:
    return parent1.copy(), parent2.copy()
np.random.random() giver et tilfældigt tal i [0, 1). crossover_rate er 0.8.

tilfældigt tal = 0.65  →  0.65 > 0.8? nej  →  kryds!
tilfældigt tal = 0.92  →  0.92 > 0.8? ja   →  returner kopier uden ændring
80% af tiden krydser vi. 20% af tiden returnerer vi forældrene direkte som børn — uændrede kopier. Det bevarer nogle gode løsninger intakte, fordi crossover kan ødelægge en velfungerende kombination af vægte.
.copy() er vigtigt. Uden det ville børnene være referencer til forældrene, og mutation senere ville ændre forældrene i populationen. Med copy er børnene uafhængige.

Linje 2: Lav en tilfældig maske
mask = np.random.random(len(parent1)) < 0.5
```

Genererer 46 tilfældige tal i [0, 1) og tjekker om hvert er under 0.5. Resultatet er en boolean-vektor:
```
tilfældige tal: [0.23, 0.81, 0.44, 0.67, 0.12, 0.55, 0.91, ...]
maske:          [True, False, True, False, True, False, False, ...]
Hvert gen har 50/50 chance for True eller False. Det er som at flippe en mønt for hvert gen: "skal dette gen komme fra forælder 1 eller forælder 2?"

Linje 3-4: Lav to børn
child1 = np.where(mask, parent1, parent2)
child2 = np.where(mask, parent2, parent1)
```

`np.where(mask, A, B)` vælger fra A hvor mask er True, og fra B hvor mask er False. Børnene er **hinandens spejlbilleder** — hvad den ene får fra forælder 1, får den anden fra forælder 2.

Lad os se det med konkrete tal. Forældrene (kun 8 gener vist for overskuelighed):
```
parent1: [ 0.50, -1.20,  0.80,  1.50, -0.30,  0.90,  0.10, -0.70]
parent2: [-0.80,  0.60, -0.40,  0.20,  1.10, -0.50,  1.80,  0.30]
mask:    [ True, False,  True, False,  True, False, False,  True]
```

For child1 — tag fra parent1 hvor mask er True, ellers fra parent2:
```
child1:  [ 0.50,  0.60,  0.80,  0.20, -0.30, -0.50,  1.80, -0.70]
           ↑p1    ↑p2    ↑p1    ↑p2    ↑p1    ↑p2    ↑p2    ↑p1
```

For child2 — det omvendte, tag fra parent2 hvor mask er True, ellers fra parent1:
```
child2:  [-0.80, -1.20, -0.40,  1.50,  1.10,  0.90,  0.10,  0.30]
           ↑p2    ↑p1    ↑p2    ↑p1    ↑p2    ↑p1    ↑p1    ↑p2
```

Visuelt:
```
parent1: [ 0.50│-1.20│ 0.80│ 1.50│-0.30│ 0.90│ 0.10│-0.70]
               ╲     ╱     ╲     ╱     ╲     ╱     ╱     ╲
                ╳     ╳     ╳     ╳     ╳     ╳     ╳     ╳
               ╱     ╲     ╱     ╲     ╱     ╲     ╲     ╱
parent2: [-0.80│ 0.60│-0.40│ 0.20│ 1.10│-0.50│ 1.80│ 0.30]

child1:  [ 0.50│ 0.60│ 0.80│ 0.20│-0.30│-0.50│ 1.80│-0.70]
child2:  [-0.80│-1.20│-0.40│ 1.50│ 1.10│ 0.90│ 0.10│ 0.30]
```

Bemærk: intet gen er nyt. Hvert gen i børnene kommer fra en af forældrene. Crossover **skaber ikke nye værdier** — det **kombinerer** eksisterende. Nye værdier kommer fra mutation bagefter.

---

### Hvorfor dette hjælper

Forestil dig to forældre der begge er ok men af forskellige grunde:
```
parent1: God til at undgå vægge foran (weights1 for S3, S4 er veltunet)
         Dårlig til at dreje jævnt (weights2 er suboptimale)

parent2: Dårlig til at undgå vægge (weights1 er tilfældige)
         God til at dreje jævnt (weights2 er veltunet)
```

Crossover kan producere et barn der arver de gode weights1 fra parent1 **og** de gode weights2 fra parent2 — bedre end begge forældre. Det er hele ideen bag crossover: kombiner styrkerne fra to individer.

Men det kan også gå galt. Måske fungerer parent1's weights1 kun *fordi* de samarbejder med parent1's specifikke bias1. Hvis barnet får weights1 fra parent1 men bias1 fra parent2, falder det hele fra hinanden. Det er derfor crossover_rate ikke er 100% — de 20% uændrede kopier bevarer velafprøvede kombinationer.

---

### Uniform vs. single-point crossover

Denne metode er **uniform crossover** — hvert gen flippes uafhængigt. Alternativet er **single-point crossover**:
```
Single-point (ét klip):
parent1: [AAAAAAA|AAAAAAA]
parent2: [BBBBBBB|BBBBBBB]
                 ↑ klip her
child1:  [AAAAAAA|BBBBBBB]
child2:  [BBBBBBB|AAAAAAA]

Uniform (møntflip per gen):
parent1: [A A A A A A A A]
parent2: [B B B B B B B B]
child1:  [A B A B A B B A]    ← tilfældig blanding
child2:  [B A B A B A A B]

# mutate()
def mutate(self, individual):
    mutated = individual.copy()
    mutation_mask = np.random.random(len(individual)) < self.config.mutation_rate
    noise = np.random.normal(0, self.config.mutation_scale, len(individual))
    mutated[mutation_mask] += noise[mutation_mask]
    low, high = self.config.bounds
    mutated = _reflect_bounds(mutated, low, high)
    return mutated
Crossover kombinerer eksisterende værdier. Mutation skaber nye værdier der aldrig har eksisteret i populationen. Uden mutation ville evolutionen kun kunne rekombinere det den startede med — den ville aldrig opdage nye regioner af søgerummet.

Linje 1: Kopier individet
mutated = individual.copy()
Arbejd på en kopi, ikke originalen. Originalen kan være en elite der skal bevares uændret, eller en forælder der skal bruges igen til næste crossover. Uden copy ville vi ændre det originale individ i populationen.

Linje 2: Vælg hvilke gener der muteres
mutation_mask = np.random.random(len(individual)) < self.config.mutation_rate
```

`mutation_rate = 0.1`, altså 10% chance per gen. Generer 46 tilfældige tal og tjek om hvert er under 0.1:
```
tilfældige: [0.83, 0.04, 0.72, 0.55, 0.09, 0.31, 0.88, 0.07, ..., 0.62]
mask:       [False, True, False, False, True, False, False, True, ..., False]
```

I dette tilfælde blev gen 1, 4 og 7 valgt til mutation. Med 46 gener og 10% rate muteres **i gennemsnit 4.6 gener** per individ. Men det varierer — nogle gange 2, andre gange 8. Det er stokastisk.
```
Sandsynligheder (binomialfordeling):
0 gener muteret:  0.6%   (sjældent)
1-2 gener:        7.4%
3-4 gener:       27.1%
4-5 gener:       31.7%   ← mest sandsynligt
6-7 gener:       21.7%
8-9 gener:        9.0%
10+ gener:        2.5%   (sjældent)

Linje 3: Generer støj for alle gener
noise = np.random.normal(0, self.config.mutation_scale, len(individual))
```

`mutation_scale = 0.3`. Trækker 46 tal fra en normalfordeling med middelværdi 0 og standardafvigelse 0.3:
```
noise: [0.12, -0.45, 0.08, -0.02, 0.71, -0.28, 0.03, -0.55, ..., 0.19]
```

De fleste værdier er tæt på 0, men nogle er større. Fordelingen:
```
│                ████
│              ████████
│            ████████████
│          ████████████████
│        ████████████████████
│     █████████████████████████
│  ██████████████████████████████
└─────────────────────────────────
  -0.9  -0.6  -0.3   0   0.3  0.6  0.9

68% af noise er i [-0.3, +0.3]
95% af noise er i [-0.6, +0.6]
99.7% af noise er i [-0.9, +0.9]

Bemærk at støj genereres for alle 46 gener, selvom de fleste ikke bruges. Det er lidt spildagtigt men simpelt. Alternativet ville være at først tælle hvor mange gener der muteres, og kun generere støj for dem — mere effektivt men mere kode.
(MÅSKE ÆNDRE??)

Linje 4: Anvend støj kun på valgte gener
mutated[mutation_mask] += noise[mutation_mask]
```

Her sker den faktiske mutation. Kun de gener hvor masken er True får tilføjet støj:
```
mutated (før): [ 0.50, -1.20,  0.80,  1.50, -0.30,  0.90,  0.10, -0.70, ...]
mask:          [False,  True, False, False,  True, False, False,  True, ...]
noise:         [ 0.12, -0.45,  0.08, -0.02,  0.71, -0.28,  0.03, -0.55, ...]

mutated (efter):[ 0.50, -1.65,  0.80,  1.50,  0.41,  0.90,  0.10, -1.25, ...]
                        ↑ ændret              ↑ ændret              ↑ ændret
                  -1.20+(-0.45)         -0.30+0.71           -0.70+(-0.55)

Gen 1 blev skubbet fra -1.20 til -1.65 (lille ændring). Gen 4 blev skubbet fra -0.30 til +0.41 (større ændring, skiftede fortegn). Gen 7 blev skubbet fra -0.70 til -1.25 (moderat ændring).
De 43 andre gener er helt uændrede. Det er vigtigt — mutation ændrer kun en lille del af genomet ad gangen. Hvis alle 46 gener muterede hver generation, ville gode løsninger blive ødelagt hurtigere end de kan opbygges.

Linje 5-6: Reflekter inden for bounds
low, high = self.config.bounds
mutated = _reflect_bounds(mutated, low, high)
```

Tjek om nogen af de muterede værdier landede uden for [-2, 2]:
```
mutated: [ 0.50, -1.65,  0.80,  1.50,  0.41,  0.90,  0.10, -1.25, ...]
                                                                    
Alle inden for [-2, 2]? Ja → ingen ændring.
```

Men hvis gen 4 havde fået noise = 1.85:
```
gen 4: -0.30 + 1.85 = 1.55    → inden for [-2, 2], ok

Eller med noise = 2.50:
gen 4: -0.30 + 2.50 = 2.20    → over 2.0! → reflekteres til 1.80

Efter dette returner

# create_next_generation
def create_next_generation(self):
    new_population = []

    # Elitism
    elite_indices = np.argsort(self.fitness_values)[-self.config.elitism:]
    for idx in elite_indices:
        new_population.append(self.population[idx].copy())

    # Immigration
    num_immigrants = int(round(self.config.population_size * self.config.immigrant_frac))
    num_immigrants = max(0, min(num_immigrants, self.config.population_size - len(new_population)))

    if num_immigrants > 0:
        low, high = self.config.bounds
        immigrants = np.random.uniform(low, high, size=(num_immigrants, self.population.shape[1]))
        new_population.extend(list(immigrants))

    # Breeding
    while len(new_population) < self.config.population_size:
        parent1 = self.tournament_selection()
        parent2 = self.tournament_selection()
        child1, child2 = self.crossover(parent1, parent2)
        child1 = self.mutate(child1)
        child2 = self.mutate(child2)
        new_population.append(child1)
        if len(new_population) < self.config.population_size:
            new_population.append(child2)

    self.population = np.array(new_population)
Der er tre faser: elitisme, immigration og avl. Lad os tage dem én ad gangen.


Fase 1: Elitisme — bevar de bedste
elite_indices = np.argsort(self.fitness_values)[-self.config.elitism:]
for idx in elite_indices:
    new_population.append(self.population[idx].copy())
```

`np.argsort` returnerer indekserne der ville sortere arrayet i **stigende** rækkefølge. `[-self.config.elitism:]` tager de sidste 2 (de højeste):
```
fitness_values: [0.32, 0.71, 0.15, 0.68, 0.45, ...]

argsort:        [2, 0, 4, 3, 1, ...]
                 ↑ lavest        ↑ højest

[-2:] giver:    [3, 1]
                 ↑ næstbedst (0.68)
                    ↑ bedst (0.71)
```

Individ 1 (fitness 0.71) og individ 3 (fitness 0.68) kopieres direkte ind i den nye population **uden crossover eller mutation**.

Hvorfor? Uden elitisme kan den bedste løsning gå tabt. Forestil dig at individ 1 har fitness 0.71, men i næste generation er dets børn dårligere (uheldig crossover eller mutation). Uden elitisme er den gode løsning væk for altid. Med elitisme overlever den garanteret.

`.copy()` er vigtigt — uden det ville den nye population dele hukommelse med den gamle, og ændringer i den ene ville påvirke den anden.
```
new_population efter elitisme: [individ_1_kopi, individ_3_kopi]
                                 2 pladser fyldt, 28 tilbage

Fase 2: Immigration — tilføj frisk blod
num_immigrants = int(round(self.config.population_size * self.config.immigrant_frac))
num_immigrants = max(0, min(num_immigrants, self.config.population_size - len(new_population)))
```

Første linje beregner antallet:
```
num_immigrants = round(30 × 0.10) = round(3.0) = 3
```

Anden linje er en sikkerhedsforanstaltning — sørg for at vi ikke tilføjer flere immigranter end der er plads til:
```
max(0, min(3, 30 - 2)) = max(0, min(3, 28)) = max(0, 3) = 3
I praksis er det altid 3, men hvis elitism var sat meget højt (f.eks. 28 eliter), ville der kun være plads til 2 immigranter.
if num_immigrants > 0:
    low, high = self.config.bounds
    immigrants = np.random.uniform(low, high, size=(num_immigrants, self.population.shape[1]))
    new_population.extend(list(immigrants))
```

Generer 3 helt **tilfældige** individer — præcis som i `initialize_population`. De har ingen forbindelse til den eksisterende population:
```
immigrant 0: [ 1.33, -0.87,  0.44, ..., -1.56]   ← 46 tilfældige tal i [-2, 2]
immigrant 1: [-0.22,  1.91, -1.68, ...,  0.73]
immigrant 2: [ 0.65, -1.44,  0.89, ...,  1.12]
```

De fleste immigranter har **dårlig fitness** fordi de er tilfældige. Så hvorfor tilføje dem?
```
Generation 0:  Population spredt over hele [-2, 2]⁴⁶
Generation 10: Population konvergeret mod ét område
               Alle individer ligner hinanden
               Crossover producerer børn der ligner forældrene
               Mutation laver kun små ændringer
               → FASTLÅST i lokalt optimum

Med immigration:
Generation 10: 27 individer konvergeret + 3 tilfældige
               En immigrant tilfældigvis har én god genværdi
               Crossover blander den ind i populationen
               → NYT genetisk materiale bryder fastlåsningen
```

Immigration er en **diversitetsmekanisme**. De fleste immigranter dør hurtigt (dårlig fitness → bliver ikke valgt som forældre). Men af og til har en immigrant ét gen der er bedre end noget i den konvergerede population, og crossover udtrækker det gen og kombinerer det med de gode gener der allerede eksisterer.
```
new_population efter immigration: [elite_0, elite_1, immigrant_0, immigrant_1, immigrant_2]
                                    5 pladser fyldt, 25 tilbage

Fase 2: Immigration — tilføj frisk blod
num_immigrants = int(round(self.config.population_size * self.config.immigrant_frac))
num_immigrants = max(0, min(num_immigrants, self.config.population_size - len(new_population)))
```

Første linje beregner antallet:
```
num_immigrants = round(30 × 0.10) = round(3.0) = 3
```

Anden linje er en sikkerhedsforanstaltning — sørg for at vi ikke tilføjer flere immigranter end der er plads til:
```
max(0, min(3, 30 - 2)) = max(0, min(3, 28)) = max(0, 3) = 3

Fase 3: Avl — fyld resten
while len(new_population) < self.config.population_size:
    parent1 = self.tournament_selection()
    parent2 = self.tournament_selection()
    child1, child2 = self.crossover(parent1, parent2)
    child1 = self.mutate(child1)
    child2 = self.mutate(child2)
    new_population.append(child1)
    if len(new_population) < self.config.population_size:
        new_population.append(child2)

Loopet kører indtil alle 30 pladser er fyldt. Hver iteration producerer 2 børn, så det kører ~13 gange (13 × 2 = 26, men vi behøver kun 25, så den sidste iteration tilføjer kun barn 1).
Lad os følge én iteration:

Trin 1 — Vælg to forældre via turnering:
parent1 = self.tournament_selection()
parent2 = self.tournament_selection()
```

Hver kald vælger 3 tilfældige individer og returnerer den bedste:
```
Turnering 1: individ [7, 22, 14] → fitness [0.45, 0.61, 0.33] → vinder: individ 22
Turnering 2: individ [3, 19, 28] → fitness [0.68, 0.52, 0.41] → vinder: individ 3

Parent1 er en kopi af individ 22, parent2 er en kopi af individ 3.
Bemærk at samme individ kan vælges flere gange på tværs af iterationer. Individ 1 (den bedste, fitness 0.71) vinder mange turneringer og bliver forælder mange gange. Individ 2 (den dårligste, fitness 0.15) vinder næsten aldrig. Det er selektionspresset — bedre individer reproducerer mere.

Trin 2 — Kryds forældrene:
child1, child2 = self.crossover(parent1, parent2)
```

80% chance for at blande generne, 20% chance for at returnere kopier:
```
parent1 (individ 22): [ 0.80, -0.50,  1.20, -1.10,  0.30, ...]
parent2 (individ 3):  [-0.40,  0.90, -0.70,  1.50, -0.80, ...]
mask:                 [ True, False,  True,  True, False, ...]

child1:               [ 0.80,  0.90,  1.20, -1.10, -0.80, ...]
child2:               [-0.40, -0.50, -0.70,  1.50,  0.30, ...]

Trin 3 — Muter begge børn:
child1 = self.mutate(child1)
child2 = self.mutate(child2)
```

Hver barn får ~4.6 gener muteret med N(0, 0.3) støj:
```
child1 (før mutation):  [ 0.80,  0.90,  1.20, -1.10, -0.80, ...]
child1 (efter mutation): [ 0.80,  0.90,  1.45, -1.10, -0.80, ...]
                                          ↑ +0.25 (muteret)

Trin 4 — Tilføj til population:
new_population.append(child1)
if len(new_population) < self.config.population_size:
    new_population.append(child2)
If-checket forhindrer at vi overskrider 30. Når der kun er 1 plads tilbage, tilføjer vi kun child1 og kasserer child2.

Afslutning: Erstat den gamle population
self.population = np.array(new_population)
```

Konverter listen af 30 individer til en (30, 46) numpy matrice. Den gamle population er nu erstattet fuldstændig.

---

### Den fulde sammensætning af én generation
```
Ny population (30 individer):

Plads  0:  Elite (bedste fra forrige generation)     ← bevaret uændret
Plads  1:  Elite (næstbedste)                        ← bevaret uændret
Plads  2:  Immigrant (tilfældig)                     ← helt ny
Plads  3:  Immigrant (tilfældig)                     ← helt ny
Plads  4:  Immigrant (tilfældig)                     ← helt ny
Plads  5:  Barn af turnerings-vindere                ← crossover + mutation
Plads  6:  Barn af turnerings-vindere                ← crossover + mutation
    ...
Plads 29:  Barn af turnerings-vindere                ← crossover + mutation
```

Visualiseret med roller:
```
[EE|III|BBBBBBBBBBBBBBBBBBBBBBBBB]
 ↑   ↑              ↑
 2   3             25
eliter immigranter  børn fra crossover+mutation
```

---

### Hvad der sker over generationer
```
Gen 0:   [RRRRRRRRRRRRRRRRRRRRRRRRRRRRRR]  Helt tilfældig population
         Bedste fitness: 0.12

Gen 1:   [EE|III|BBBBBBBBBBBBBBBBBBBBBBBBB]
         Eliterne (0.12, 0.10) bevaret
         Børn er crossover+mutation af gen 0
         Bedste fitness: 0.18

Gen 5:   [EE|III|BBBBBBBBBBBBBBBBBBBBBBBBB]
         Population begynder at konvergere
         Mange individer ligner hinanden
         Immigranter bringer diversitet
         Bedste fitness: 0.35

Gen 15:  [EE|III|BBBBBBBBBBBBBBBBBBBBBBBBB]
         Population er tæt konvergeret
         Crossover giver børn der ligner forældrene
         Mutation og immigration er primære kilder til variation
         Bedste fitness: 0.52

Gen 29:  [EE|III|BBBBBBBBBBBBBBBBBBBBBBBBB]
         Næsten alle individer er gode
         Eliterne er de bedste nogensinde fundet
         Bedste fitness: 0.61

Den monotont stigende bedste fitness er garanteret af elitisme — de 2 bedste overlever altid. Mean fitness kan svinge (dårlige immigranter trækker ned, heldige crossovers trækker op), men best fitness kan kun gå op eller forblive den samme.

Immigrationen sker grundet konvergens. Efter mange generationer begynder den at konvergere og alle individer ligner i hinanden. Den leder altså efter et lokalt optimum. 

# Main Loop (run method)
def run(self, fitness_func, num_weights, verbose=True):

fitness_func: Funktionen fra create_fitness_evaluator i main.py. Den tager 46 vægte, kører 5 simuleringer, og returnerer ét fitness-tal. EA'en ved intet om robotter eller sensorer — den kalder bare denne funktion som en black box.
num_weights: 46. Fortæller initialize_population hvor lange individerne skal være.
verbose: Om der printes fremskridt til terminalen.

Trin 1: Skab startpopulation
self.initialize_population(num_weights)
```

30 tilfældige individer á 46 vægte i [-2, 2]. Alle har fitness -inf (uberegnet).
```
Population: 30 × 46 matrice af tilfældige tal
Fitness:    [-inf, -inf, -inf, ..., -inf]

Trin 2: Hovedløkken
for generation in range(self.config.num_generations):    # 0 til 29
30 iterationer. Hver iteration er én generation.

self.evaluate_population(fitness_func)
```

For hvert af de 30 individer:
```
individ 0: [0.31, -1.72, ...] → fitness_func → kør 5 simuleringer → gennemsnit → 0.32
individ 1: [-0.95, 1.33, ...] → fitness_func → kør 5 simuleringer → gennemsnit → 0.71
individ 2: [1.54, -0.28, ...]  → fitness_func → kør 5 simuleringer → gennemsnit → 0.15
...
individ 29: [-0.11, 0.77, ...] → fitness_func → kør 5 simuleringer → gennemsnit → 0.44
```

Det er her **al beregningstiden** bruges. 30 individer × 5 trials × op til 5000 steps = op til 750.000 simulationssteps per generation. Over 30 generationer: 22.5 millioner steps.

Internt opdaterer `evaluate_population` også `self.best_individual` og `self.best_fitness` hvis nogen slår den hidtil bedste:
```
Generation 0: best_fitness = 0.71 (individ 1)
Generation 1: best_fitness = 0.71 (ingen slog det) eller 0.78 (nyt individ)

Trin 2b: Gem statistik
stats = self.get_generation_stats()
self.generation_stats.append(stats)
self.fitness_history.append(self.best_fitness)

get_generation_stats() beregner statistik over den nuværende populations fitness:
stats = {
    'best': 0.71,      # bedste i denne generation
    'mean': 0.38,      # gennemsnit
    'std': 0.15,       # standardafvigelse
    'min': 0.05,       # dårligste
}
```

Bemærk forskellen mellem to "best"-værdier:
```
stats['best']:      Bedste i DENNE generation (kan gå op og ned)
self.best_fitness:  Bedste NOGENSINDE fundet (kan kun gå op)
```
```
Gen 0: stats['best'] = 0.71, self.best_fitness = 0.71  (samme)
Gen 1: stats['best'] = 0.65, self.best_fitness = 0.71  (generationen var dårligere)
Gen 2: stats['best'] = 0.78, self.best_fitness = 0.78  (ny rekord!)
Gen 3: stats['best'] = 0.72, self.best_fitness = 0.78  (rekorden holdt)

fitness_history gemmer self.best_fitness per generation — den monotont stigende kurve der plottes i visualiseringen.
generation_stats gemmer den fulde statistik — mean og std bruges til at plotte populationens generelle kvalitet og diversitet.

Trin 2c: Print fremskridt
if verbose:
    print(f"Gen {generation}: best={stats['best']:.4f}, "
          f"mean={stats['mean']:.4f}, std={stats['std']:.4f}")
```
```
Gen 0: best=0.7134, mean=0.3821, std=0.1534
Gen 1: best=0.6523, mean=0.4102, std=0.1287
Gen 2: best=0.7812, mean=0.4567, std=0.1198
...
Gen 29: best=0.6145, mean=0.5523, std=0.0456

Over tid ser man typisk: best stiger, mean stiger (populationen bliver generelt bedre), std falder (populationen konvergerer — alle begynder at ligne hinanden).

Trin 2d: Lav næste generation (undtagen den sidste)

if generation < self.config.num_generations - 1:
    self.create_next_generation()
```

Kald `create_next_generation()` som vi gennemgik — elitisme, immigration, crossover+mutation. Men **ikke efter den sidste generation**. Hvorfor?
```
Gen 28: evaluer → statistik → lav gen 29
Gen 29: evaluer → statistik → STOP

Hvis vi lavede gen 30:
  - Vi ville bruge tid på crossover og mutation
  - Den nye population ville aldrig blive evalueret
  - Helt spildt arbejde

Trin 3: Returner resultatet
return EvolutionResult(
    best_weights=self.best_individual,
    best_fitness=self.best_fitness,
    fitness_history=self.fitness_history,
    generation_stats=self.generation_stats,
    total_evaluations=self.total_evaluations
)
```

Pakker alt ind i en dataclass:
```
EvolutionResult:
  best_weights:      [0.82, -0.48, 1.18, ...]   ← de 46 tal for den bedste robot
  best_fitness:      0.78                         ← den højeste fitness nogensinde
  fitness_history:   [0.71, 0.71, 0.78, ...]     ← bedste fitness per generation (30 tal)
  generation_stats:  [{best, mean, std, min}, ...]← fuld statistik per generation (30 dicts)
  total_evaluations: 900                          ← 30 gen × 30 individer
```

`best_weights` er det endelige produkt — de 46 tal der, når de pakkes ud af `set_weights`, giver det neurale netværk der styrer den bedste robot. `fitness_history` og `generation_stats` bruges til at plotte konvergenskurver og analysere evolutionens forløb.

---

### Det fulde flow visuelt
```
initialize_population (30 tilfældige individer)
│
├─ Generation 0:
│   ├─ evaluate_population (30 × 5 simuleringer = 150 runs)
│   ├─ gem statistik
│   └─ create_next_generation (2 eliter + 3 immigranter + 25 børn)
│
├─ Generation 1:
│   ├─ evaluate_population (150 runs)
│   ├─ gem statistik
│   └─ create_next_generation
│
├─ ...
│
├─ Generation 28:
│   ├─ evaluate_population (150 runs)
│   ├─ gem statistik
│   └─ create_next_generation
│
└─ Generation 29:
    ├─ evaluate_population (150 runs)
    ├─ gem statistik
    └─ STOP (ingen næste generation)

return EvolutionResult(best_weights, best_fitness, ...)