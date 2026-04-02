RobotState — dataklassen
@dataclass
class RobotState:
    total_distance: float = 0.0
    visited_cells: set = field(default_factory=set)
    wall_distances: list = field(default_factory=list)
    steps_survived: int = 0
    trajectory: list = field(default_factory=list)
    wheel_speeds: list = field(default_factory=list)
    sensor_log: list = field(default_factory=list)

Hvad er en dataclass?
En dataclass er en Python-genvej til at lave en klasse der primært holder data. Uden @dataclass skulle man skrive:
class RobotState:
    def __init__(self):
        self.total_distance = 0.0
        self.visited_cells = set()
        self.wall_distances = []
        self.steps_survived = 0
        self.trajectory = []
        self.wheel_speeds = []
        self.sensor_log = []
@dataclass genererer __init__ automatisk fra feltdefinitionerne. Man sparer boilerplate-kode, og det er tydeligt at klassen bare er en databeholder — ingen kompleks logik.

class Simulator:
    def __init__(self, config):
        self.config = config
        self.pitch = Pitch(config)
        self.rng = np.random.default_rng()

        self.robots = []
        self.controllers = []
        self.robot_teams = []
        self.robot_states = []

        self._stride = config['simulation'].get('trajectory_stride', 1)
        self._max_steps = config['simulation']['max_steps']
        self._cell_size = config['simulation'].get('coverage_cell_size', 0.1)
        self._global_step = 0
Linje 1: Gem config
Hele config-dictionaryen gemmes, fordi den bruges senere i reset() til at oprette robotter, og de har brug for robotkonfiguration, sensorkonfiguration, osv.
Linje 2: Opret banen
Linje 3: Random number generator
Opretter en RNG uden seed. Det virker som en placeholder — den rigtige seeding sker i reset():
def reset(self, random_seed=42):
    self.rng = np.random.default_rng(random_seed)
Hver simuleringsrun kalder reset(seed) med et specifikt seed, som overskriver denne RNG med en deterministisk en. Så __init__'s useedede RNG bruges aldrig i praksis
Linje 4-7: Parallelle lister
self.robots = []
self.controllers = []
self.robot_teams = []
self.robot_states = []
```

Fire tomme lister der holdes synkroniserede. Indeks i er den samme robot på tværs af alle fire:
```
robots[0]      → Robot-objekt (position, fysik, sensorer)
controllers[0] → NeuralNetworkController (vægte, forward-metode)
robot_teams[0] → 'blue' eller 'yellow'
robot_states[0]→ RobotState (metrics der indsamles)
De er tomme her fordi robotter først oprettes i reset(). Og reset() tømmer dem igen:
def reset(self, random_seed=42):
    self.robots = []
    self.controllers = []
    self.robot_teams = []
    self.robot_states = []
Så for hvert run: tøm → opret nye robotter → kør simulation → udtræk metrics.
Hvorfor fire separate lister i stedet for én liste af objekter med alle fire felter? Det er et designvalg. Separate lister gør det nemt at f.eks. iterere over alle robotter uden at røre controllere, eller lade controllere ud uden at røre robots. Men en liste af tuples eller en samlet Robot-dataclass havde også fungere

Linje 8-11: Simulationsparametre
self._stride = config['simulation'].get('trajectory_stride', 1)
self._max_steps = config['simulation']['max_steps']
self._cell_size = config['simulation'].get('coverage_cell_size', 0.1)
self._global_step = 0

_stride = 1: Gem trajectory-punkt hvert step. Hvis stride var 5, ville vi kun gemme hvert 5. step — spar hukommelse men lavere opløsning i visualisering.
_max_steps = 5000: Maksimalt antal kontrolsteps per run. 5000 × 0.1s = 500 sekunder simuleret tid.
_cell_size = 0.1: Grid-cellebredden i meter til coverage-beregning. Banen opdeles i 10cm × 10cm celler.
_global_step = 0: Tæller for nuværende step i simulationen. Nulstilles i reset(). Bruges til trajectory-stride.

# reset()
def reset(self, random_seed=42):
    self.rng = np.random.default_rng(random_seed)
    self.robots = []
    self.controllers = []
    self.robot_teams = []
    self.robot_states = []
    self._global_step = 0

    teams_cfg = self.config.get('teams', {})
    for team_name in ['blue', 'yellow']:
        team = teams_cfg.get(team_name, {})
        n = team.get('num_robots', 0)
        if n == 0:
            continue

        placement = team.get('placement', 'random')
        positions = team.get('positions', [])
        sign = -1.0 if team_name == 'blue' else 1.0

        for i in range(n):
            if placement == 'fixed' and i < len(positions):
                x, y, q = positions[i]
            else:
                hl = self.pitch.half_length
                hw = self.pitch.half_width
                margin = self.config['robot']['body_radius'] * 2
                x = sign * self.rng.uniform(margin, hl - margin)
                y = self.rng.uniform(-hw + margin, hw - margin)
                q = self.rng.uniform(0, 2 * pi)

            self._add_robot(x, y, q, team=team_name)

Trin 1: Seed RNG'en
self.rng = np.random.default_rng(random_seed)
Opret en ny tilfældighedsgenerator med det givne seed. Samme seed giver altid samme sekvens af tilfældige tal, og dermed samme startpositioner, samme motor-noise, osv.
Det er afgørende for fair evaluering. Hvert individ evalueres over 5 trials med seeds 0-4:
# I fitness-evaluatoren:
for seed in range(5):
    metrics = simulator.run(weights, random_seed=seed)
```

Seed 0 giver altid samme startposition for alle individer. Så forskellen i fitness afspejler **controllerens kvalitet**, ikke heldig/uheldig spawn.
```
Seed 0: Alle individer starter ved (−0.83, 0.45), heading 2.1 rad
Seed 1: Alle individer starter ved (−0.31, −0.92), heading 0.7 rad
Seed 2: Alle individer starter ved (−1.12, 0.18), heading 4.5 rad
...


Trin 2: Tøm alt
self.robots = []
self.controllers = []
self.robot_teams = []
self.robot_states = []
self._global_step = 0
Slet alt fra forrige run. Nye tomme lister oprettes — de gamle lister med alle deres Robot-objekter, controllere og RobotStates bliver garbage collected af Python.

Trin 3: Læs team-konfiguration
teams_cfg = self.config.get('teams', {})
for team_name in ['blue', 'yellow']:
    team = teams_cfg.get(team_name, {})
    n = team.get('num_robots', 0)
    if n == 0:
        continue
Hent teams-sektionen fra config:
teams:
  blue:
    num_robots: 1
    placement: 'random'
    positions:
      - [-1.10, 0.00, 0.0]
  yellow:
    num_robots: 0
    placement: 'random'
    positions:
      - [1.10, 0.00, 3.14]


Loopet itererer altid over begge teams i fast rækkefølge — blue først, yellow derefter. Med default config har blue 1 robot og yellow 0. Så yellow-iterationen rammer continue med det samme.
Rækkefølgen er vigtig for RNG-deterministik. Hvis vi en dag tilføjer yellow-robotter, skal blue stadig spawnes først for at bevare de samme tilfældige positioner for blue.

Trin 4: Bestem placering
placement = team.get('placement', 'random')
positions = team.get('positions', [])
sign = -1.0 if team_name == 'blue' else 1.0
```

**placement**: Enten 'fixed' (brug de angivne koordinater) eller 'random' (generer tilfældige).

**positions**: Foruddefinerede startpositioner fra config. Bruges kun ved 'fixed'.

**sign**: Bestemmer hvilken halvdel af banen holdet spawner på:
```
Blue:   sign = -1.0 → venstre halvdel (negativt x)
Yellow: sign = +1.0 → højre halvdel (positivt x)

        Blue halvdel     │    Yellow halvdel
        ←── sign=-1 ──→  │  ←── sign=+1 ──→
                          │
    x = -1.40        x = 0.0        x = +1.40

Trin 5: Spawn hver robot
for i in range(n):
    if placement == 'fixed' and i < len(positions):
        x, y, q = positions[i]
```

**Fixed placement**: Tag koordinater direkte fra config. `i < len(positions)` sikrer at vi ikke indekserer ud over listen — hvis der er 3 robotter men kun 2 positioner, falder den tredje igennem til random.
```
positions: [[-1.10, 0.00, 0.0]]
Robot 0: x = -1.10, y = 0.00, q = 0.0 (peger mod højre)

else:
        hl = self.pitch.half_length      # 1.40
        hw = self.pitch.half_width       # 1.22
        margin = self.config['robot']['body_radius'] * 2    # 0.0704 × 2 = 0.1408
        x = sign * self.rng.uniform(margin, hl - margin)
        y = self.rng.uniform(-hw + margin, hw - margin)
        q = self.rng.uniform(0, 2 * pi)
```

**Random placement**: Generer tilfældig position inden for holdets halvdel med margin til væggene.

Lad os beregne intervallerne for blue (sign = -1.0):
```
x: sign × uniform(0.1408, 1.2592)
   = -1.0 × uniform(0.1408, 1.2592)
   = uniform(-1.2592, -0.1408)

y: uniform(-1.22 + 0.1408, 1.22 - 0.1408)
   = uniform(-1.0792, 1.0792)

q: uniform(0, 6.2832)
```

Visuelt:
```
    -1.40        -1.26    -0.14    0.00         +1.40
      |            |        |       |              |
      |  ┌─────────────────┐|       |              |
      |  │  margin          │       |              |
      |  │   ┌───────────┐ │       |              |
      |  │   │            │ │       |              |
      |  │   │  SPAWN     │ │       |              |
      |  │   │  ZONE      │ │       |              |
      |  │   │  (blue)    │ │       |              |
      |  │   │            │ │       |              |
      |  │   └───────────┘ │       |              |
      |  │  margin          │       |              |
      |  └─────────────────┘|       |              |
      |                     |       |              |
    væg                  margin   center         væg

Marginen er 2× robotradius (0.1408m). Hvorfor 2× og ikke 1×? Med 1× radius kunne robottens kant lige præcis røre væggen ved spawn — teknisk ikke en kollision, men farligt tæt. 2× giver en hel robotdiameters afstand som sikkerhedszone.
Marginen mod centerlinjen (x = 0) forhindrer at blue spawner på yellows halvdel. Og marginen mod siderne forhindrer spawn inde i mål-recessen.
q: Heading er helt tilfældig, 0 til 2π. Robotten kan pege i enhver retning. Det sikrer at controlleren ikke kan antage en fast startretning.

Trin 6: Tilføj robotten
self._add_robot(x, y, q, team=team_name)

# def _add_robot(self, x, y, q, team='blue'):
    robot = Robot(x, y, q, self.config, self.pitch, rng=self.rng)
    controller = NeuralNetworkController(self.config)
    self.robots.append(robot)
    self.controllers.append(controller)
    self.robot_teams.append(team)
    self.robot_states.append(RobotState())

Linje 1: Opret Robot-objektet
robot = Robot(x, y, q, self.config, self.pitch, rng=self.rng)
Seks argumenter:
x, y: Startposition i meter. F.eks. (-0.83, 0.45) — venstre halvdel af banen.
q: Startretning i radianer. F.eks. 2.10 rad ≈ 120° — peger op-til-venstre.
self.config: Hele config-dictionaryen. Robotten trækker sine parametre ud:

# Inde i Robot.__init__:
self._R = config['robot']['wheel_radius']           # 0.021
self._L = config['robot']['half_wheelbase']          # 0.0527
self._robot_radius = config['robot']['body_radius']  # 0.0704
self._max_wheel_speed = config['robot']['max_wheel_speed']  # 14.3
self._sensor_angles = config['sensors']['angles']    # 8 vinkler
self._sensor_max = config['sensors']['max_range']    # 0.25
# osv.
```

**self.pitch**: Reference til den eksisterende Pitch. Deles med alle robotter — de bruger den til ray casting og distance_to_boundary:
```
Simulator
  └─ self.pitch ──→ Pitch-objekt (12 segmenter, precomputed arrays)
       ↑    ↑    ↑
       │    │    │
     robot0 robot1 robot2   (alle peger på samme objekt)
```

Ingen kopiering. Når robot0 kalder `self.pitch.ray_cast_multi(...)`, bruger den præcis samme segmentdata som robot1. Det sparer hukommelse og er korrekt — banen ændrer sig ikke.

**rng=self.rng**: Simulatorens random number generator. Deles af alle robotter:
```
Simulator.rng (seeded med f.eks. 42)
  ↓ deles med
robot0._rng ──→ samme objekt
robot1._rng ──→ samme objekt
robot2._rng ──→ samme objekt

Linje 2: Opret controller

Linje 3-6: Tilføj til parallelle lister
self.robots.append(robot)
self.controllers.append(controller)
self.robot_teams.append(team)
self.robot_states.append(RobotState())
```

Fire `.append()` der holder listerne synkroniserede:
```
Index 0:
  robots[0]      = Robot(x=-0.83, y=0.45, q=2.10, ...)
  controllers[0] = NeuralNetworkController(weights=zeros)
  robot_teams[0] = 'blue'
  robot_states[0]= RobotState(total_distance=0, visited_cells={}, ...)
```

Hvis vi tilføjede en yellow robot bagefter:
```
Index 1:
  robots[1]      = Robot(x=1.05, y=-0.30, q=5.20, ...)
  controllers[1] = NeuralNetworkController(weights=zeros)
  robot_teams[1] = 'yellow'
  robot_states[1]= RobotState(total_distance=0, visited_cells={}, ...)

# step()
def step(self):
    any_alive = False

    for i, (robot, controller) in enumerate(zip(self.robots, self.controllers)):
        if not robot.alive:
            continue

        others = [r for j, r in enumerate(self.robots) if j != i]
        state = self.robot_states[i]

        # 1. Sense
        readings = robot.get_sensor_readings(other_robots=others)

        # 2. Think
        left, right = controller.forward(readings)
        robot.left_wheel = left
        robot.right_wheel = right

        # 3. Act
        old_x, old_y = robot.x, robot.y
        robot.update()
        robot.check_collision(other_robots=others)

        # 4. Record
        dx = robot.x - old_x
        dy = robot.y - old_y
        state.total_distance += sqrt(dx ** 2 + dy ** 2)

        state.visited_cells.add((
            int(robot.x / self._cell_size),
            int(robot.y / self._cell_size),
        ))

        state.wall_distances.append(robot.get_wall_distance())
        state.steps_survived += 1
        state.wheel_speeds.append((robot.left_wheel_actual, robot.right_wheel_actual))
        state.sensor_log.append(readings)

        if self._global_step % self._stride == 0:
            state.trajectory.append(robot.get_state())

        any_alive = any_alive or robot.alive

    self._global_step += 1
    return any_alive

Metoden kører én gang per kontrolstep (hvert 0.1 sekund simuleret tid). Den itererer over alle robotter og for hver: sanse, tænk, agér, registrér. Det er den klassiske sense-think-act cyklus fra robotik.

Initialisering
any_alive = False
Tracker om mindst én robot stadig lever. Bruges til at afgøre om simuleringen skal fortsætte.

Loopet
for i, (robot, controller) in enumerate(zip(self.robots, self.controllers)):
zip parrer robot med controller: (robot[0], controller[0]), (robot[1], controller[1]), osv. enumerate giver os indekset i oveni.
Med default config (1 blue robot) kører loopet kun én gang. Med 3v3 ville det køre 6 gange.

Spring døde robotter over
if not robot.alive:
    continue

Fase 1: Sense
readings = robot.get_sensor_readings(other_robots=others)
```

De 8 IR-sensorer skyder stråler ud i verdenen:
```
1. ray_cast_multi: 8 stråler × 12 segmenter = 96 skæringstests → 8 vægafstande
2. For hver anden robot: 8 × ray_circle_distance → opdater hvis tættere
3. Clip til [0.005, 0.25]
4. Normaliser til [0, 1]
```

Resultatet er 8 tal:
```
readings = [1.00, 1.00, 0.48, 0.12, 0.16, 0.60, 1.00, 1.00]

Fase 2: Think
left, right = controller.forward(readings)
robot.left_wheel = left
robot.right_wheel = right
```

De 8 sensorværdier går ind i det neurale netværk:
```
[1.00, 1.00, 0.48, 0.12, 0.16, 0.60, 1.00, 1.00]
  ↓
8 inputs × weights1(8×4) + bias1(4) → tanh → 4 hidden
  ↓
4 hidden × weights2(4×2) + bias2(2) → tanh → 2 outputs
  ↓
left = 0.614, right = -0.362
Outputtene gemmes på robotten som ønsker. De er endnu ikke de faktiske hjulhastigheder — rate limiting i update() sørger for det.

Fase 3: Act
old_x, old_y = robot.x, robot.y
robot.update()
robot.check_collision(other_robots=others)
```

**Gem gammel position**: Bruges bagefter til at beregne hvor langt robotten bevægede sig.

**robot.update()**: Hele fysik-kæden:
```
NN ønske (0.614, -0.362)
  ↓ clip til [-1, 1]
  ↓ rate limit (max ±0.15 ændring)
actual commands
  ↓ × 14.3 rad/s
fysiske hjulhastigheder
  ↓ motor noise (0 i default)
  ↓ 10 substeps:
  │   v = R(ωL + ωR)/2
  │   ω = R(ωR - ωL)/(2L)
  │   x += cos(q)·v·0.01
  │   y += sin(q)·v·0.01
  │   q += ω·0.01
  ↓ wrap heading til [-π, π]
ny position og retning
```

**robot.check_collision()**: Tjek to ting:
```
1. distance_to_boundary < body_radius?  → væg-kollision → dø
2. afstand til anden robot < sum af radii? → robot-kollision → dø

Bemærk rækkefølgen: update() først, check_collision() bagefter. Robotten bevæger sig og derefter tjekker vi om den nye position er lovlig. Det betyder at en robot teknisk set kan "teleportere" ind i en væg i ét substep og så blive erklæret død. Med tilstrækkeligt små substeps (0.01s) og begrænset hastighed (0.3 m/s = 3mm per substep) sker dette aldrig i praksis — robotten kan maksimalt bevæge sig 3mm ind i væggen før den fanges.

Fase 4: Record
Afstand kørt
dx = robot.x - old_x
dy = robot.y - old_y
state.total_distance += sqrt(dx ** 2 + dy ** 2)
```

Euklidisk afstand mellem gammel og ny position. Et typisk step ved fuld fart:
```
old: (0.500, 0.300)
new: (0.530, 0.302)
distance = √(0.030² + 0.002²) = √(0.000904) = 0.030 m
total_distance += 0.030

Coverage
state.visited_cells.add((
    int(robot.x / self._cell_size),
    int(robot.y / self._cell_size),
))
```

Konverter position til gridcelle og tilføj til sættet:
```
robot.x = 0.530, robot.y = 0.302, cell_size = 0.1

cell_x = int(0.530 / 0.1) = int(5.3) = 5
cell_y = int(0.302 / 0.1) = int(3.02) = 3

visited_cells.add((5, 3))
```

Hvis robotten allerede har besøgt (5, 3), gør `add` ingenting — det er et set. Coverage tæller kun **unikke** celler.

Visuelt på banen:
```
    y
  1.22 ┌────────────────────────────┐
       │  ░░░                        │
       │  ░░░  ← celle (5,3)        │
       │                             │
  0.00 │              ●              │
       │           (robot)           │
       │                             │
 -1.22 └────────────────────────────┘
     -1.40           0.00          1.40  x

Vægafstand, steps, hjulhastigheder, sensorer
state.wall_distances.append(robot.get_wall_distance())
state.steps_survived += 1
state.wheel_speeds.append((robot.left_wheel_actual, robot.right_wheel_actual))
state.sensor_log.append(readings)
```

Fire ting logges per step:
```
wall_distances: [0.45, 0.44, 0.43, ...]       ← til avg_wall_distance
steps_survived: 1, 2, 3, ...                   ← til survival_factor
wheel_speeds: [(0.15, -0.15), (0.30, -0.30), ...] ← til Floreano V og Δv
sensor_log: [[1.0, 1.0, 0.48, ...], ...]       ← til Floreano ir_max
Bemærk at wheel_speeds logger left_wheel_actual og right_wheel_actual — de rate-limiterede værdier, ikke de rå NN-outputs. Det er hvad Floreano-fitness bruger, fordi det er de faktiske hjulhastigheder der driver robotten.

Trajectory
if self._global_step % self._stride == 0:
    state.trajectory.append(robot.get_state())
```

Gem (x, y, q) til visualisering. Med stride = 1 gemmes hvert step:
```
step 0: trajectory = [(−0.83, 0.45, 2.10)]
step 1: trajectory = [(−0.83, 0.45, 2.10), (−0.83, 0.44, 2.08)]
...
step 4999: trajectory har 5000 punkter
```

Med stride = 5 gemmes kun hvert 5. step:
```
step 0: gem    → trajectory har 1 punkt
step 1: skip
step 2: skip
step 3: skip
step 4: skip
step 5: gem    → trajectory har 2 punkter
...
step 4999: trajectory har 1000 punkter

Afslut step
self._global_step += 1
return any_alive

# run()
The clean interface for the fitness evaluator: give it a weight vector and a seed, get back a metrics dict. This is called ~4,500 times during a typical evolution run (30 generations × 30 individuals × 5 trials).