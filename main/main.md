main.py er indgangspunktet der binder alt sammen. Den har tre dele: 
1) setup, 
2) fitness-evaluator, og 
3) gem/visualiser.

# main
def main():
    config = load_config('config/config.yaml')
    np.random.seed(config['simulation'].get('global_seed', 0))
Linje 1: Læs YAML-filen ind som en nested Python-dictionary. Alt i systemet styres herfra.
Linje 2: Seed NumPy's globale RNG med seed 0. Det påvirker np.random.choice, np.random.uniform, np.random.normal osv. — alt det EA'en bruger (tournament selection, crossover-masker, mutation-noise, immigration). Samme seed → samme evolution → reproducerbare resultater.

simulator = Simulator(config)
Opretter simulatoren, som opretter Pitch-objektet med 12 segmenter og precomputed NumPy-arrays. Ingen robotter endnu — de oprettes i reset() for hvert run.

fitness_func = create_fitness_evaluator(simulator, config)
Laver en closure der wrapper simulatoren og fitness-funktionen sammen. Mere om denne nedenfor.

num_weights = NeuralNetworkController(config).get_num_weights()
Opretter et midlertidigt netværk bare for at spørge "hvor mange parametre har du?" Svaret er 46. Netværket kasseres med det samme — det bruges aldrig til simulering. Det er en lidt klodset måde at få tallet på, men det er robust: hvis nogen ændrer hidden_size til 8, returnerer metoden automatisk det rigtige tal (8×8 + 8 + 8×2 + 2 = 82).

EA-konfiguration
ea_config = EvolutionConfig(
        population_size=config['evolution']['population_size'],       # 30
        num_generations=config['evolution']['num_generations'],       # 30
        mutation_rate=config['evolution']['mutation_rate'],           # 0.1
        mutation_scale=config['evolution']['mutation_scale'],         # 0.3
        crossover_rate=config['evolution']['crossover_rate'],         # 0.8
        bounds=tuple(config['evolution']['weight_bounds']),           # (-2.0, 2.0)
        elitism=config['evolution']['elitism'],                       # 2
        tournament_size=config['evolution']['tournament_size'],       # 3
        immigrant_frac=config['evolution']['immigrant_frac']          # 0.10
    )
Overfører alle evolutionsparametre fra config-dictionaryen til en EvolutionConfig dataclass. Det er en ren data-overførsel — ingen beregning.
tuple() konverterer YAML-listen [-2.0, 2.0] til en tuple (-2.0, 2.0), fordi bounds forventes som tuple.

Vælg algoritme
if config['evolution']['algorithm'] == 'differential':
        ea = DifferentialEvolution(ea_config, F=config['evolution']['de_f'])
    else:
        ea = EvolutionaryAlgorithm(ea_config)

Begge klasser har samme run()-interface, så resten af main.py virker identisk uanset valget. Med default config (algorithm: 'ga') vælges den standard genetiske algoritme.
DE får en ekstra parameter F = 0.3 der styrer mutationsstyrken. GA'en bruger mutation_rate og mutation_scale i stedet.

Kør evolution
result = ea.run(fitness_func, num_weights, verbose=True)
```

**Her sker alt det tunge arbejde.** Denne ene linje trigger:
```
30 generationer × 30 individer × 5 trials × op til 5000 steps
= op til 22.5 millioner simulationssteps
Hvert step indeholder: 96 ray-segment intersections (sensorer), 1 NN forward pass, 10 fysik-substeps, 1 collision check, metrics-logging.
result er en EvolutionResult dataclass med de bedste 46 vægte, fitness-historik, og per-generations statistik.

# create_fitness_evaluator — closuren
def create_fitness_evaluator(simulator, config):
    fitness_fn = get_fitness_function(config['simulation']['fitness_function'], config)
    num_trials = config['simulation']['num_trials']
    l2_lambda = config.get('evolution', {}).get('l2_lambda', 1e-3)
fitness_fn: Henter Floreano-fitness closuren (der husker max_steps=5000 og max_cells=683.2).
num_trials: 5 — hvert individ evalueres 5 gange med forskellige startpositioner.
l2_lambda: 0.001 — styrken af L2-regularisering.

def evaluate(weights):
        total_fitness = 0.0
        for seed in range(num_trials):
            metrics = simulator.run(weights, random_seed=seed)
            total_fitness += fitness_fn(metrics)

        avg = total_fitness / num_trials
```

For hvert individ: kør 5 simulationer med seeds 0, 1, 2, 3, 4. Samme vægte, forskellige startpositioner. Gennemsnit af de 5 fitness-scores.

Lad os følge ét kald:
```
evaluate([0.82, -0.48, 1.18, ...])    ← 46 vægte

  seed 0: simulator.run → robot starter ved (-0.83, 0.45) → fitness = 0.62
  seed 1: simulator.run → robot starter ved (-0.31, -0.92) → fitness = 0.71
  seed 2: simulator.run → robot starter ved (-1.12, 0.18) → fitness = 0.58
  seed 3: simulator.run → robot starter ved (-0.67, 0.85) → fitness = 0.65
  seed 4: simulator.run → robot starter ved (-0.45, -0.33) → fitness = 0.69

  avg = (0.62 + 0.71 + 0.58 + 0.65 + 0.69) / 5 = 0.650

Gennemsnitttet reducerer variansen fra heldig/uheldig startposition. En controller der kun virker fra én position får et middelmådigt gennemsnit.
l2 = float(np.mean(weights * weights))
        return avg - l2_lambda * l2

    return evaluate
```

**L2-regularisering**: Straffer store vægte.
```
weights = [0.82, -0.48, 1.18, ...]
weights² = [0.672, 0.230, 1.392, ...]
mean(weights²) = ~1.33 (typisk for uniform [-2,2])

l2_penalty = 0.001 × 1.33 = 0.00133

final_fitness = 0.650 - 0.00133 = 0.6487
```

Penaltyen er minimal — 0.00133 vs. fitness ~0.65. Den afgør kun valget mellem to individer med næsten ens fitness. Effekten: hvis individ A har fitness 0.650 med store vægte (mean² = 2.0) og individ B har fitness 0.649 med små vægte (mean² = 0.5), vinder B:
```
A: 0.650 - 0.001 × 2.0 = 0.648
B: 0.649 - 0.001 × 0.5 = 0.6485  ← vinder!

Gem resultater
def save_results(result):
    os.makedirs('results', exist_ok=True)
    np.save('results/best_weights.npy', result.best_weights)
    np.save('results/fitness_history.npy', result.fitness_history)
```

`os.makedirs('results', exist_ok=True)` opretter mappen hvis den ikke findes. `exist_ok=True` forhindrer fejl hvis mappen allerede eksisterer.

`np.save` gemmer NumPy-arrays som binære filer. `.npy`-formatet bevarer dtype og shape, så `np.load` kan genskabe præcis det originale array. De to filer:
```
best_weights.npy:     46 floats — det bedste neurale netværk
fitness_history.npy:  30 floats — bedste fitness per generation

Visualisering
def animate_best(simulator, weights, config):
    simulator.run(weights, random_seed=0)
    trajectory = simulator.get_trajectory()
    np.save('results/trajectory.npy', np.array(trajectory))
Kør den bedste robot igen med seed 0 for at generere trajectory-data. get_trajectory() returnerer listen af (x, y, q) tuples fra RobotState.
plot_trajectory(trajectory, config, save_path='results/trajectory_plot.png')
Statisk plot: robotens sti på banen som en farvegradient fra blå (start) til rød (slut). Gemmes som PNG — virker altid, også på servere uden skærm.

try:
        animate_trajectory(trajectory, config, playback_speed=1.0)
    except Exception as e:
        print(f"Animation skipped (no display?): {e}")
```

Animation: matplotlib GUI-vindue med robotten der bevæger sig i real-time med synlige sensorstråler og voksende spor. `try/except` fordi det kræver et display — på en headless server (f.eks. en universitets-klynge) fejler `plt.show()`, og animationen springes over uden at crashe programmet.

---

### Det fulde flow visuelt
```
main()
│
├─ load_config('config.yaml')           ← læs alle parametre
├─ np.random.seed(0)                    ← seed EA'en
├─ Simulator(config)                    ← opret bane
├─ create_fitness_evaluator(sim, cfg)   ← wrap sim + fitness i closure
├─ NeuralNetworkController(cfg)         ← spørg: hvor mange vægte? (46)
├─ EvolutionConfig(...)                 ← pak EA-parametre ind
├─ EvolutionaryAlgorithm(ea_config)     ← opret GA
│
├─ ea.run(fitness_func, 46)             ← KØR EVOLUTION (al beregning)
│   │
│   ├─ initialize_population(46)        ← 30 × 46 tilfældige vægte
│   │
│   └─ for gen in 0..29:
│       ├─ evaluate_population          ← 30 individer × 5 trials × 5000 steps
│       ├─ gem statistik
│       └─ create_next_generation       ← 2 eliter + 3 immigranter + 25 børn
│
├─ save_results(result)                 ← gem best_weights.npy + fitness_history.npy
├─ plot_results(result)                 ← plot konvergenskurve
└─ animate_best(sim, weights, cfg)      ← visualiser bedste robot



# seed
global_seed = 0
    │
    ├─ np.random.seed(0)
    │   └─ styrer al EA-tilfældighed (30 generationer af selektion/crossover/mutation)
    │
    └─ uafhængigt:
        │
        ├─ simulator.run(weights, seed=0) → rng = default_rng(0) → startpos A
        ├─ simulator.run(weights, seed=1) → rng = default_rng(1) → startpos B
        ├─ simulator.run(weights, seed=2) → rng = default_rng(2) → startpos C
        ├─ simulator.run(weights, seed=3) → rng = default_rng(3) → startpos D
        └─ simulator.run(weights, seed=4) → rng = default_rng(4) → startpos E