import numpy as np
from typing import Callable, Tuple, List, Dict
from dataclasses import dataclass


def _reflect_bounds(x: np.ndarray, low: float, high: float) -> np.ndarray:
    """
    Reflect values into [low, high] instead of clipping.
    This prevents the population from sticking to hard bounds.
    """
    if low >= high:
        raise ValueError("low must be < high")

    width = high - low
    y = (x - low) % (2 * width)
    y = np.where(y > width, 2 * width - y, y)
    return low + y


@dataclass
class EvolutionConfig:
    """Configuration for the evolutionary algorithm."""
    population_size: int
    num_generations: int
    mutation_rate: float
    mutation_scale: float
    crossover_rate: float
    bounds: Tuple[float, float]
    elitism: int = 2
    tournament_size: int = 3
    immigrant_frac: float = 0.10
    crossover_type: str = 'uniform'   # 'uniform' or 'single_point'


@dataclass
class EvolutionResult:
    """Result from evolutionary optimization."""
    best_weights: np.ndarray
    best_fitness: float
    fitness_history: List[float]
    generation_stats: List[Dict]
    total_evaluations: int


class EvolutionaryAlgorithm:
    """
    A simple, customizable evolutionary algorithm.

    Uses tournament selection, uniform crossover, Gaussian mutation, and elitism.
    """

    def __init__(self, config: EvolutionConfig):
        self.config = config
        self.population = None
        self.fitness_values = None
        self.best_individual = None
        self.best_fitness = float('-inf')
        self.fitness_history = []
        self.generation_stats = []
        self.total_evaluations = 0

    def initialize_population(self, num_weights: int) -> None:
        """Create initial random population within bounds."""
        low, high = self.config.bounds
        self.population = np.random.uniform(
            low, high,
            size=(self.config.population_size, num_weights)
        )
        self.fitness_values = np.full(self.config.population_size, float('-inf'))

    def initialize_population_seeded(self, num_weights: int,
                                     seed_weights: np.ndarray,
                                     seed_fraction: float = 0.7,
                                     num_elite_copies: int = 2,
                                     seed_mutation_scale: float = 0.2) -> None:
        """
        Create initial population seeded from previous stage weights.

        The population is built in three parts:
          1. Elite copies:  exact copies of the seed weights (preserved unchanged)
          2. Mutated seeds: copies of seed weights with Gaussian noise added
          3. Random:        fresh random individuals for diversity

        If seed_weights is 2D (multiple individuals from top-N), mutated seeds
        are drawn uniformly from all provided individuals.

        Parameters
        ----------
        num_weights : int
            Number of parameters per individual.
        seed_weights : np.ndarray
            Shape (num_weights,) for a single individual, or
            shape (N, num_weights) for top-N individuals.
        seed_fraction : float
            Fraction of population to seed (including elite copies).
            The rest are random immigrants.
        num_elite_copies : int
            How many exact (unmutated) copies of the best seed to keep.
        seed_mutation_scale : float
            Std of Gaussian noise applied to seeded individuals.
        """
        low, high = self.config.bounds
        pop_size = self.config.population_size

        # Normalize seed_weights to 2D
        if seed_weights.ndim == 1:
            seed_weights = seed_weights.reshape(1, -1)

        if seed_weights.shape[1] != num_weights:
            raise ValueError(
                f"Seed weights have {seed_weights.shape[1]} params, "
                f"but network expects {num_weights}"
            )

        num_seeded = int(round(pop_size * seed_fraction))
        num_seeded = max(num_elite_copies, min(num_seeded, pop_size))
        num_random = pop_size - num_seeded

        population = []

        # 1. Elite copies (exact, unmutated — always from the best = first row)
        for _ in range(num_elite_copies):
            population.append(seed_weights[0].copy())

        # 2. Mutated seeds (drawn from all provided seed individuals)
        num_mutated = num_seeded - num_elite_copies
        for _ in range(num_mutated):
            # Pick a random seed individual (if multiple were provided)
            idx = np.random.randint(seed_weights.shape[0])
            individual = seed_weights[idx].copy()
            noise = np.random.normal(0, seed_mutation_scale, num_weights)
            individual += noise
            individual = _reflect_bounds(individual, low, high)
            population.append(individual)

        # 3. Random immigrants
        if num_random > 0:
            randoms = np.random.uniform(low, high, size=(num_random, num_weights))
            population.extend(list(randoms))

        self.population = np.array(population)
        self.fitness_values = np.full(pop_size, float('-inf'))

    def evaluate_population(self, fitness_func: Callable, pool=None) -> None:
        """Evaluate all individuals and track the global best.
        
        If pool is provided, evaluations run in parallel across worker processes.
        Otherwise, evaluations run sequentially (original behavior).
        """
        if pool is not None:
            self.fitness_values = np.array(pool.map(fitness_func, list(self.population)))
            self.total_evaluations += self.config.population_size
        else:
            for i in range(self.config.population_size):
                self.fitness_values[i] = fitness_func(self.population[i])
                self.total_evaluations += 1

        best_idx = np.argmax(self.fitness_values)
        if self.fitness_values[best_idx] > self.best_fitness:
            self.best_fitness = self.fitness_values[best_idx]
            self.best_individual = self.population[best_idx].copy()

    def tournament_selection(self) -> np.ndarray:
        """Select an individual using tournament selection."""
        indices = np.random.choice(
            self.config.population_size,
            size=self.config.tournament_size,
            replace=False
        )
        tournament_fitness = self.fitness_values[indices]
        winner_idx = indices[np.argmax(tournament_fitness)]
        return self.population[winner_idx].copy()

    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Crossover two parents based on configured crossover_type."""
        if np.random.random() > self.config.crossover_rate:
            return parent1.copy(), parent2.copy()

        if self.config.crossover_type == 'single_point':
            return self._single_point_crossover(parent1, parent2)
        else:
            return self._uniform_crossover(parent1, parent2)

    def _uniform_crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Uniform crossover: each gene independently from parent1 or parent2 (coin flip).

        Mixes parents thoroughly — every gene is independently assigned.
        Good for small genomes where genes are relatively independent.
        """
        mask = np.random.random(len(parent1)) < 0.5
        child1 = np.where(mask, parent1, parent2)
        child2 = np.where(mask, parent2, parent1)
        return child1, child2

    def _single_point_crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Single-point crossover: pick one cut point, swap everything after it.

        Preserves contiguous blocks of genes (e.g. all weights for one layer).
        Good when adjacent genes in the genome encode related functionality,
        which is the case for neural network weight vectors where
        weights1, bias1, weights2, bias2 are packed sequentially.

        Example with cut point at index 3:
          parent1: [A A A | B B B]
          parent2: [C C C | D D D]
          child1:  [A A A | D D D]
          child2:  [C C C | B B B]
        """
        point = np.random.randint(1, len(parent1))
        child1 = np.concatenate([parent1[:point], parent2[point:]])
        child2 = np.concatenate([parent2[:point], parent1[point:]])
        return child1, child2

    def mutate(self, individual: np.ndarray) -> np.ndarray:
        """Gaussian mutation with per-gene probability."""
        mutated = individual.copy()

        mutation_mask = np.random.random(len(individual)) < self.config.mutation_rate
        noise = np.random.normal(0, self.config.mutation_scale, len(individual))
        mutated[mutation_mask] += noise[mutation_mask]

        low, high = self.config.bounds
        mutated = _reflect_bounds(mutated, low, high)
        return mutated

    def create_next_generation(self) -> None:
        """Create new generation using elitism, immigration, selection, crossover, and mutation."""
        new_population = []

        # Elitism: keep the best individuals unchanged
        elite_indices = np.argsort(self.fitness_values)[-self.config.elitism:]
        for idx in elite_indices:
            new_population.append(self.population[idx].copy())

        # Random immigrants to maintain diversity
        num_immigrants = int(round(self.config.population_size * self.config.immigrant_frac))
        num_immigrants = max(0, min(num_immigrants, self.config.population_size - len(new_population)))

        if num_immigrants > 0:
            low, high = self.config.bounds
            immigrants = np.random.uniform(low, high, size=(num_immigrants, self.population.shape[1]))
            new_population.extend(list(immigrants))

        # Fill the rest with offspring from tournament selection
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

    def get_generation_stats(self) -> Dict:
        """Calculate statistics for current generation."""
        return {
            'best': np.max(self.fitness_values),
            'worst': np.min(self.fitness_values),
            'mean': np.mean(self.fitness_values),
            'std': np.std(self.fitness_values),
        }

    def run(self, fitness_func: Callable, num_weights: int, verbose: bool = True,
            pool=None, seed_config: dict = None) -> EvolutionResult:
        """
        Run the evolutionary algorithm.

        Args:
            fitness_func: Function that takes weights and returns fitness (higher = better)
            num_weights: Number of weights in the neural network
            verbose: Print progress
            pool: multiprocessing.Pool for parallel evaluation (None = sequential)
            seed_config: Optional dict with seeding parameters:
                         {'weights': np.ndarray, 'seed_fraction': float,
                          'num_elite_copies': int, 'seed_mutation_scale': float}

        Returns:
            EvolutionResult with best weights and statistics
        """
        if seed_config is not None:
            self.initialize_population_seeded(
                num_weights,
                seed_weights=seed_config['weights'],
                seed_fraction=seed_config.get('seed_fraction', 0.7),
                num_elite_copies=seed_config.get('num_elite_copies', 2),
                seed_mutation_scale=seed_config.get('seed_mutation_scale', 0.2),
            )
            if verbose:
                n_seeded = int(round(self.config.population_size * seed_config.get('seed_fraction', 0.7)))
                n_random = self.config.population_size - n_seeded
                print(f"Seeded population: {n_seeded} from previous weights, {n_random} random")
        else:
            self.initialize_population(num_weights)

        if verbose:
            print(f"Starting evolution with {self.config.population_size} individuals")
            print(f"Optimizing {num_weights} parameters")
            if pool is not None:
                print(f"Using parallel evaluation")
            print("-" * 60)

        for generation in range(self.config.num_generations):
            self.evaluate_population(fitness_func, pool=pool)

            stats = self.get_generation_stats()
            self.generation_stats.append(stats)
            self.fitness_history.append(self.best_fitness)

            if verbose:
                print(f"Gen {generation + 1:3d} | "
                      f"Best: {stats['best']:8.2f} | "
                      f"Mean: {stats['mean']:8.2f} | "
                      f"Std: {stats['std']:6.2f} | "
                      f"Global Best: {self.best_fitness:.2f}")

            if generation < self.config.num_generations - 1:
                self.create_next_generation()

        if verbose:
            print("-" * 60)
            print(f"Evolution complete! Total evaluations: {self.total_evaluations}")
            print(f"Best fitness: {self.best_fitness:.2f}")

        return EvolutionResult(
            best_weights=self.best_individual,
            best_fitness=self.best_fitness,
            fitness_history=self.fitness_history,
            generation_stats=self.generation_stats,
            total_evaluations=self.total_evaluations
        )


class DifferentialEvolution(EvolutionaryAlgorithm):
    """
    Differential Evolution variant using the DE/rand/1/bin strategy.

    Mutation:  v = a + F * (b - c)
    Crossover: binomial
    Selection: greedy (trial vs target)
    """

    def __init__(self, config: EvolutionConfig, F: float = 0.8):
        super().__init__(config)
        self.F = F  # Differential weight (mutation strength)

    def differential_mutation(self, target_idx: int) -> np.ndarray:
        """DE mutation: v = a + F * (b - c)."""
        candidates = [i for i in range(self.config.population_size) if i != target_idx]
        a, b, c = np.random.choice(candidates, 3, replace=False)

        mutant = self.population[a] + self.F * (self.population[b] - self.population[c])

        low, high = self.config.bounds
        mutant = _reflect_bounds(mutant, low, high)
        return mutant

    def binomial_crossover(self, target: np.ndarray, mutant: np.ndarray) -> np.ndarray:
        """Binomial crossover: at least one gene always comes from mutant."""
        trial = target.copy()

        j_rand = np.random.randint(len(target))
        for j in range(len(target)):
            if np.random.random() < self.config.crossover_rate or j == j_rand:
                trial[j] = mutant[j]

        return trial

    def create_next_generation(self) -> None:
        """Create trial vectors via DE mutation + crossover, with optional immigration."""
        new_population = []
        new_fitness = []

        for i in range(self.config.population_size):
            mutant = self.differential_mutation(i)
            trial = self.binomial_crossover(self.population[i], mutant)
            new_population.append(trial)
            new_fitness.append(float('-inf'))

        # Immigration: replace some trials with random vectors
        num_immigrants = int(round(self.config.population_size * self.config.immigrant_frac))
        num_immigrants = max(0, min(num_immigrants, self.config.population_size))
        if num_immigrants > 0:
            low, high = self.config.bounds
            replace_idx = np.random.choice(self.config.population_size, size=num_immigrants, replace=False)
            for k in replace_idx:
                new_population[k] = np.random.uniform(low, high, size=self.population.shape[1])

        # Save targets for greedy selection in evaluate_population
        self._old_population = self.population.copy()
        self._old_fitness = self.fitness_values.copy()

        self.population = np.array(new_population)
        self.fitness_values = np.array(new_fitness)

    def evaluate_population(self, fitness_func: Callable, pool=None) -> None:
        """Evaluate trial vectors and apply greedy selection (trial vs target)."""

        # Generation 0: no targets yet, just evaluate normally
        if not hasattr(self, "_old_population") or not hasattr(self, "_old_fitness"):
            if pool is not None:
                self.fitness_values = np.array(pool.map(fitness_func, list(self.population)))
                self.total_evaluations += self.config.population_size
            else:
                for i in range(self.config.population_size):
                    self.fitness_values[i] = fitness_func(self.population[i])
                    self.total_evaluations += 1
        else:
            # Evaluate all trials (parallel or sequential)
            if pool is not None:
                trial_fitnesses = np.array(pool.map(fitness_func, list(self.population)))
                self.total_evaluations += self.config.population_size
            else:
                trial_fitnesses = np.empty(self.config.population_size)
                for i in range(self.config.population_size):
                    trial_fitnesses[i] = fitness_func(self.population[i])
                    self.total_evaluations += 1

            # Greedy selection: keep whichever is better (trial or target)
            for i in range(self.config.population_size):
                if self._old_fitness[i] >= trial_fitnesses[i]:
                    self.population[i] = self._old_population[i]
                    self.fitness_values[i] = self._old_fitness[i]
                else:
                    self.fitness_values[i] = trial_fitnesses[i]

            del self._old_population
            del self._old_fitness

        # Update global best
        best_idx = int(np.argmax(self.fitness_values))
        if self.fitness_values[best_idx] > self.best_fitness:
            self.best_fitness = float(self.fitness_values[best_idx])
            self.best_individual = self.population[best_idx].copy()