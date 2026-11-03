from numba import njit, prange, types
from numba.typed import List
import numpy as np
from scipy.spatial.distance import jensenshannon
from functions import *
from optimised_functions import *

def simtomatandvec(run,N):

    states = np.empty((0,N))
    state_probs = []

    for i in range(len(run)):

        bools = run[i]

        matches = np.all(states == bools, axis=1)

        # Now we have two options.

        # Option 1: The state doesn't yet exist
        if (sum(matches)==0):

            # Add this state to the dataframe (and add a 1 to the state probs)
            states = np.vstack([states, bools])
            state_probs = np.append(state_probs,[1])

        # Option 2: The state does exist
        else:

            # Add 1 to the states probability column
            matches_index = np.where(matches)[0]
            state_probs[matches_index] += 1


    # Turning counts to probability
    state_probs = state_probs/sum(state_probs)

    # Outputting the ordered probabilities
    sorted_state_probs = np.sort(state_probs)[::-1]
    sorted_states = states[np.argsort(state_probs)[::-1],]

    truemat = sorted_states
    truevec = sorted_state_probs

    return(truemat, truevec)


#### Evaluate metric for every chromosome

# Defining parallel njit function for fast population sims
@njit(parallel=True)
def supersim(decoded_pop_numba, tt_vars, N, runs, prob, seed, pop_size, vector_type, inner_list_type):

    # Empty lists of matrices and vectors
    vecs = List.empty_list(vector_type)
    mats = List.empty_list(inner_list_type)
    # Indices to keep order
    indices = List.empty_list(types.int64)
    
    for i in prange(pop_size):
        a, mat1, vec1 = noisy_run_optimised_jit_seed(decoded_pop_numba[i], tt_vars, N, runs, prob, seed)
        
        vecs.append(vec1)
        mats.append(mat1)
        indices.append(i)
    
    return mats, vecs, indices


# Same parallel simulations but saving runs instead of mats and vecs
@njit(parallel=True)
def supersim_subset(decoded_pop_numba, tt_vars, N, runs, prob, seed, pop_size):

    # Empty list of runs and indices to keep order
    runss = np.empty((pop_size, runs, N), dtype=np.float64)
    indices = np.empty(pop_size, dtype=np.int64)
    
    for i in prange(pop_size):
        a, mat1, vec1 = noisy_run_optimised_jit_seed(decoded_pop_numba[i], tt_vars, N, runs, prob, seed)
        
        runss[i] = a
        indices[i] = i
    
    return runss, indices



# Distance metric
def metric(mat1, vec1,truemat, truevec, nodes):

    # Combined matrices of all states visited
    union = sim_union(mat1, truemat, vec1, truevec)

    # Getting relative probabilities of all states visited
    p = np.nan_to_num(union[:,len(nodes)], nan=0)
    q = np.nan_to_num(union[:,(len(nodes)+1)], nan=0)

    # Jensen-Shannon distance of empirical probabilities
    dist = jensenshannon(p,q)*(-1)

    return(dist)
    
# Distance metric but discounting states below a certain tolerance
def metric2(mat1, vec1,truemat, truevec, nodes, tol):

    # Combined matrices of all states visited
    union = sim_union(mat1, truemat, vec1, truevec)
    # Getting relative probabilities of all states visited
    p = np.nan_to_num(union[:,len(nodes)], nan=0)
    q = np.nan_to_num(union[:,(len(nodes)+1)], nan=0)

    # Getting peak of the total distribution
    peak = max(np.concatenate((p,q)))

    # Removing less observed states 
    idxs_to_keep = []

    for i in range(len(q)):

        if not ((p[i] < tol*peak) & (q[i] < tol*peak)):

            idxs_to_keep.append(i)
        
    p = [p[i] for i in idxs_to_keep]
    q = [q[i] for i in idxs_to_keep]

    # Jensen-Shannon distance of empirical probabilities
    dist = jensenshannon(p,q)*(-1)

    return(dist)


# Distance metric but discounting states below a certain tolerance, and subsetting to only certain nodes
def metric3(runs, truemat, truevec, columns, tol):

    # Only looking at certain genes
    runs = runs[:,columns]

    # Only looking at the resulting mat and vec of these genes
    runmat, runvec = simtomatandvec(runs, len(columns))

    # Combined matrices of all states visited
    union = sim_union(runmat, truemat, runvec, truevec)
    # Getting relative probabilities of all states visited
    p = np.nan_to_num(union[:,len(columns)], nan=0)
    q = np.nan_to_num(union[:,(len(columns)+1)], nan=0)

    # Getting peak of the total distribution
    peak = max(np.concatenate((p,q)))

    # Removing less observed states 
    idxs_to_keep = []

    for i in range(len(q)):

        if not ((p[i] < tol*peak) & (q[i] < tol*peak)):

            idxs_to_keep.append(i)
        
    p = [p[i] for i in idxs_to_keep]
    q = [q[i] for i in idxs_to_keep]

    # Jensen-Shannon distance of empirical probabilities
    dist = jensenshannon(p,q)*(-1)

    return(dist)

# Evaluation of metric for all elements of population
def popeval(pop,pop_size,runs,truemat,truevec,lookup,tt_vars,N,prob,seed,nodes,subset,columns):

    # Creating decoded input for numba
    decoded_pop = []

    # Changing from index form to numba sim form for every chrom
    for i in range(pop_size):

        decoded_rules = [lookup[j][rule] for j, rule in enumerate(pop[i])]

        decoded_pop.append(decoded_rules)   

    # Converting list of list of arrays to List of List of arrays
    decoded_pop_numba = List()

    for sub_list in decoded_pop:
        inner_typed = List()
        for arr in sub_list:
            inner_typed.append(arr)
        
        decoded_pop_numba.append(inner_typed)

    # Parallel simulating

    if subset:

        runss, indices = supersim_subset(decoded_pop_numba,tt_vars,N,runs,prob,seed,pop_size)

        # Create a mapping from index to position
        index_map = {indices[i]: i for i in range(len(indices))}
        # Reorder mats and vecs according to original order
        runss = [runss[index_map[i]] for i in range(pop_size)]

        # Evaluate metric
        met = [metric3(a, truemat, truevec, columns, 0.05) for a in runss]

    else:

        mats, vecs, indices = supersim(decoded_pop_numba,tt_vars,N,runs,prob,seed,pop_size,types.float64[:],types.ListType(types.float64[:]))

        # Create a mapping from index to position
        index_map = {indices[i]: i for i in range(len(indices))}
        # Reorder mats and vecs according to original order
        mats = [mats[index_map[i]] for i in range(pop_size)]
        vecs = [vecs[index_map[i]] for i in range(pop_size)]


        met = [metric2(a,b,truemat,truevec,nodes,0.05) for a,b in zip(mats, vecs)]

    return(met)    
    
    
    
###################   
# Genetic algorithm
################### 


# 1) Selection function with tournament option
def selection_func(pop, fitnesses, num_parents, selection_type="rank", tournament_size=3):

    if selection_type == "rank":
        # Rank all chroms by their fitness
        ranked_indices = np.argsort([-x for x in fitnesses])
        ranked_chroms = [pop[i] for i in ranked_indices]
        return ranked_chroms[0:num_parents]
    
    elif selection_type == "tournament":
        # Tournament selection
        parents = []
        for _ in range(num_parents):
            tournament_idx = np.random.choice(len(pop), tournament_size, replace=False)
            winner_idx = tournament_idx[np.argmax([fitnesses[i] for i in tournament_idx])]
            parents.append(pop[winner_idx].copy())
        return parents

# 2) Crossover function with tunable crossover probability
def crossover_func(N,parents, pop_size, crossover_prob=0.5):

    children = []

    for i in range(pop_size):
        parent1 = parents[np.random.choice(len(parents))]
        parent2 = parents[np.random.choice(len(parents))]

        child = np.zeros(N)

        # Pick random parent gene for each gene in the child
        for j in range(N):
            alpha = np.random.uniform(0, 1)
            if alpha < crossover_prob:
                child[j] = parent1[j]
            else:
                child[j] = parent2[j]

        children.append(child)

    return children

# 3) Mutation function - optimized to avoid unnecessary copies
def mutation_func(N,pop, rate, pop_size,indexed_gene_space):

    mut_pop = []

    for i in range(pop_size):
        chrom = pop[i].copy()
        mutated = False

        # Go through each gene with a random chance of mutation
        for j in range(N):
            chance = np.random.uniform(0, 1)

            if chance < rate:
                possible_genes = [item for item in indexed_gene_space[j] if item != chrom[j]]

                if len(possible_genes) > 0:
                    new_gene = np.random.choice(possible_genes)
                    chrom[j] = new_gene
                    mutated = True

        mut_pop.append(chrom)

    return mut_pop

# Basic hamming distance
def calculate_normalized_distance(list_a, list_b):
    total_diffs = 0
    total_elements = 0
    
    # Zip the lists to iterate through pairs of arrays
    for arr_a, arr_b in zip(list_a, list_b):
        # Safety check: ensures arrays have the same shape to compare them
        if arr_a.shape != arr_b.shape:
            raise ValueError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}")
            
        # Count how many elements are not equal
        diffs = np.count_nonzero(arr_a != arr_b)
        
        total_diffs += diffs
        total_elements += arr_a.size
        
    return total_diffs / total_elements if total_elements > 0 else 0

# 3.5) Alternative Mutation Function
def new_mutation_func(N,pop, rate, pop_size,gene_space,indexed_gene_space,num_tries):

    mut_pop = []

    for i in range(pop_size):
        chrom = pop[i].copy()

        # Changing to numba form
        chrom = [gene_space[i][j] for i, j in enumerate([round(x) for x in chrom])]

        # Go through each gene with a random chance of mutation
        for j in range(N):
            chance = np.random.uniform(0, 1)

            if chance < rate:
                possible_genes = [item for item in indexed_gene_space[j] if not np.all(item == chrom[j])]

                if len(possible_genes) > 0:

                    # Random sample
                    possible_gene_idxs = np.random.choice(len(possible_genes),size = min(len(possible_genes),num_tries))
                    possible_genes_numba = [gene_space[j][x] for x in possible_gene_idxs]

                    # Choose the one with the closest hamming distance
                    best_idx = np.argmin([calculate_normalized_distance(chrom[j],gene) for gene in possible_genes_numba])
                    
                    chrom[j] = possible_genes_numba[best_idx]

        # Translate back to index
        indexed_chrom = []
    
        for l, rule in enumerate(chrom):
            idx = next(j for j, item in enumerate(gene_space[l]) if np.array_equal(item, rule))
            indexed_chrom.append(idx)

        mut_pop.append(indexed_chrom)

    return mut_pop
    
    
import time
def myGA(N, nodes, truemat, truevec, lookup, tt_vars, prob, seed, pop_size, indexed_gene_space, num_gens, num_parents, mut_rate, runs,
          gene_space, truerules, num_tries, subset=False, columns=None, elite_size=5, selection_type="rank", crossover_prob=0.5, L=5, trackopt=False, mut_method=0):

    ### Random initial population of chromosomes
    pop = []

    for i in range(pop_size):

        chrom = np.zeros(N)

        for j in range(N):

            chrom[j] = np.random.choice(indexed_gene_space[j])

        pop.append(chrom)

    # Track top L solutions and their scores across all generations
    top_L_solutions = []  # List of tuples: (fitness, chromosome)
    fitness_per_gen = []

    # If so, track the scores and model distances at each generation
    if trackopt:
        gen_scores = [] 
        gen_model_dists = []

    ### Algorithm

    for gen in range(num_gens):

        # 1) Evaluate all chromosomes in population
        scores = popeval(pop,pop_size,runs,truemat,truevec,lookup,tt_vars,N,prob,seed,nodes,subset,columns)
        current_best = max(scores)
        fitness_per_gen.append(current_best)

        if trackopt:

            gen_scores.append(np.array(scores))

            # Track model distances also
            # 1.5) Evaluate model distance as well for all models
            numba_pop = [[gene_space[i][j] for i, j in enumerate([round(x) for x in chrom])] for chrom in pop]
            model_dists = [calculate_normalized_distance(chrom, truerules) for chrom in numba_pop]
            gen_model_dists.append(model_dists)        

        # 2) Update top L solutions across all generations
        for chrom, score in zip(pop, scores):
            top_L_solutions.append((score, chrom.copy()))
        
        # Sort by fitness (descending) and keep only top L
        top_L_solutions.sort(key=lambda x: x[0], reverse=True)
        top_L_solutions = top_L_solutions[:L]

        # 3) Generate parents by these scores
        parents = selection_func(pop, scores, num_parents, selection_type=selection_type)    

        # 4) Generate children
        children = crossover_func(N, parents, pop_size - elite_size, crossover_prob=crossover_prob)

        # 5) Random mutation in the children (two different possible methods)
        if mut_method==0:

            mut_children = mutation_func(N, children, mut_rate, pop_size - elite_size,indexed_gene_space)

        elif mut_method==1:

            mut_children = new_mutation_func(N, children, mut_rate, pop_size - elite_size, gene_space, indexed_gene_space, num_tries)

        # 6) Elitism: keep the best solutions from current population
        elite_indices = np.argsort([-x for x in scores])[:elite_size]
        elite = [pop[i].copy() for i in elite_indices]

        # 7) Let the children become the population
        pop = elite + mut_children

    # Extract top L chromosomes and scores
    top_L_scores = [x[0] for x in top_L_solutions]
    top_L_chroms = [x[1] for x in top_L_solutions]

    
    if not trackopt:
        return pop, top_L_chroms, top_L_scores, fitness_per_gen
    else:
        return pop, top_L_chroms, top_L_scores, fitness_per_gen, gen_scores, gen_model_dists