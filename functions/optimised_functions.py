from numba import njit
from numba import types
from numba.typed import List
from sympy import symbols, sympify
from itertools import product
import numpy as np
import re

############
# Functions for encoding logical rules
############

### Function for converting between DNF and truth table format
def dnf_to_tt(dnf_expr_str):
    # Convert string to sympy expression
    expr = sympify(dnf_expr_str)
    
    # Get all variables used in the expression
    variables = sorted(expr.free_symbols, key=lambda x: x.name)
    
    # Generate all combinations of truth values
    combinations = list(product([False, True], repeat=len(variables)))
    
    # Evaluate the expression for each combination
    result_array = []
    for combo in combinations:
        env = dict(zip(variables, combo))
        result = expr.subs(env)
        result_array.append(int(bool(result)))
    
    return result_array, [str(val) for val in variables]
    
    
### Function for encoding nodes and rules to integer truth table format
def encodedrules(rules,nodes):

    # Creating blank arrays
    tt_rules = []
    tt_rules_vars = []
    
    # Going through each rule and doing conversion
    for i in range(len(rules)):

        val1, val2 = dnf_to_tt(rules[i])

        val2 = [int(np.where(v==nodes)[0][0]) for v in val2]

        val1 = np.array(val1, dtype=np.int64)
        val2 = np.array(val2, dtype=np.int64)

        tt_rules.append(val1)
        tt_rules_vars.append(val2)

    return(tt_rules, tt_rules_vars)
    
# Function for encoding all possible rules per node into truth table format
def encodedallrules(nodes, rules_dict):

    tt_rules_vars = []
    tt_rules = []

    for i in range(len(nodes)):

        node = nodes[i]
        rules = rules_dict[node]

        # Creating blank arrays
        tt_rule = []
        tt_rules_var = []

        # Look through every possible rule
        for j in range(len(rules)):

            val1, val2 = dnf_to_tt(rules[j])

            val2 = [int(np.where(v==nodes)[0][0]) for v in val2]

            val1 = np.array(val1, dtype=np.int64)
            val2 = np.array(val2, dtype=np.int64)

            tt_rule.append(val1)
            tt_rules_var.append(val2)

        tt_rules.append(tt_rule)
        tt_rules_vars.append(tt_rules_var[0])

    return(tt_rules, tt_rules_vars)
    
    
##############
# Functions for optimised simulation
##############

# Functions for replicating 'eval' function with only numpy
@njit
def binary_to_index(bits):
    idx = 0
    for b in bits:
        idx = (idx << 1) | b
    return idx

@njit
def jit_evaluate_rule(state, tt_rules_var, tt_rule):
    # Extract the relevant variables
    N = len(tt_rules_var)
    bits = [0] * N
    for i in range(N):
        bits[i] = state[tt_rules_var[i]]

    idx = binary_to_index(bits)
    return tt_rule[idx]

@njit
def jit_evaluate_rules(state,tt_rules_vars,tt_rules):

    output = np.zeros(shape=len(state),dtype=np.int64)
    for i in range(len(state)):
        output[i] = jit_evaluate_rule(state,tt_rules_vars[i],tt_rules[i])

    return(output)
    
    
# Functions for checking for asynchronous updates   
@njit
def jit_async_update(bool_val, input_val):
    if ((bool_val == 0) & (input_val == 1)):
        return(1)
    elif((bool_val == 1) & (input_val == 0)):
        return(1)
    else:
        return(0)
    
@njit
def jit_async_updates(bools,boolinput):

    N = len(bools)
    output = np.zeros(shape=N,dtype=np.int64)

    for i in range(N):

        output[i] = jit_async_update(bools[i],boolinput[i])

    return(output)
    

# Jit version of np.any 
@njit
def jitany(x,val):

    istrue = False

    for i in range(len(x)):

        if (x[i]==val):

            istrue = True

    return(istrue)
    

# Jit version of bool applied to an array x
@njit
def jitbooleanise(x):

    output = np.empty(len(x),dtype=np.bool)

    for i in range(len(x)):

        output[i] = np.bool_(x[i])

    return(output)
   
   
@njit
def jit_matches(x,array):

    N = len(x)

    matches = []

    for i in range(N):

        xstate = x[i]

        isall = True

        M = len(xstate)

        for j in range(M):
            
            if (xstate[j] != array[j]):

                isall = False

        if(isall):

            matches.append(i)


    return(matches)
    
    
###########
# Main simulation function
###########

@njit
def noisy_run_optimised_jit(tt_rules,tt_rules_vars,num_nodes,run_len,p_noise):

    trackstates = List.empty_list(types.float64[:])
    stateprobs = List.empty_list(types.float64)	
     
    # Defining number of nodes
    N = num_nodes

    indexes = np.arange(num_nodes)

    # Creating empty list ready for rows to be appended (converted to array later) (same for state probabilities)
    states = np.zeros((run_len, num_nodes),dtype=np.int64)

    # Setting random initial conditions
    bools = np.random.randint(0, 2, size=N)

    # Evaluate the rules
    boolinput = jit_evaluate_rules(bools,tt_rules_vars,tt_rules)

    # Calculate async transitions
    asyncs = jit_async_updates(bools,boolinput)


    ###### Begin the full simulation
    for i in range(run_len):

        # Step 1: Check for asynchronous updates
        is_async = jitany(asyncs,1)

        # Checking to see whether there actually are any 
        if (is_async==True):

            async_indexes = indexes[jitbooleanise(asyncs)]
            rand_int = np.random.randint(0,len(async_indexes))
            index_to_update = async_indexes[rand_int]

            # Step 3: Update the Boolean value of the node
            if ((bools[index_to_update] == 0) & (boolinput[index_to_update]==1)):

                # Inactive node is turned on
                bools[index_to_update] = 1
                
                # Active node is turned off
            elif((bools[index_to_update] == 1) & (boolinput[index_to_update]==0)):

                bools[index_to_update] = 0

        ##################
        # Random noise step
        ##################

        # First of all this only happens with probability p_noise
        noise = np.random.uniform(0,1) < p_noise

        if noise:

            # Randomly pick a node (unless it has no rule (i.e. 0 or 1))
            noise_rand_int = np.random.randint(0,len(indexes))
            noise_index_to_update = indexes[noise_rand_int]

            # Reverse its Boolean value
            bools[noise_index_to_update] = abs(1-bools[noise_index_to_update])

        # Step 4: Reupdate the input vals and async variables
        boolinput = jit_evaluate_rules(bools,tt_rules_vars,tt_rules)
        asyncs = jit_async_updates(bools,boolinput)
        
        # Step 5: Record state
        states[i,:] = bools

        # Record state for truemat and truevec
        dat = bools.astype(np.float64)

        matches = jit_matches(trackstates,dat)

        # Option 1: State does not yet exist
        if (sum(matches)==0):

            trackstates.append(dat)
            stateprobs.append(1)

         #Option 2: does exist
        else:

            stateprobs[matches[0]] += 1
    

    tot = sum(stateprobs)

    stateprobs2 = np.zeros(len(stateprobs))

    for i in range(len(stateprobs)):

        stateprobs2[i] = stateprobs[i]/tot

    sorted_state_probs = np.sort(stateprobs2)[::-1]
    
    sorted_prob_indices = np.argsort(stateprobs2)[::-1]
    sorted_states = List.empty_list(types.float64[:])
    for i in range(len(sorted_prob_indices)):

        sorted_states.append(trackstates[sorted_prob_indices[i]])



    return(states,sorted_states,sorted_state_probs)
    
    
    
# Same thing but with a set.seed option for less stochasticity
@njit
def noisy_run_optimised_jit_seed(tt_rules,tt_rules_vars,num_nodes,run_len,p_noise,seed):

    np.random.seed(seed)

    trackstates = List.empty_list(types.float64[:])
    stateprobs = List.empty_list(types.float64)
    #trackstates.clear()
    #stateprobs.clear()
     
    # Defining number of nodes
    N = num_nodes

    indexes = np.arange(num_nodes)

    # Creating empty list ready for rows to be appended (converted to array later) (same for state probabilities)
    states = np.zeros((run_len, num_nodes),dtype=np.int64)

    # Setting random initial conditions
    bools = np.random.randint(0, 2, size=N)

    # Evaluate the rules
    boolinput = jit_evaluate_rules(bools,tt_rules_vars,tt_rules)

    # Calculate async transitions
    asyncs = jit_async_updates(bools,boolinput)


    ###### Begin the full simulation
    for i in range(run_len):

        # Step 1: Check for asynchronous updates
        is_async = jitany(asyncs,1)

        # Checking to see whether there actually are any 
        if (is_async==True):

            async_indexes = indexes[jitbooleanise(asyncs)]
            rand_int = np.random.randint(0,len(async_indexes))
            index_to_update = async_indexes[rand_int]

            # Step 3: Update the Boolean value of the node
            if ((bools[index_to_update] == 0) & (boolinput[index_to_update]==1)):

                # Inactive node is turned on
                bools[index_to_update] = 1
                
                # Active node is turned off
            elif((bools[index_to_update] == 1) & (boolinput[index_to_update]==0)):

                bools[index_to_update] = 0

        ##################
        # Random noise step
        ##################

        # First of all this only happens with probability p_noise
        noise = np.random.uniform(0,1) < p_noise

        if noise:

            # Randomly pick a node (unless it has no rule (i.e. 0 or 1))
            noise_rand_int = np.random.randint(0,len(indexes))

            # Avoid changing the bit that was just updated before
            while indexes[noise_rand_int] == index_to_update:
                noise_rand_int = np.random.randint(0,len(indexes))

            noise_index_to_update = indexes[noise_rand_int]

            # Reverse its Boolean value
            bools[noise_index_to_update] = abs(1-bools[noise_index_to_update])

        # Step 4: Reupdate the input vals and async variables
        boolinput = jit_evaluate_rules(bools,tt_rules_vars,tt_rules)
        asyncs = jit_async_updates(bools,boolinput)
        
        # Step 5: Record state
        states[i,:] = bools

        # Record state for truemat and truevec
        dat = bools.astype(np.float64)

        matches = jit_matches(trackstates,dat)

        # Option 1: State does not yet exist
        if (sum(matches)==0):

            trackstates.append(dat)
            stateprobs.append(1)

         #Option 2: does exist
        else:

            stateprobs[matches[0]] += 1
    

    tot = sum(stateprobs)

    stateprobs2 = np.zeros(len(stateprobs))

    for i in range(len(stateprobs)):

        stateprobs2[i] = stateprobs[i]/tot

    sorted_state_probs = np.sort(stateprobs2)[::-1]
    
    sorted_prob_indices = np.argsort(stateprobs2)[::-1]
    sorted_states = List.empty_list(types.float64[:])
    for i in range(len(sorted_prob_indices)):

        sorted_states.append(trackstates[sorted_prob_indices[i]])



    return(states,sorted_states,sorted_state_probs)
    
# Same function starting at a specified initial state
@njit
def noisy_run_optimised_jit_seed_init(tt_rules,tt_rules_vars,num_nodes,run_len,p_noise,seed,init):

    np.random.seed(seed)

    trackstates = List.empty_list(types.float64[:])
    stateprobs = List.empty_list(types.float64)
    #trackstates.clear()
    #stateprobs.clear()
     
    # Defining number of nodes
    N = num_nodes

    indexes = np.arange(num_nodes)

    # Creating empty list ready for rows to be appended (converted to array later) (same for state probabilities)
    states = np.zeros((run_len, num_nodes),dtype=np.int64)

    # Setting random initial conditions
    bools = init.copy()
    states[0,:] = bools

    # Evaluate the rules
    boolinput = jit_evaluate_rules(bools,tt_rules_vars,tt_rules)

    # Calculate async transitions
    asyncs = jit_async_updates(bools,boolinput)


    ###### Begin the full simulation
    for i in range(1,run_len):

        # Step 1: Check for asynchronous updates
        is_async = jitany(asyncs,1)

        # Checking to see whether there actually are any 
        if (is_async==True):

            async_indexes = indexes[jitbooleanise(asyncs)]
            rand_int = np.random.randint(0,len(async_indexes))
            index_to_update = async_indexes[rand_int]

            # Step 3: Update the Boolean value of the node
            if ((bools[index_to_update] == 0) & (boolinput[index_to_update]==1)):

                # Inactive node is turned on
                bools[index_to_update] = 1
                
                # Active node is turned off
            elif((bools[index_to_update] == 1) & (boolinput[index_to_update]==0)):

                bools[index_to_update] = 0

        else:
            index_to_update = -1

        ##################
        # Random noise step
        ##################

        # First of all this only happens with probability p_noise
        noise = np.random.uniform(0,1) < p_noise

        if noise:

            # Randomly pick a node (unless it has no rule (i.e. 0 or 1))
            noise_rand_int = np.random.randint(0,len(indexes))

            # Avoid changing the bit that was just updated before
            while indexes[noise_rand_int] == index_to_update:
                noise_rand_int = np.random.randint(0,len(indexes))

            noise_index_to_update = indexes[noise_rand_int]

            # Reverse its Boolean value
            bools[noise_index_to_update] = abs(1-bools[noise_index_to_update])

        # Step 4: Reupdate the input vals and async variables
        boolinput = jit_evaluate_rules(bools,tt_rules_vars,tt_rules)
        asyncs = jit_async_updates(bools,boolinput)
        
        # Step 5: Record state
        states[i,:] = bools

        # Record state for truemat and truevec
        dat = bools.astype(np.float64)

        matches = jit_matches(trackstates,dat)

        # Option 1: State does not yet exist
        if (sum(matches)==0):

            trackstates.append(dat)
            stateprobs.append(1)

         #Option 2: does exist
        else:

            stateprobs[matches[0]] += 1
    

    tot = sum(stateprobs)

    stateprobs2 = np.zeros(len(stateprobs))

    for i in range(len(stateprobs)):

        stateprobs2[i] = stateprobs[i]/tot

    sorted_state_probs = np.sort(stateprobs2)[::-1]
    
    sorted_prob_indices = np.argsort(stateprobs2)[::-1]
    sorted_states = List.empty_list(types.float64[:])
    for i in range(len(sorted_prob_indices)):

        sorted_states.append(trackstates[sorted_prob_indices[i]])



    return(states,sorted_states,sorted_state_probs)
    

