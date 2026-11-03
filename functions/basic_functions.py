import numpy as np
from scipy.spatial.distance import jensenshannon
import re
import bonesis
from optimised_functions import *
import matplotlib.pyplot as plt 
import sympy as sym

##################
# Functions for Simulation
##################


### Function to evaluate the Boolean rules at each step
def evaluate_rule(rules, nodes, bools):

    # Empty output (of boolean values)
    output = np.empty((0,0),dtype=bool)

    # Creating dictionary of the current boolean value of each node
    bools_dict = dict(zip(nodes,bools))

    # Evaluate the rule for each rule in the array
    for rule in rules:

        # Use the bools_dict to replace target names with their bool values
        el = bool(eval(rule, {}, bools_dict))
        output = np.append(output,el)

    return(output)
    
    
### Function to calculate all possible asynchronous updates
def async_update(bool_val, input_val):
    if ((bool_val == False) & (input_val == True)):
        return(True)
    elif((bool_val == True) & (input_val == False)):
        return(True)
    else:
        return(False)
        
 
### Code for getting the distributions of NODES from a run
def nodedist(run,nodes,doplot=False):

    # Adding up every column of the run matrix
    test = np.sum(run,axis=0)

    # Normalising the array
    test = test/len(run)

    # Either plot the results or return them
    if doplot:

        plt.figure(figsize=(10,4))
        plt.bar(nodes,test)

    else:

        return(test)
      
      
####################
# Main Noisy Simulation Function
####################
  
def noisy_run_optimised(nodes, rules, num_nodes, run_len, p_noise, track=False, stable=False, isnoise=False):
     
    # Defining number of nodes
    N = num_nodes

    # Creating empty matrix with 13 columns ready for states to be appended (and empty array for probabilities)
    states = np.empty((0,N))
    state_probs = []

    # Creating matrix of full simulation
    if track:
        tracked_states = np.empty((0,N))

    # Tracking whether the state is stable or not
    if stable:
        stables = []
    
    # Track whether a change is noise or not
    if isnoise:
        noises = []

    # Setting random initial conditions
    bools = np.random.choice((True, False), size=N, p=[0.5, 0.5])

    # Evaluate the rules
    boolinput = evaluate_rule(rules,nodes,bools)

    # Calculate async transitions
    asyncs = np.array([async_update(x, y) for x, y in zip(bools, boolinput)])

    # Begin the full simulation
    for i in range(run_len):

        # Step 1: Check for asynchronous updates
        is_async = np.any(asyncs)

        # Checking to see whether there actually are any 
        if (is_async==True):

            # Step 2: Randomly select a node from this new subset
            node_to_update = np.random.choice(nodes[asyncs])
            #print(node_to_update)

            # Get index
            index_to_update = np.where(nodes == node_to_update)

            # Step 3: Update the Boolean value of the node
            if ((bools[index_to_update] == False) & (boolinput[index_to_update]==True)):

                # Inactive node is turned on
                bools[index_to_update] = True
                
                # Active node is turned off
            elif((bools[index_to_update] == True) & (boolinput[index_to_update]==False)):

                bools[index_to_update] = False

            else:
                print("uh oh")

            if stable:
                stables = np.append(stables,False)

        if (is_async==False):
            if stable:
                stables = np.append(stables,True) 
        ##################
        # Random noise step
        ##################

        

            # First of all this only happens with probability p_noise
        noise = np.random.uniform(0,1) < p_noise

        if noise:

            if isnoise:
                noises = np.append(noises,True)

            #print("noise!")

            # Randomly pick a node (unless it has no rule (i.e. 0 or 1))
            
            noisy_node = np.random.choice(nodes)
            noisy_index = np.where(noisy_node == nodes)


            if not (rules[noisy_index] in ['0','1']):
            # Reverse its Boolean value
                bools[noisy_index] = not bools[noisy_index]

        if (not noise):
            if (isnoise):
                noises = np.append(noises,False)


        ####################

        # Step 4: Reupdate the input vals and async variables
        boolinput = evaluate_rule(rules,nodes,bools)           
        asyncs = np.array([async_update(x, y) for x, y in zip(bools, boolinput)])
        
        ################
        # Now we do the matching code here
        ################

        matches = np.all(states == bools, axis=1)

        if track:
            tracked_states = np.vstack([tracked_states,bools])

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
    
    if (track and stable and isnoise):

        return(sorted_states, sorted_state_probs, tracked_states, stables, noises)
    
    elif(track and stable and (not isnoise)):

        return(sorted_states, sorted_state_probs, tracked_states, stables)
    
    elif(track and (not stable) and (not isnoise)):

        return(sorted_states, sorted_state_probs, tracked_states)
    
    else:

        return(sorted_states, sorted_state_probs)
        
        
##################
# Functions for Permuations and Comparisons
##################


### Code for turning sif network into a list of python boolean rules
def sir_to_array(sir, nodes):

    # Empty output
    output=[]

    for i in range(len(nodes)):

        # Pick a node    
        node = nodes[i]

        # Convert the rule in .sif format to a string
        rule = str(sir[node])

        # Changing every instance of '!' as a negation to 'not ' as for eval to work
        rule = re.sub(r'!([A-Za-z0-9_-]+)', r'(not \1)', rule)

        # Add to output of python boolean rules
        output = np.append(output,rule)

    return(output)
    
    
### Function for merging two matrices of states and their respective probabilities
def sim_union(mat1, mat2, vec1, vec2):
    # Ensure inputs are proper numpy arrays
    mat1 = np.asarray(mat1)
    mat2 = np.asarray(mat2)
    vec1 = np.asarray(vec1)
    vec2 = np.asarray(vec2)
    
    # Sticking two matrices on top of each other
    all_rows = np.vstack([mat1, mat2])

    # Making this matrix only contain unique rows, but keeping the indices of these rows
    unique_rows, inverse_idx = np.unique(all_rows, axis=0, return_inverse=True)

    # New columns full of nans the length of this new unique matrix
    vA_col = np.full(len(unique_rows), np.nan)
    vB_col = np.full(len(unique_rows), np.nan)

    # Split inverse indices correctly
    inverse_idx_A = inverse_idx[:len(mat1)]
    inverse_idx_B = inverse_idx[len(mat1):]
    
    # Fill from A - handle size mismatch gracefully
    for i, idx in enumerate(inverse_idx_A):
        if i < len(vec1):
            vA_col[idx] = vec1[i]
    
    # Fill from B - handle size mismatch gracefully
    for i, idx in enumerate(inverse_idx_B):
        if i < len(vec2):
            vB_col[idx] = vec2[i]

    # Sticking these two columns onto the matrix of unique states
    combined = np.hstack([unique_rows, vA_col[:, None], vB_col[:, None]])

    return combined
    
def sim_union2(mat1,mat2,vec1,vec2):

    # Sticking two matrices on top of each other
    all_rows = np.vstack([mat1,mat2])

    # Making this matrix only contain unique rows, but keeping the indices of these rows
    unique_rows, inverse_idx = np.unique(all_rows, axis=0, return_inverse=True)

    # New columns full of nans the length of this new unique matrix
    vA_col = np.full(len(unique_rows), np.nan)
    vB_col = np.full(len(unique_rows), np.nan)

    # Fill from A
    vA_col[inverse_idx[:len(mat1)]] = vec1
    # Fill from B
    vB_col[inverse_idx[len(mat1):]] = vec2

    # Sticking these two columns onto the matrix of unique states
    combined = np.hstack([unique_rows, vA_col[:, None], vB_col[:, None]])

    return(combined)
    

### Function for getting distribution of states from 'observed' data    
def data_to_dist(snapshot):

    snapshotstates = np.empty((0,snapshot.shape[1]))
    snapshotstateprobs = []

    for i in range(len(snapshot)):

        matches = np.all(snapshotstates == snapshot[i], axis=1)

        # Option 1: The state doesn't yet exist
        if (sum(matches)==0):

            # Add this state to the dataframe (and add a 1 to the state probs)
            snapshotstates = np.vstack([snapshotstates, snapshot[i]])
            snapshotstateprobs = np.append(snapshotstateprobs,[1])

        # Option 2: The state does exist
        else:

            # Add 1 to the states probability column
            matches_index = np.where(matches)[0]
            snapshotstateprobs[matches_index] += 1

    snapshotstateprobs = snapshotstateprobs/sum(snapshotstateprobs)

    # Outputting the ordered probabilities
    sorted_state_probs = np.sort(snapshotstateprobs)[::-1]
    sorted_states = snapshotstates[np.argsort(snapshotstateprobs)[::-1],]

    return(sorted_states, sorted_state_probs)
    
    
    
###########
# Functions for changing file type
###########

### Function for going from the 'Boolean expressions' file from CellCollective to a BoolNet file 
def exp_to_bnet(input_text):

    # Split text into lines
    lines = input_text.strip().split('\n')
    
    # Add the default beginning to a .bnet file
    output = ["# model in BoolNet format","# the header targets, factors is mandatory to be importable in the R package BoolNet"," ", "targets, factors"]
    
    for line in lines:
        if '=' not in line: continue
        
        # Split into target and logic
        target, logic = line.split('=', 1)

        # Remove parenthesis
        logic = re.sub(r'[()]', '', logic)
        
        # Replace operators
        logic = re.sub(r'\bAND\b', '&', logic)
        logic = re.sub(r'\bOR\b', ' | ', logic)
        logic = re.sub(r'\bNOT\b', '!', logic)

        # Clean up whitespace and format
        clean_target = re.sub(r'\s+', '', target)
        clean_logic = re.sub(r'\s+', '', logic)
        output.append(f"{clean_target}, {clean_logic}")
        
    return "\n".join(output)




### Function to go from a .bnet file to a generalised .sif file
def bnet_to_signed_sif(f):
    # Take all lines which are not part of the heading	
    lines = [line.strip() for line in f.splitlines() if line.strip() and not line.startswith('#') and not line.startswith("targets")]

    # We still use a set initially to handle duplicate interactions 
    # if the logic string references the same node twice.
    interactions = set()
    
    for line in lines:
        if ',' in line:
            # Split into target and logic	 
            target, logic = line.split(',', 1)
            target = target.strip()
            
            # This regex finds all words (nodes) in the logic string
            matches = re.finditer(r'(!|not\s+)?\b(\w+)\b', logic)
            
            for m in matches:
                prefix = m.group(1)
                regulator = m.group(2)
                
                # Filter out Boolean constants and keywords
                if regulator.lower() in ['true', 'false', 'and', 'or', 'not', '1', '0']:
                    continue
                
                # Determine sign: -1 if '!' or 'not' is present, else 1
                sign = "-1" if prefix else "1"
                interactions.add(f"{regulator} {sign} {target}")

    # Convert the set to a sorted list before returning
    # This ensures the output is identical for the same input every time.
    return sorted(list(interactions))
                
                
# Distance function between networks
def hamming_distance(netA, netB, N, gene_space):

    total_diff = 0
    total_variable_bits = 0
    
    for i in range(N):
        # Find which bit positions can vary for this gene
        # by checking all possible rules
        variable_positions = set()
        
        for possible_rule in gene_space[i]:
            for j in range(len(possible_rule)):
                # Check if this position differs across all possible rules
                for other_rule in gene_space[i]:
                    if possible_rule[j] != other_rule[j]:
                        variable_positions.add(j)
                        break
        
        # Count differences only at variable positions
        for j in variable_positions:
            if netA[i][j] != netB[i][j]:
                total_diff += 1
            total_variable_bits += 1
    
    return total_diff / total_variable_bits if total_variable_bits > 0 else 0
    
# Basic hamming
def basic_hamming(netA, netB):

    dist = 0
    bits = 0

    for i, arr in enumerate(netA):

        for j in range(len(arr)):

            if netA[i][j] != netB[i][j]:

                dist += 1
            
            bits += 1

    return(dist/bits)

def marktonot(char):
    char2 = str(char)
    char2 = re.sub(r'!([A-Za-z_]\w*)', r'(~\1)', char2)
    return(char2)

#################
# Main function for model loading
#################

### Setup function
def setup(model_path):

    ################
    ### Loading Influence Graph
    ################

    # Opening original text file

    with open(model_path+str('.txt'), 'r') as file:
        test = file.read()

    # Converting to .bnet file
    new_test = exp_to_bnet(test)

    with open(model_path+str('.bnet'), 'w') as file:
        file.write(new_test)

    # Load true network as a .bnet file
    truenet = bonesis.BooleanNetwork(model_path+str('.bnet'))

    with open(model_path+str('.bnet'), 'r') as file:
        test = file.read()

    # Converting to sif file for generality
    new_test = bnet_to_signed_sif(test)

    with open(model_path+str('.sif'), 'w') as file:
        file.write('\n'.join(new_test))

    # Loading network from influence graph
    dom = bonesis.InfluenceGraph.from_sif(model_path+str('.sif'),exact=True)
        
    # Random data for BoNesis to run
    data = {
    "zero": {n: 0 for n in dom}, # all nodes are 0  
    }

    # Run BoNesis
    bo = bonesis.BoNesis(dom, data)

    # Get vector of nodes
    nodes = np.array([str(x) for x in dom.nodes])

    # Order nodes to be consistent
    nodes = np.sort(nodes)

    # Counting number of networks
    N = len(nodes)

    #################
    ### Converting to Gene Space
    #################

    # Getting all possible functions per node
    projs = bo.local_functions()

    # Getting a dictionary of all rules and converting from Bonesis format
    rules_dict = projs.as_dict()
    # (reordering?)
    #rules_dict = {k: rules_dict[k] for k in nodes if k in rules_dict}
    rules_dict = {k: rules_dict[k] for k in nodes}
    rules_dict = {k: [marktonot(item) for item in v] for k, v in rules_dict.items()}

    print(rules_dict)

    # Converting dictionary to a list compatible with pygad
    gene_space = list(encodedallrules(nodes, rules_dict))[0]
    tt_vars = list(encodedallrules(nodes, rules_dict))[1]

    # Encoding for use in pygad
    indexed_gene_space = [list(range(len(g))) for g in gene_space]

    indexed_gene_space

    ##################
    #### Dictionaries for going between one and the other
    ##################

    # Dictionary for getting character rules from the strings
    lookup = []
    for gene in gene_space:
        reverse_map = {i: val for i, val in enumerate(gene)}
        lookup.append(reverse_map)


    ###############
    # Encoding true network
    ###############    

    truerule = {node: marktonot(rule) for node, rule in truenet.items()}

    # Add missing nodes to truerule with a recurrence relation
    for node in rules_dict.keys():
        if node not in truerule:
            truerule[node] = node  # Assign the rule as the node itself

    # Reorder truerule dictionary to match the order of nodes
    truerule = {node: truerule[node] for node in nodes}

    rules_only = [rule for node, rule in truerule.items()]

    truerules, truevars = encodedrules(rules_only, nodes)

    ###############
    # Printing information
    ###############
    print("Successfully loaded")
    print(f"Nodes: {len(dom.nodes)}, Edges: {len(dom.edges)}")

    return(N,nodes, lookup, tt_vars, indexed_gene_space, rules_dict, gene_space, truerules, truevars, dom)

# Simplifying Boolean expressions to avoid errors in BoNesis
def simplify_bnet(input_file, output_file):
    with open(input_file, 'r') as f:
        lines = f.readlines()

    new_lines = []
    
    for line in lines:
        line = line.strip()
        
        # Keep comments and the mandatory header as they are
        if not line or line.startswith('#') or line.startswith('targets,'):
            new_lines.append(line)
            continue
        
        # Split target and factor (usually comma-separated in BoolNet)
        if ',' in line:
            target, factor = line.split(',', 1)
            target = target.strip()
            factor = factor.strip()
            
            # 1. Prep for SymPy (replace '!' with '~')
            sympy_expr = factor.replace('!', '~')
            
            # 2. Find all unique node names (variables) in the expression
            # This regex finds words but excludes SymPy keywords/operators
            vars = set(re.findall(r'\b[a-zA-Z_]\w*\b', sympy_expr))
            
            try:
                # 3. Define symbols and simplify
                symbol_map = {v: sym.symbols(v) for v in vars}
                # eval allows us to treat the string as a SymPy object
                simplified = sym.simplify_logic(eval(sympy_expr, {"__builtins__": None}, symbol_map), form='dnf')
                
                # 4. Convert back to BoolNet format
                # SymPy uses '(', ')', '&', '|', and '~'
                clean_factor = str(simplified).replace('~', '!')
                
                new_lines.append(f"{target}, {clean_factor}")
                #print(f"Simplified {target}...")
            except Exception as e:
                #print(f"Could not simplify {target}: {e}")
                new_lines.append(line)
        else:
            new_lines.append(line)

    # Write the cleaned version to a new file
    with open(output_file, 'w') as f:
        f.write("\n".join(new_lines))
    #print(f"\nDone! Reduced model saved to: {output_file}")


def edited_setup(model_path):

    ################
    ### Loading Influence Graph
    ################

    # Opening original text file

    with open(model_path+str('.txt'), 'r') as file:
        test = file.read()

    # Converting to .bnet file
    new_test = exp_to_bnet(test)

    with open(model_path+str('.bnet'), 'w') as file:
        file.write(new_test)

    # Editing bnet to avoid logical redundancies
    simplify_bnet(f'{model_path}.bnet', f'{model_path}_edited.bnet')

    # Load true network as a .bnet file
    truenet = bonesis.BooleanNetwork(model_path+str('_edited.bnet'))

    with open(model_path+str('_edited.bnet'), 'r') as file:
        test = file.read()

    # Converting to sif file for generality
    new_test = bnet_to_signed_sif(test)

    with open(model_path+str('.sif'), 'w') as file:
        file.write('\n'.join(new_test))

    # Loading network from influence graph
    dom = bonesis.InfluenceGraph.from_sif(model_path+str('.sif'),exact=True)
        
    # Random data for BoNesis to run
    data = {
    "zero": {n: 0 for n in dom}, # all nodes are 0  
    }

    # Run BoNesis
    bo = bonesis.BoNesis(dom, data)

    # Get vector of nodes
    nodes = np.array([str(x) for x in dom.nodes])

    # Order nodes to be consistent
    nodes = np.sort(nodes)

    # Counting number of networks
    N = len(nodes)

    #################
    ### Converting to Gene Space
    #################

    # Getting all possible functions per node
    projs = bo.local_functions()

    # Getting a dictionary of all rules and converting from Bonesis format
    rules_dict = projs.as_dict()
    # (reordering?)
    #rules_dict = {k: rules_dict[k] for k in nodes if k in rules_dict}
    rules_dict = {k: rules_dict[k] for k in nodes}
    rules_dict = {k: [marktonot(item) for item in v] for k, v in rules_dict.items()}

    print(rules_dict)

    # Converting dictionary to a list compatible with pygad
    gene_space = list(encodedallrules(nodes, rules_dict))[0]
    tt_vars = list(encodedallrules(nodes, rules_dict))[1]

    # Encoding for use in pygad
    indexed_gene_space = [list(range(len(g))) for g in gene_space]

    indexed_gene_space

    ##################
    #### Dictionaries for going between one and the other
    ##################

    # Dictionary for getting character rules from the strings
    lookup = []
    for gene in gene_space:
        reverse_map = {i: val for i, val in enumerate(gene)}
        lookup.append(reverse_map)


    ###############
    # Encoding true network
    ###############    

    truerule = {node: marktonot(rule) for node, rule in truenet.items()}

    # Add missing nodes to truerule with a recurrence relation
    for node in rules_dict.keys():
        if node not in truerule:
            truerule[node] = node  # Assign the rule as the node itself

    # Reorder truerule dictionary to match the order of nodes
    truerule = {node: truerule[node] for node in nodes}

    rules_only = [rule for node, rule in truerule.items()]

    truerules, truevars = encodedrules(rules_only, nodes)

    ###############
    # Printing information
    ###############
    print("Successfully loaded")
    print(f"Nodes: {len(dom.nodes)}, Edges: {len(dom.edges)}")

    return(N,nodes, lookup, tt_vars, indexed_gene_space, rules_dict, gene_space, truerules, truevars, dom)

# Basic setup function for looking through all possible networks when we don't have a true network
def basic_setup(modelpath, seed):

    np.random.seed(seed)
    # Loading network from influence graph
    dom = bonesis.InfluenceGraph.from_sif(modelpath,exact=True)

    # Random data for BoNesis to run
    data = {
    "zero": {n: 0 for n in dom}, # all nodes are 0  
    }

    # Run BoNesis
    bo = bonesis.BoNesis(dom, data)

    # Get vector of nodes
    nodes = np.array([str(x) for x in dom.nodes])

    # Counting number of networks
    N = len(nodes)

    all_networks = np.empty((0,N))

    for bn in bo.boolean_networks(limit=10000): 

        all_networks = np.vstack([all_networks, sir_to_array(bn,nodes)])

    M = len(all_networks)

    print(M)

    # Only continue if we have a feasible number of networks
    if (M == 10000):

        print("Too many possible models")

    # Converting to encoded version
    all_networks = [np.char.replace(x, "not ", "~") for x in all_networks]
    superencodedrules = []
    superencodedvars = []

    for i in range(M):

        a, b = encodedrules(all_networks[i],nodes)

        superencodedrules.append(a)
        superencodedvars.append(b)

    # Picking a 'true network' at random
    randomnum = np.int64(np.random.sample(1)*M)
    truerule = superencodedrules[randomnum[0]]
    truevars = superencodedvars[randomnum[0]]
    truerun,a,b = noisy_run_optimised_jit(truerule,truevars,N,1000000,0.2)
    snapshot = truerun[(np.int16(np.random.sample(10000)*1000000))]
    truemat, truevec = data_to_dist(snapshot)

    return(superencodedrules, superencodedvars, truemat, truevec, randomnum, dom, nodes)


### Setup function

