import math
import numpy as np
from scipy.linalg import solve
from scipy.sparse import lil_matrix, csr_matrix, isspmatrix
import scipy.sparse.linalg as spla
import math
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
from copy import deepcopy
import sympy

def compute_alpha_beta(v, D, k, c_ext, edges_to_nodes, data, junctions, flows, c_in, eps=0.1):
    """
    Linearize the analytic solution to express C_out in terms of C_in:
        C_out = alpha_e * C_in + beta_e
    This is done for the following 1D steady-state advection-diffusion-reaction problem:
        D c'' - v c' - k(c - c_ext) = 0

    Parameters:
        v (array-like): Array of edge velocities.
        D (float): Diffusion coefficient.
        k (float): Reaction rate constant.
        c_ext (float): External concentration.
        edges_to_nodes (dict): Mapping of edges to nodes.
        data (array-like): Edge data, including coordinates.
        junctions (dict): Junction information, including inlets and outlets.
        flows (array-like): Array of edge flows.
        c_in (float): Input concentration at boundary nodes.
        eps (float): Threshold for regime distinction (default: 0.1).

    Returns:
        A_lil (lil_matrix): Sparse matrix A.
        B (array): Load vector B.
    """
    n_edges = data.shape[0]
    n_nodes = len(junctions)
    L = np.linalg.norm(data[:,3:6] - data[:,0:3], axis=1)
    A_lil = lil_matrix((n_nodes, n_nodes), dtype=float)
    B = np.zeros(n_nodes)
    alphas = []
    betas = []
    for node, junction in junctions.items():
        if not junction['bc']:                  # if 'bc' is False, treat as interior node
            for edge in junction['outlets']:
                local_nodes = edges_to_nodes[edge]
                if D > (v[edge]**2/(4*k))*eps:      
                    discriminant = v[edge] ** 2 + 4 * D * k
                    lambda1 = (v[edge] + np.sqrt(discriminant)) / (2 * D)
                    lambda2 = (v[edge] - np.sqrt(discriminant)) / (2 * D)
                    numerator_alpha = (lambda1 + lambda2) * np.exp((lambda1 + lambda2) * L[edge])
                    denominator_alpha = lambda1 * np.exp(lambda1 * L[edge]) - lambda2 * np.exp(lambda2 * L[edge])
                    alpha = numerator_alpha / denominator_alpha
                    beta = 1 - alpha
                else:                               # if advection-dominated regime
                    if np.isclose(v[edge],0):
                        raise ValueError("Velocity v[edge] cannot be zero in advection-dominated regime.")
                    lambda1 = np.inf
                    lambda2 = -k/v[edge]
                    alpha = np.exp(lambda2*L[edge])
                    beta = 1 - alpha
                RHS = beta*c_ext
                B[node] += RHS * flows[edge]
                A_lil[node, local_nodes[0]] -= flows[edge] * alpha
            for edge in junction['inlets']:
                local_nodes = edges_to_nodes[edge]
                if D > (v[edge]**2/(4*k))*eps:
                    discriminant = v[edge] ** 2 + 4 * D * k
                    lambda1 = (v[edge] + np.sqrt(discriminant)) / (2 * D)
                    lambda2 = (v[edge] - np.sqrt(discriminant)) / (2 * D)
                    numerator_alpha = (lambda1 + lambda2) * np.exp((lambda1 + lambda2) * L[edge])
                    denominator_alpha = lambda1 * np.exp(lambda1 * L[edge]) - lambda2 * np.exp(lambda2 * L[edge])
                    alpha = numerator_alpha / denominator_alpha
                    beta = 1 - alpha
                else:
                    if np.isclose(v[edge],0):
                        raise ValueError("Velocity v[edge] cannot be zero in advection-dominated regime.")
                    lambda1 = np.inf
                    lambda2 = -k/v[edge]
                    alpha = np.exp(lambda2*L[edge])
                    beta = 1 - alpha
                RHS = beta*c_ext
                B[node] += 0.0
                A_lil[node, node] += flows[edge]
        elif len(junction['inlets']) > 0:
            for edge in junction['inlets']:
                if isinstance(c_in, float):
                    B[node] += c_in * flows[edge]
                    A_lil[node, node] += flows[edge]
                else:
                    B[node] += c_in[node] * flows[edge]
                    A_lil[node, node] += flows[edge]
        elif len(junction['outlets']) > 0:
            for edge in junction['outlets']:
                local_nodes = edges_to_nodes[edge]
                if D > (v[edge]**2/(4*k))*eps:
                    discriminant = v[edge] ** 2 + 4 * D * k
                    lambda1 = (v[edge] + np.sqrt(discriminant)) / (2 * D)
                    lambda2 = (v[edge] - np.sqrt(discriminant)) / (2 * D)
                    numerator_alpha = (lambda1 + lambda2) * np.exp((lambda1 + lambda2) * L[edge])
                    denominator_alpha = lambda1 * np.exp(lambda1 * L[edge]) - lambda2 * np.exp(lambda2 * L[edge])
                    alpha = numerator_alpha / denominator_alpha
                    beta = 1 - alpha
                else:
                    if np.isclose(v[edge],0):
                        raise ValueError("Velocity v[edge] cannot be zero in advection-dominated regime.")
                    lambda1 = np.inf
                    lambda2 = -k/v[edge]
                    alpha = np.exp(lambda2*L[edge])
                    beta = 1 - alpha
                RHS = beta * c_ext
                B[node] += RHS * flows[edge]
                A_lil[node, local_nodes[0]] -= flows[edge] * alpha
                A_lil[node, node] += flows[edge]
    return A_lil, B


# Also fix the boundary node identification logic
def fix_boundary_nodes(junctions_raw, vessels_raw):
    """
    Properly identify and set up boundary conditions without mixing edge/node indices.
    """
    edges_to_nodes = {}
    for vessel in vessels_raw:
        edge_idx = vessel['vessel_id']
        start_node = None
        end_node = None
        for node_idx, junc in enumerate(junctions_raw):
            if edge_idx in junc['outlet_vessels']:
                start_node = node_idx
            if edge_idx in junc['inlet_vessels']:
                end_node = node_idx
        edges_to_nodes[edge_idx] = (start_node, end_node)
    
    # Build junctions dict with proper boundary identification
    junctions = {}
    for node_idx, junc in enumerate(junctions_raw):
        inlets = junc['inlet_vessels']
        outlets = junc['outlet_vessels']
        
        # A node is a boundary if it has no inlets OR no outlets
        # (but not both - that would be an isolated node)
        is_inlet_bc = len(inlets) == 0 and len(outlets) > 0
        is_outlet_bc = len(outlets) == 0 and len(inlets) > 0
        is_bc = is_inlet_bc or is_outlet_bc
        
        junctions[node_idx] = {
            'inlets': inlets, 
            'outlets': outlets, 
            'bc': is_bc
        }
    
    return junctions, edges_to_nodes

def test_compute_alpha_beta():
    data = np.array([
        [0, 0, 0, 1, 0, 0],  # Edge 0: node0->node1
        [1, 0, 0, 2, 0, 0],  # Edge 1: node1->node2
        [2, 0, 0, 3, 0, 0],  # Edge 2: node2->node3
    ])
    edges_to_nodes = {
        0: (0, 1),
        1: (1, 2),
        2: (2, 3),
    }
    D = 0.1  # diffusion
    k = 0.1  # reaction rate
    c_ext = 0.0  # external concentration
    c_in = 1.0  # boundary concentration for bc nodes
    flows = np.array([0.2, 0.2, 0.2], dtype=float)
    v = np.array([1.0, 1.0, 1.0], dtype=float)
    junctions = {
        0: {
            'inlets': [0],
            'outlets': [],  # Edge 0 goes from node0->node1
            'bc': True  # boundary node
        },
        1: {
            'inlets': [1],  # flow in from edge0
            'outlets': [0],  # flow out on edge1
            'bc': False
        },
        2: {
            'inlets': [2],
            'outlets': [1],
            'bc': False
        },
        3: {
            'inlets': [],
            'outlets': [2],
            'bc': True
        }
    }
    A_lil, B = compute_alpha_beta(
        v,
        D,
        k,
        c_ext,
        edges_to_nodes,
        data,
        junctions,
        flows,
        c_in,
        eps=0.1
    )
    sol = spla.spsolve(A_lil.tocsr(),B)
    return A_lil, B, sol