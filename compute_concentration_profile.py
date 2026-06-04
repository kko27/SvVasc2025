import os
import sys
import json
import numpy as np
import pyvista as pv
import argparse
from adr_solver import test_compute_alpha_beta 
from adr_solver import compute_alpha_beta
import pysvzerod
import scipy.sparse.linalg as spla
import tissue_calculations as tc 
import pdb 

def compute_and_save_concentration_profile(network_folder, output_vtp, D=0.1, k=0.1,
    c_ext=0.4, c_in=1.0, time_point=1.0):
    """
    Compute and save the steady-state concentration profile for a vascular network.

    Parameters
    ----------
    network_folder : str
        Path to the folder containing 'geom.csv' and 'solver_0d.in'.
    output_vtp : str
        Path to save the output .vtp file.
    D : float
        Diffusion coefficient.
    k : float
        Reaction rate constant.
    c_ext : float
        External concentration.
    c_in : float
        Inlet concentration.
    time_point : float
        Time point to extract results from the 0D solver.
    """
    home = os.getcwd()
    geom_path = os.path.join(network_folder, 'geom.csv')
    input_path = os.path.join(network_folder, 'solver_0d.in')

    # Run the 0D solver
    solver = pysvzerod.Solver(input_path)
    solver.run()
    res = solver.get_full_result()

    # Load geometry and extract flows/velocities
    geoms = np.loadtxt(geom_path, delimiter=',')
    df = res[res['time'] == time_point]
    flows = df['flow_in'].values
    radii = geoms[:, -1]
    data = geoms[:, 0:6]

    velocities = flows / (np.pi * radii ** 2)

    # Load network structure
    with open(input_path, 'r') as f:
        json_file = json.load(f)
    junctions_raw = json_file['junctions']
    vessels_raw = json_file['vessels']

    # Build edge-to-node mapping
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

    # Identify and remove boundary edges
    none_edges = [edge for edge, nodes in edges_to_nodes.items() if nodes[0] is None or nodes[1] is None]
    junctions = {}
    for node_idx, junc in enumerate(junctions_raw):
        inlets = junc['outlet_vessels']
        outlets = junc['inlet_vessels']
        bc = any(edge in none_edges for edge in inlets) or any(edge in none_edges for edge in outlets)
        junctions[node_idx] = {
            'inlets': [edge for edge in inlets if edge not in none_edges],
            'outlets': [edge for edge in outlets if edge not in none_edges],
            'bc': bc
        } if bc else {'inlets': inlets, 'outlets': outlets, 'bc': bc}
    edges_to_nodes = {k: v for k, v in edges_to_nodes.items() if v[0] is not None and v[1] is not None}
    velocities = {k: velocities[k] for k in edges_to_nodes}
    flows = {k: flows[k] for k in edges_to_nodes}

    # Solve the linear system
    A, B = compute_alpha_beta(velocities, D, k, c_ext, edges_to_nodes, data, junctions, flows, c_in, eps=0.1)
    sol = spla.spsolve(A.tocsr(), B)

    # Build the 3D vessel network with concentration as cell data
    vessels = []
    centers = []
    cvals = []
    for edge_id, (start_node, end_node) in edges_to_nodes.items():
        start = geoms[edge_id, 0:3]
        end = geoms[edge_id, 3:6]
        direction = (end - start) / np.linalg.norm(end - start)
        length = np.linalg.norm(end - start)
        radius = geoms[edge_id, -1]
        center = (start + end) / 2
        centers.append(center)
        cyl = pv.Cylinder(center=center, direction=direction, height=length, radius=radius)
        c_val = (sol[start_node] + sol[end_node]) / 2
        cvals.append(c_val)
        cyl.cell_data['Concentration'] = np.full(cyl.n_cells, c_val)
        # save the velocity data as well
        cyl.cell_data['Velocity'] = np.full(cyl.n_cells, velocities[edge_id])
        cyl.cell_data['Flow'] = np.full(cyl.n_cells, flows[edge_id])
        vessels.append(cyl)
    network = vessels[0].merge(vessels[1:])
    network.save(output_vtp)
    print(f"Saved concentration profile to {output_vtp}")
    return sol, data, centers, cvals

def project_to_tissue_concentration(mesh_file_name, save_file_name, centers, cvals):
    model = pv.read(mesh_file_name)
    vertices = model.points 
    # create a new field in the model to store the min distance index
    model.point_data['Tissue_Concentration'] = np.zeros(model.n_points, dtype=float)

    for i, vertex in enumerate(vertices):
        nearest_distance, _ , min_distance_index = tc.find_nearest_distance(vertex, centers)
        # Compute the tissue concentration based on the nearest vessel
        c_vessel = cvals[min_distance_index]
        c_tissue = tc.tissue_concentrations(c_vessel, r = nearest_distance, l = 5)
        model.point_data['Tissue_Concentration'][i] = c_tissue
    model.save(save_file_name)
    return -1

sol, data, centers, cvals = compute_and_save_concentration_profile(
      network_folder="./networks_B25_ININ",
      output_vtp="./networks_B25_ININ/concentration_profile.vtp",
      D=0.1,
      k=0.1,
      c_ext=0.0,
      c_in=1.0,
      time_point=1.0)

save_file_name = "./networks_B25_ININ/tissue_concentrations.vtu"
mesh_file_name = "./conduit.vtu"
project_to_tissue_concentration(mesh_file_name, save_file_name, centers, cvals)
