import numpy as np
import pyvista as pv
import pdb 
import os 

def find_nearest_distance(cell_center, points):
    """
    Calculates the nearest Euclidean distance between a cell center and a set of points.

    Args:
        cell_center (tuple or list): Coordinates of the cell center (e.g., (x, y, z)).
        points (list of tuples or lists): A list of coordinates for the other points
                                          (e.g., [(x1, y1, z1), (x2, y2, z2), ...]).

    Returns:
        float: The shortest distance found.
        tuple: The coordinates of the point closest to the cell center.
    """
    if not points:
        return float('inf'), None  # Return infinity if no points are provided

    cell_center_np = np.array(cell_center)
    points_np = np.array(points)

    # Calculate squared Euclidean distances for all points at once
    # (x2 - x1)^2 + (y2 - y1)^2 + (z2 - z1)^2 for 3D
    squared_distances = np.sum((points_np - cell_center_np)**2, axis=1)

    # Take the square root to get actual distances
    distances = np.sqrt(squared_distances)

    # Find the index of the minimum distance
    min_distance_index = np.argmin(distances)

    # Get the minimum distance and the corresponding closest point
    nearest_distance = distances[min_distance_index]
    closest_point = points[min_distance_index]

    return nearest_distance, closest_point, min_distance_index

def tissue_concentrations(c_vessel, r, l):
    """ Let c(x)_{tissue} = c(x)_{vessel} * exp(-r/l)

    Parameters: 
        c(x)_{vessel} : concentration in the vessel
        r : Euclidean distance from the vessel center
        l : characteristic length for depletion dependent on the diffusivity of the extravascular space (D) and consumption rate gamma: l = sqrt(D/gamma). 

    Returns:
        c(x)_{tissue} : concentration in the tissue
    """
    return c_vessel * np.exp(-r / l)