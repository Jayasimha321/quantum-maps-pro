import numpy as np
import logging

def calculate_total_distance(route, distance_matrix, round_trip=True):
    """Calculate total distance of a route"""
    total = 0
    n = len(route)
    for i in range(n - 1):
        total += distance_matrix[route[i]][route[i+1]]
    if round_trip:
        total += distance_matrix[route[-1]][route[0]]
    return total

def solve_tsp_quantum(distance_matrix, shots=1000, round_trip=True):
    """
    Solve TSP using a simplified quantum-inspired approach (Simulated Annealing).

    Args:
        distance_matrix: NxN distance matrix
        shots: Number of annealing iterations
        round_trip: If True, returns to start (closed tour). If False, Hamiltonian Path.
    """
    try:
        n = len(distance_matrix)
        cities = list(range(1, n))
        np.random.shuffle(cities)
        current_route = [0] + cities
        current_cost = calculate_total_distance(current_route, distance_matrix, round_trip)

        temperature = 1000.0
        cooling_rate = 0.995

        best_route = list(current_route)
        min_cost = current_cost

        for i in range(shots):
            neighbor = list(current_route)
            if n > 2:
                idx1, idx2 = np.random.randint(1, n, 2)
                neighbor[idx1], neighbor[idx2] = neighbor[idx2], neighbor[idx1]

            neighbor_cost = calculate_total_distance(neighbor, distance_matrix, round_trip)

            delta = neighbor_cost - current_cost
            if delta < 0 or np.random.random() < np.exp(-delta / temperature):
                current_route = list(neighbor)
                current_cost = neighbor_cost

                if current_cost < min_cost:
                    min_cost = current_cost
                    best_route = list(current_route)

            temperature *= cooling_rate

        return best_route

    except Exception as e:
        logging.error(f"Quantum solver error: {str(e)}")
        return list(range(n))

def solve_tsp_classical_fallback(distance_matrix, round_trip=True):
    """Classical nearest-neighbor solver as fallback"""
    n = len(distance_matrix)
    if n <= 1:
        return list(range(n))

    unvisited = set(range(1, n))
    route = [0]

    while unvisited:
        current = route[-1]
        next_city = min(unvisited, key=lambda x: distance_matrix[current][x])
        route.append(next_city)
        unvisited.remove(next_city)

    if round_trip:
        route.append(0)

    return route