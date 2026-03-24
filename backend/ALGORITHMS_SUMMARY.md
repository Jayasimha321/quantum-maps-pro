# Quantum Maps Backend - Algorithm Summary

## Overview

This document provides a comprehensive summary of all algorithms implemented in the `c:\Users\pucha\OneDrive\Desktop\quantum\backend` directory.

---

## 1. Quantum Algorithms

### 1.1 QAOA (Quantum Approximate Optimization Algorithm)

| Property | Value |
|----------|-------|
| **File** | `modules/quantum_solver_optimized.py` |
| **Encoding** | One-Hot Encoding |
| **Qubit Requirement** | (n-1)² qubits for n cities |
| **Features** | Constraint Penalties, Warm-Start, GPU Acceleration, PauliEvolutionGate |

#### Key Functions
- `create_one_hot_encoding()` - Calculate qubit requirements
- `create_tsp_hamiltonian_one_hot()` - Build Hamiltonian with constraints
- `create_qaoa_circuit_one_hot()` - Generate QAOA circuit
- `solve_tsp_qaoa_optimized()` - Main solver for simulation
- `solve_tsp_qaoa_with_hardware()` - Real IBM Quantum execution

#### Performance
| Cities | Qubits | Valid Routes | Circuit Depth |
|--------|--------|-------------|---------------|
| 4 | 9 | >95% | ~50 |
| 5 | 16 | >90% | ~80 |

---

### 1.2 QAOA (Binary/Logarithmic Encoding)

| Property | Value |
|----------|-------|
| **File** | `modules/quantum_solver_binary.py` |
| **Encoding** | Binary (Logarithmic) |
| **Qubit Requirement** | O(N log N) - significantly reduced |
| **Features** | Reduced qubit count for larger problems |

#### Key Functions
- `get_qubits_per_step()` - Bits needed for city encoding
- `create_binary_hamiltonian()` - Build binary-encoded Hamiltonian
- `create_qaoa_circuit_binary()` - Generate binary QAOA circuit
- `decode_binary_to_route()` - Decode binary measurement to route
- `solve_tsp_binary()` - Main binary solver

---

### 1.3 Simulated Quantum Annealing

| Property | Value |
|----------|-------|
| **File** | `modules/quantum_solver_simple.py` |
| **Type** | Classical simulation of quantum annealing |
| **Approach** | Temperature-based annealing with energy landscape exploration |

#### Key Functions
- `solve_tsp_quantum()` - Simulated annealing solver
- `calculate_total_distance()` - Route cost calculation

---

## 2. Classical Optimization Algorithms

### 2.1 Nearest Neighbor Heuristic

| Property | Value |
|----------|-------|
| **File** | `modules/quantum_solver_optimized.py` |
| **Complexity** | O(N²) |
| **Use Case** | Warm-start for QAOA, standalone solver |

Greedy algorithm that always visits the closest unvisited city.

### 2.2 Simulated Annealing

| Property | Value |
|----------|-------|
| **File** | `modules/quantum_solver_simple.py` |
| **Parameters** | Temperature, Cooling Rate |
| **Purpose** | Escape local minima during optimization |

### 2.3 Classical TSP Solver

| Property | Value |
|----------|-------|
| **File** | `modules/routing.py` |

### 2.4 Linear Route Solver

| Property | Value |
|----------|-------|
| **File** | `modules/routing.py` |
| **Algorithm** | Nearest-neighbor variant |

---

## 3. Distance & Geospatial Algorithms

### 3.1 Haversine Distance

| Property | Value |
|----------|-------|
| **File** | `modules/routing.py` |
| **Purpose** | Great-circle distance between GPS coordinates |

### 3.2 Polyline Decoding

| Property | Value |
|----------|-------|
| **File** | `modules/polyline_decoder.py` |
| **Purpose** | Decode Google-encoded polylines to GeoJSON |

### 3.3 Distance Matrix Calculation

| Property | Value |
|----------|-------|
| **File** | `modules/routing.py` |
| **Sources** | ORS API or Haversine fallback |

### 3.4 Route Interpolation

| Property | Value |
|----------|-------|
| **File** | `modules/route_interpolation.py` |
| **Purpose** | Generate intermediate points along route |

---

## 4. Vehicle & Route Analysis Algorithms

### 4.1 Vehicle Fit Analysis

| Property | Value |
|----------|-------|
| **File** | `modules/routing.py` |
| **Purpose** | Check if vehicle dimensions fit through route |

#### Versions
- `analyze_vehicle_fit()` - Basic analysis
- `analyze_vehicle_fit_v2()` - Enhanced with OSM constraints

### 4.2 Safe Route Generation

| Property | Value |
|----------|-------|
| **File** | `modules/routing.py` |
| **Purpose** | Generate vehicle-safe alternative routes |

### 4.3 Route Statistics

| Property | Value |
|----------|-------|
| **File** | `modules/routing.py` |
| **Metrics** | Distance, Time, Cost |

### 4.4 Traffic Simulation

| Property | Value |
|----------|-------|
| **File** | `modules/routing.py` |
| **Factors** | Time-of-day based conditions |

---

## 5. OSM & Constraint Analysis

### 5.1 Overpass Query

| Property | Value |
|----------|-------|
| **File** | `modules/overpass_client.py` |
| **Data Source** | OpenStreetMap |
| **Constraints** | Weight, Height, Width limits |

### 5.2 Constraint Matching

| Property | Value |
|----------|-------|
| **File** | `modules/overpass_client.py` |
| **Purpose** | Map constraints to route segments |

---

## 6. Navigation Algorithms

| Algorithm | Location | Purpose |
|-----------|----------|---------|
| Closest Route Point | `app.py` | Find nearest point on route |
| Navigation Progress | `app.py` | Calculate completion percentage |
| Remaining Distance/Time | `app.py` | Estimate time to destination |

---

## 7. Algorithm Hierarchy (Solving Strategy)

```
                    Route Optimization Request
                            │
            ┌───────────────┼───────────────┐
            │               │               │
    Distance Matrix   ORS API / Haversine
            │               │               │
            └───────────────┼───────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
    ┌───┴───┐         ┌─────┴─────┐      ┌──────┴──────┐
    │Small  │         │  Medium   │      │   Large     │
    │ N ≤ 6 │         │  N ≤ 20   │      │   N > 20    │
    └───┬───┘         └─────┬─────┘      └──────┬──────┘
        │                   │                   │
        ▼                   ▼                   ▼
┌───────────────┐   ┌───────────────┐   ┌─────────────────┐
│ One-Hot QAOA  │   │ One-Hot QAOA  │   │ Binary QAOA     │
│  9-25 qubits  │   │  (MPS mode)   │   │ N log N qubits  │
└───────┬───────┘   └───────────────┘   └────────┬────────┘
        │                                        │
        └───────────────┬────────────────────────┘
                        ▼
            ┌─────────────────────┐
            │  Classical Fallback  │
            │  Nearest Neighbor   │
            └─────────────────────┘
```

---

## 8. Technology Stack

### Quantum Computing
- **Qiskit Aer** - Quantum circuit simulation
- **GPU Acceleration** - CUDA via AerSimulator
- **IBM Quantum** - Real hardware execution
- **SparsePauliOp** - Optimized Hamiltonian representation
- **PauliEvolutionGate** - Automatic circuit optimization

### Routing & Geospatial
- **OpenRouteService (ORS)** - Distance matrix and routing
- **OpenStreetMap (OSM)** - Road constraints via Overpass API
- **Haversine Formula** - Great-circle distance calculation

---

## 9. File Structure

```
backend/
├── app.py                              # Flask API endpoints
├── config.py                           # Configuration settings
├── modules/
│   ├── quantum_solver_optimized.py     # One-hot QAOA solver
│   ├── quantum_solver_binary.py        # Binary QAOA solver
│   ├── quantum_solver_simple.py        # Simulated annealing
│   ├── routing.py                      # Route calculations
│   ├── overpass_client.py              # OSM constraint queries
│   ├── polyline_decoder.py            # Polyline decoding
│   ├── route_interpolation.py         # Point interpolation
│   ├── ibm_quantum_hardware.py        # IBM Quantum integration
│   └── utils.py                        # Helper functions
└── test_*.py                           # Test files
```

---

## 10. Configuration

Key settings in `config.py`:

```python
'QUANTUM_SETTINGS': {
    'qaoa_layers': 1,           # p-value
    'default_shots': 2048,      # Measurement shots
    'use_ibm_hardware': False,  # Real quantum hardware
    'resilience_level': 1,      # Error mitigation
}
```
