"""
q_linear_solver.py
Quantum Linear System Solver using QSVT
Solves multiple linear systems of varying sizes using PennyLane's QSVT implementation.
"""

from typing import Dict, List, Tuple, Optional, Union, Any
import pennylane as qml
from pennylane import numpy as np
import matplotlib.pyplot as plt
import os
import pyqsp
import pyqsp.poly
import pyqsp.angle_sequence


def sum_even_odd_circ(
    A: np.ndarray,
    phi: np.ndarray,
    ancilla_wire: Union[str, int],
    wires: List[Union[str, int]],
) -> None:
    """
    Apply sum of even and odd polynomial approximations using LCU.
    
    Args:
        A: Matrix to be block-encoded
        phi: Phase angles for QSVT
        ancilla_wire: Ancilla qubit wire
        wires: Working qubit wires
    """
    phi1, phi2 = phi[: len(phi) // 2], phi[len(phi) // 2 :]
    block_encode = qml.BlockEncode(A, wires=wires)

    qml.Hadamard(wires=ancilla_wire)  # equal superposition

    # Apply even and odd polynomial approximations
    dim = A.shape[0] if A.ndim > 0 else 1
    projectors_even = [qml.PCPhase(angle, dim=dim, wires=wires) for angle in phi1]
    qml.ctrl(qml.QSVT, control=(ancilla_wire,), control_values=(0,))(
        block_encode, projectors_even
    )

    projectors_odd = [qml.PCPhase(angle, dim=dim, wires=wires) for angle in phi2]
    qml.ctrl(qml.QSVT, control=(ancilla_wire,), control_values=(0,))(
        block_encode, projectors_odd
    )

    qml.Hadamard(wires=ancilla_wire)  # un-prepare superposition


def real_u(
    A: np.ndarray,
    phi: np.ndarray,
    ancilla1_wire: Union[str, int],
    ancilla2_wire: Union[str, int],
    wires: List[Union[str, int]],
) -> None:
    """
    Apply the real part of the QSVT transformation using LCU.
    
    Args:
        A: Matrix to be transformed
        phi: Phase angles
        ancilla1_wire: First ancilla qubit
        ancilla2_wire: Second ancilla qubit
        wires: Working qubit wires
    """
    qml.Hadamard(wires=ancilla1_wire)

    qml.ctrl(
        sum_even_odd_circ, control=(ancilla1_wire,), control_values=(0,)
    )(A, phi, ancilla2_wire, wires)
    qml.ctrl(
        qml.adjoint(sum_even_odd_circ), control=(ancilla1_wire,), control_values=(1,)
    )(A.T, phi, ancilla2_wire, wires)

    qml.Hadamard(wires=ancilla1_wire)


def get_phase_angles_for_inversion(
    kappa: Union[int, float] = 4,
    tolerance: float = 0.00001,
) -> Tuple[np.ndarray, float]:
    """
    Get phase angles and scale factor for matrix inversion using polynomial approximation.
    Uses pyqsp library to compute phase angles that approximate 1/x.
    
    Args:
        kappa: Condition number parameter (defines domain [1/kappa, 1])
        tolerance: Tolerance for pyqsp angle sequence computation
    
    Returns:
        Tuple of (phase angles array, scale factor s)
    """
    print(f"\nComputing phase angles using pyqsp...")
    print(f"  kappa: {kappa}, tolerance: {tolerance}")
    
    # Generate polynomial coefficients and scale factor
    # PolyOneOverX generates a polynomial approximation to 1/x
    pcoefs, s = pyqsp.poly.PolyOneOverX().generate(
        kappa,
        return_coef=True,
        ensure_bounded=True,
        return_scale=True
    )
    
    # Extract scalar value from scale factor (pyqsp may return it as an array)
    if isinstance(s, np.ndarray):
        s = float(s.item() if s.size == 1 else s[0])
    else:
        s = float(s)
    
    print(f"  Generated polynomial of degree: {len(pcoefs) - 1}")
    print(f"  Scale factor s: {s:.8f}")
    
    # Compute phase angles from polynomial coefficients
    # signal_operator="Wx" is the convention for QSP
    phi_pyqsp = pyqsp.angle_sequence.QuantumSignalProcessingPhases(
        pcoefs,
        signal_operator="Wx",
        tolerance=tolerance
    )
    
    # Convert from QSP convention to QSVT convention
    phi_qsvt = qml.transform_angles(phi_pyqsp, "QSP", "QSVT")
    
    print(f"  Generated {len(phi_qsvt)} phase angles")
    
    return np.array(phi_qsvt), float(s)


def solve_linear_system(
    A: np.ndarray, 
    b: np.ndarray, 
    phi: np.ndarray,
    scale_factor: float = 0.1,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Solve linear system Ax = b using QSVT.
    
    Args:
        A: Coefficient matrix (must be Hermitian)
        b: Right-hand side vector
        phi: Phase angles for QSVT
        scale_factor: Scale factor s from phase angle computation (ensures bounded approximation)
        verbose: Print detailed information
    
    Returns:
        Dictionary with solution and metadata
    """
    # Normalize states
    norm_b = np.linalg.norm(b)
    normalized_b = b / norm_b
    
    # Classical solution for comparison
    target_x = np.linalg.inv(A) @ b
    norm_x = np.linalg.norm(target_x)
    normalized_x = target_x / norm_x
    
    # Determine number of qubits needed
    matrix_size = A.shape[0]
    
    # BlockEncode requires: for n×n matrix, need at least n qubits
    # For a 2×2 matrix, need 2 qubits (2^2 = 4 states for the block encoding)
    # Use the same number of qubits for both StatePrep and BlockEncode
    n_qubits = matrix_size  # Use matrix dimension as number of qubits
    
    # Pad normalized_b to length 2^n_qubits for StatePrep
    state_vector_length = 2 **  n_qubits
    if len(normalized_b) < state_vector_length:
        normalized_b_padded = np.zeros(state_vector_length, dtype=normalized_b.dtype)
        normalized_b_padded[:len(normalized_b)] = normalized_b
    else:
        normalized_b_padded = normalized_b
    
    # Create device and circuit
    wire_names = ["ancilla1", "ancilla2"] + list(range(n_qubits))
    dev = qml.device("default.qubit", wires=wire_names)
    
    @qml.qnode(dev)
    def linear_system_solver_circuit(phi):
        # Prepare normalized b vector (padded to 2^n_qubits)
        qml.StatePrep(normalized_b_padded, wires=list(range(n_qubits)))
        # Apply matrix inversion via QSVT
        real_u(A.T, phi, "ancilla1", "ancilla2", list(range(n_qubits)))
        return qml.state()
    
    # Execute circuit
    transformed_state = linear_system_solver_circuit(phi)
    
    # Extract solution (first 2^n_qubits entries, which equals matrix_size)
    solution_state = transformed_state[: 2 ** n_qubits]
    
    # Rescale solution using the scale factor from phase angle computation
    # The scale factor s ensures the polynomial approximation is bounded
    rescaled_computed_x = solution_state[:matrix_size] * norm_b / scale_factor
    
    normalized_computed_x = rescaled_computed_x / (
        np.linalg.norm(rescaled_computed_x) + 1e-10
    )
    
    # Compute error
    error = np.linalg.norm(normalized_computed_x - normalized_x)
    
    if verbose:
        print(f"\n{'=' * 70}")
        print(f"Linear System: {A.shape[0]}x{A.shape[0]}")
        print(f"{'=' * 70}")
        print(f"\nMatrix A:\n{A}")
        print(f"\nVector b: {b}")
        print(f"\nClassical solution (normalized): {np.round(normalized_x, 4)}")
        print(f"Quantum solution (normalized):   {np.round(normalized_computed_x, 4)}")
        print(f"\nError (normalized): {error:.6f}")
        print(f"Relative error: {error / (np.linalg.norm(normalized_x) + 1e-10):.2%}")
    
    return {
        'classical_solution': target_x,
        'quantum_solution': rescaled_computed_x,
        'normalized_classical': normalized_x,
        'normalized_quantum': normalized_computed_x,
        'error': error,
        'circuit': linear_system_solver_circuit,
        'wire_names': wire_names
    }


def print_circuit_diagram(
    circuit: qml.QNode,
    phi: np.ndarray,
    title: str = "Circuit Diagram",
    save_path: Optional[str] = None,
    save_image: bool = True,
    style: str = "default",
    figsize: Tuple[int, int] = (14, 8),
) -> None:
    """
    Print and optionally save circuit diagram in both text and visual formats.
    
    Args:
        circuit: QNode circuit
        phi: Phase angles (needed to draw circuit)
        title: Title for the diagram
        save_path: Path to save text diagram (optional)
        save_image: If True, also save a matplotlib PNG image
        style: Circuit style ('default', 'sketch', 'pennylane', 'iqp')
        figsize: Figure size for matplotlib diagram (width, height)
    """
    print(f"\n{title}")
    print("=" * 70)
    
    # Draw text circuit
    print("\nCircuit (text):")
    print("-" * 70)
    expanded_str = qml.draw(circuit, max_length=120)(phi)
    print(expanded_str)
    
    # Save text version if path provided
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        with open(save_path, 'w') as f:
            f.write(f"{title}\n")
            f.write("=" * 70 + "\n\n")
            f.write("Circuit Diagram:\n")
            f.write(expanded_str + "\n")
        print(f"\nText circuit diagram saved to: {save_path}")
    
    # Create and save matplotlib visualization
    if save_image:
        try:
            # Generate image path from text path
            if save_path:
                image_path = save_path.replace('.txt', '.png')
            else:
                image_path = None
            
            # Create matplotlib figure
            fig, ax = qml.draw_mpl(
                circuit,
                style=style,
                fig=plt.figure(figsize=figsize),
                fontsize=10,
                wire_options={"linewidth": 2, "color": "#1f77b4"},
                label_options={"fontsize": 9},
            )(phi)
            
            # Add title
            if title:
                fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
            
            # Adjust layout
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            
            # Save image
            if image_path:
                fig.savefig(
                    image_path,
                    dpi=150,
                    bbox_inches='tight',
                    facecolor='white',
                    edgecolor='none'
                )
                print(f"Visual circuit diagram saved to: {image_path}")
            else:
                # Show if no path provided
                plt.show()
            
            plt.close(fig)
            
        except Exception as e:
            print(f"Warning: Could not create visual diagram: {e}")
            print("Falling back to text-only output.")


def run_multiple_systems() -> List[Tuple[str, Dict[str, Any]]]:
    """
    Solve multiple linear systems of varying sizes.
    
    Returns:
        List of tuples containing (system_name, results_dict)
    """
    print("=" * 70)
    print("QUANTUM LINEAR SYSTEM SOLVER USING QSVT")
    print("=" * 70)
    print("\nThis script solves multiple linear systems of varying sizes")
    print("using Quantum Singular Value Transformation (QSVT).\n")
    
    # Define multiple linear systems
    systems = []
    
    # System 1: 2x2
    A1 = np.array([[1.2, 0.3], [0.3, 0.9]])
    b1 = np.array([2.0, 1.5])
    systems.append(("2x2 System", A1, b1))
    
    # System 2: 3x3
    A2 = np.array([
        [1.0, 0.2, 0.1],
        [0.2, 1.0, 0.3],
        [0.1, 0.3, 1.0]
    ])
    b2 = np.array([1.0, 2.0, 3.0])
    systems.append(("3x3 System", A2, b2))
    
    # System 3: 4x4
    A3 = np.array([
        [0.65713691, -0.05349524, 0.08024556, -0.07242864],
        [-0.05349524, 0.65713691, -0.07242864, 0.08024556],
        [0.08024556, -0.07242864, 0.65713691, -0.05349524],
        [-0.07242864, 0.08024556, -0.05349524, 0.65713691],
    ])
    b3 = np.array([1.0, 2.0, 3.0, 4.0])
    systems.append(("4x4 System", A3, b3))
    
    # Results storage
    all_results = []
    
    # Solve each system
    for i, (name, A, b) in enumerate(systems, 1):
        print(f"\n{'='*70}")
        print(f"SYSTEM {i}: {name}")
        print(f"{'='*70}")
        
        # Get phase angles and scale factor using pyqsp
        phi, scale_factor = get_phase_angles_for_inversion(kappa=4)
        
        # Solve system
        result = solve_linear_system(A, b, phi, scale_factor=scale_factor, verbose=True)
        all_results.append((name, result))
        
        # Print and save circuit diagram
        circuit_diagrams_dir = "circuit_diagrams"
        os.makedirs(circuit_diagrams_dir, exist_ok=True)
        circuit_path = os.path.join(circuit_diagrams_dir, f"circuit_system_{i}_{name.replace(' ', '_').lower()}.txt")
        print_circuit_diagram(
            result['circuit'],
            phi,
            title=f"Circuit for {name}",
            save_path=circuit_path
        )
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"\nSolved {len(systems)} linear systems:")
    for i, (name, result) in enumerate(all_results, 1):
        print(f"\n{i}. {name}:")
        print(f"   Error: {result['error']:.6f}")
        print(f"   Relative Error: {result['error'] / (np.linalg.norm(result['normalized_classical']) + 1e-10):.2%}")
    
    return all_results


if __name__ == "__main__":
    results = run_multiple_systems()
    
    print("\n" + "=" * 70)
    print("QUANTUM LINEAR SYSTEM SOLVER COMPLETE!")
    print("=" * 70)
    print("\nAll circuit diagrams have been saved to the 'circuit_diagrams' folder.")
    print("Check the individual system outputs above for detailed results.")

