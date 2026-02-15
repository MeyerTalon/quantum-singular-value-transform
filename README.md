# Quantum Singular Value Transform (QSVT)

A Python implementation of quantum linear system solving using the Quantum Singular Value Transformation (QSVT) framework. This project demonstrates how to solve linear systems of equations using quantum algorithms implemented with PennyLane and pyqsp.

## Overview

This project implements a quantum algorithm to solve linear systems of the form **Ax = b** using QSVT. The key insight is that matrix inversion can be achieved by applying a polynomial transformation to the singular values of the matrix, where the polynomial approximates the function **1/x**.

## How It Works

### Quantum Singular Value Transformation (QSVT)

QSVT is a powerful framework that allows applying arbitrary polynomial transformations to the singular values of a block-encoded matrix [[1]](#references). The algorithm works in three main steps:

1. **Block Encoding**: The matrix **A** is encoded into a unitary operator **U** such that **A** appears in the top-left block of **U**.
2. **Polynomial Transformation**: Phase angles are computed to implement a polynomial **P(x)** that approximates the desired function (in our case, **1/x** for matrix inversion).
3. **Signal Processing**: The QSVT circuit applies the polynomial transformation to the singular values of the encoded matrix.

### Solving Linear Systems

To solve **Ax = b**, we need to compute **x = A⁻¹b**. The implementation follows these steps:

1. **Phase Angle Computation**: Using the `pyqsp` library, we compute phase angles that implement a polynomial approximation to **1/x** on the domain **[1/κ, 1]**, where **κ** is the condition number parameter.

2. **Scale Factor**: Since **1/x** is unbounded on **[-1, 1]**, we introduce a scale factor **s** and approximate **s·(1/x)** instead, ensuring the polynomial remains bounded.

3. **Circuit Construction**: 
   - Prepare the normalized vector **b** in a quantum state
   - Apply the QSVT transformation using the computed phase angles
   - The transformation effectively applies **s·A⁻¹** to the prepared state

4. **Solution Extraction**: Extract the solution vector from the final quantum state and rescale appropriately.

### Key Components

- **Block Encoding**: Uses PennyLane's `BlockEncode` to embed the matrix in a unitary operator
- **Even/Odd Polynomial Decomposition**: Splits phase angles to implement both even and odd polynomial components using Linear Combination of Unitaries (LCU)
- **Real Part Extraction**: Uses LCU to extract the real part of the QSVT transformation, as matrix inversion requires a real-valued operation

## Installation

```bash
pip install -r requirements.txt
```

### Requirements

- `pennylane` - Quantum computing framework
- `pennylane-lightning` - Fast quantum simulator
- `pyqsp` - Quantum Signal Processing phase angle computation
- `matplotlib` - Visualization
- `scikit-learn` - Additional utilities
- `jupyter` - For notebook support

## Usage

Run the quantum linear system solver:

```bash
python src/q_linear_solver.py
```

The script will:
1. Solve multiple linear systems of varying sizes (2×2, 3×3, 4×4)
2. Print detailed results comparing quantum and classical solutions
3. Generate and save circuit diagrams for each system to the `circuit_diagrams/` folder

## Algorithm Details

### Phase Angle Computation

The phase angles are computed using the `pyqsp` library, which implements numerical methods for Quantum Signal Processing (QSP). The process:

1. **Polynomial Generation**: `PolyOneOverX().generate()` creates polynomial coefficients that approximate **1/x** on **[1/κ, 1]**
2. **Angle Sequence**: `QuantumSignalProcessingPhases()` converts polynomial coefficients to QSP phase angles
3. **Convention Conversion**: `qml.transform_angles()` converts from QSP to QSVT convention

### Circuit Structure

The quantum circuit implements:

```
|0⟩ ──[H]──[Ctrl QSVT_even]──[Ctrl QSVT_odd]──[H]──
      │
      └──[StatePrep(b)]──[BlockEncode(A)]──[QSVT]──
```

Where:
- **H**: Hadamard gates for LCU
- **StatePrep(b)**: Prepares the normalized vector **b**
- **BlockEncode(A)**: Encodes matrix **A** into a unitary
- **QSVT**: Applies polynomial transformation via phase angles

## Limitations

- Currently supports Hermitian matrices (can be extended to general matrices)
- Matrix size is limited by available qubits (exponential scaling)
- Requires good condition number **κ** for accurate approximation
- Polynomial degree grows with desired precision

## Project Structure

```
quantum-singular-value-transform/
├── src/
│   ├── q_linear_solver.py      # Main implementation
│   └── tutorial_apply_qsvt.py  # Reference tutorial
├── circuit_diagrams/             # Generated circuit diagrams
├── paper/                        # Academic paper and poster
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## Paper & Poster

This project is accompanied by academic materials in the [`paper/`](paper/) directory:

- **[QSVT-paper.pdf](paper/EECS_191C_Project-2.pdf)** — Academic paper describing the QSVT-based linear system solver, its theoretical foundation, and implementation details (UC Berkeley EECS 191C Final Project).
- **[QSVT-poster.pdf](paper/EECS_C191A_Final_Project_Poster.pdf)** — Final project poster summarizing the approach and results (UC Berkeley EECS 191C Final Project).

## References

[1] **Gilyén, A., Su, Y., Low, G. H., & Wiebe, N.** (2019). Quantum singular value transformation and beyond: exponential improvements for quantum matrix arithmetics. *Proceedings of the 51st Annual ACM SIGACT Symposium on the Theory of Computing*, 193-204. [DOI: 10.1145/3313276.3316366](https://dl.acm.org/doi/abs/10.1145/3313276.3316366)

[2] **Dong, Y., Meng, X., Whaley, K., & Lin, L.** (2021). Efficient phase-factor evaluation in quantum signal processing. *Physical Review A*, 103(4), 042419. [DOI: 10.1103/PhysRevA.103.042419](https://journals.aps.org/pra/abstract/10.1103/PhysRevA.103.042419)

[3] **Chao, R., Ding, D., Gilyén, A., Huang, C., & Szegedy, M.** (2020). Finding Angles for Quantum Signal Processing with Machine Precision. *arXiv preprint arXiv:2003.02831*. [arXiv:2003.02831](https://arxiv.org/abs/2003.02831)

[4] **Haah, J.** (2019). Product decomposition of periodic functions in quantum signal processing. *Quantum*, 3, 190. [DOI: 10.22331/q-2019-10-07-190](https://quantum-journal.org/papers/q-2019-10-07-190/)

[5] **Harrow, A. W., Hassidim, A., & Lloyd, S.** (2009). Quantum algorithm for linear systems of equations. *Physical Review Letters*, 103(15), 150502. [DOI: 10.1103/PhysRevLett.103.150502](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.103.150502)

## Additional Resources

- [PennyLane QSVT Documentation](https://docs.pennylane.ai/en/stable/code/api/pennylane.QSVT.html)
- [pyqsp GitHub Repository](https://github.com/ichuang/pyqsp)
- [Quantum Signal Processing](https://arxiv.org/abs/1608.02846)

## License

See LICENSE file for details.

## Acknowledgments

This implementation is based on the PennyLane QSVT tutorial and uses the pyqsp library for phase angle computation. The theoretical foundation builds on the work of Gilyén et al. on Quantum Singular Value Transformation.
