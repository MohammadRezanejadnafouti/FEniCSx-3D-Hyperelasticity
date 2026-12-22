# FEniCSx-3D-Hyperelasticity
Nonlinear finite element analysis of a 3D hyperelastic cantilever beam using FEniCSx, a compressible neo-Hookean material model, incremental loading, PyVista animation, and ParaView visualization.

# FEniCSx 3D Hyperelasticity

## Overview

Finite element analysis of large deformations in a three-dimensional cantilever beam using FEniCSx and a compressible neo-Hookean constitutive model.

The implementation is adapted from the FEniCSx tutorial and extended to support displacement export and visualization in ParaView.

## Problem Definition

- Three-dimensional cantilever beam
- Geometry: 20 × 1 × 1
- Young's modulus: E = 10,000
- Poisson's ratio: 0.3
- Fixed left boundary
- Incremental transverse traction on the right boundary
- Compressible neo-Hookean material model

## Numerical Implementation

- Nonlinear finite element method
- Finite deformation kinematics
- Quadratic hexahedral elements
- Mesh resolution: 20 × 5 × 5
- First Piola-Kirchhoff stress tensor
- Automatic differentiation using UFL
- Newton solver using PETSc SNES
- Incremental quasi-static loading

## Visualization and Additional Features

- GIF animation using PyVista
- Displacement magnitude visualization
- XDMF/HDF5 output for ParaView
- Interpolation from quadratic to linear displacement space
- Export of the initial undeformed configuration
- Displacement output at each load increment

## Dependencies

- FEniCSx (DOLFINx)
- UFL
- NumPy
- MPI4Py
- PETSc
- PyVista

## Usage

Run the Python script in a configured FEniCSx environment:

```bash
python fenicsx_3d_hyperelastic_cantilever.py
```

## Output Files

- `deformation.gif`
- `u_timeseries.xdmf`
- `u_timeseries.h5`

## Simulation Results

![Hyperelastic Cantilever Deformation](deformation.gif)

## References

Dokken, J. S., and Wells, G. N.
Hyperelasticity. The FEniCSx Tutorial.

https://jsdokken.com/dolfinx-tutorial/v0.10/chapter2/hyperelasticity.html

The original tutorial is licensed under CC BY 4.0.

https://creativecommons.org/licenses/by/4.0/

## Adapted Implementation By

Mohammad Rezanejadnafouti  
Department of Civil Engineering  
Case Western Reserve University  
mxr861@case.edu
