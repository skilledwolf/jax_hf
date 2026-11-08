# jax_hf has moved

The JAX Hartree-Fock engine now lives in **contimod**, as `contimod.hf`:
<https://github.com/skilledwolf/contimod>. Its optional C++ kernels are the
`hartreefock-ffi` package built from <https://github.com/skilledwolf/cpp_hf>.

```bash
pip install "contimod @ git+https://github.com/skilledwolf/contimod@release/next"
```

```python
from contimod import hf

kernel = hf.HartreeFockKernel(mesh, h, Vq, T=0.1)
result = hf.solve(kernel, n_electrons=n, config=hf.RDIIS())   # was jax_hf.solve
```

`hf.HartreeFockKernel.from_hamiltonian(h, interaction)` builds the kernel
from a contimod Hamiltonian. The released `jax-hf` wheels on PyPI stay
available for old scripts; this repository's history is in its git log.
