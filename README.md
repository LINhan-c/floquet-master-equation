# floquet-master-equation

HS-FQME reproduction script for the driven two-level quantum dot (Fig.4(a)-style workflow):

- `reproduce_fig4a_hs_fqme.py`

## Python dependencies

This project needs:

- `numpy`
- `scipy`
- `matplotlib`

Pinned lower bounds are listed in `requirements.txt`.

## Dependency setup (including restricted environments)

Use the helper script:

```bash
./setup_python_deps.sh
```

### Air-gapped / blocked-network mode

If your environment cannot access PyPI, prepare a local wheel directory and install offline:

```bash
WHEELHOUSE_DIR=/path/to/wheels ./setup_python_deps.sh
```

The script will prioritize local wheels (`--no-index`) when `WHEELHOUSE_DIR` exists.

## Run

```bash
python3 reproduce_fig4a_hs_fqme.py
```

The script will generate:

- `fig4a_repro.png`
