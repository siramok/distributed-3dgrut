"""JIT build of the CPU-only IceT compositing extension (``libicet_cc``).

Environment variables:
  ICET_DIR                 layered-icet source tree with a ``build/`` subdirectory
                           (default: ``thirdparty/layered-icet``). Headers are taken from
                           ``$ICET_DIR/src/include`` and ``$ICET_DIR/build/src/include``,
                           libraries (libIceTCore, libIceTMPI) from ``$ICET_DIR/build/lib``.
  THREEDGRUT_MPI_WRAPPER   ``cray``: the compiler is the Cray PE ``CC`` wrapper (set ``CXX=CC``),
                           which supplies MPI itself; no MPI flags are added.
  MPI_INCLUDE_DIR,         explicit MPI header / library directories (links ``-lmpi``).
  MPI_LIB_DIR

MPI discovery order: Cray PE (``THREEDGRUT_MPI_WRAPPER=cray`` or ``CRAY_MPICH_DIR`` set: no MPI flags, the
``CC`` wrapper supplies MPI); ``MPI_INCLUDE_DIR`` + ``MPI_LIB_DIR``; ``mpicc --showme:compile/--showme:link``
(Open MPI) or ``mpicc -show`` (MPICH); mpi4py's build configuration. If only one of the two directory variables is
set, it replaces the corresponding half of the discovered flags. Only the MPI C API is used.
"""

import os
import shlex
import shutil
import subprocess

import torch.utils.cpp_extension

EXTENSION_NAME = "libicet_cc"

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Keep <mpi.h> from pulling in the deprecated MPI C++ bindings (which would need libmpi_cxx).
_MPI_C_ONLY_DEFINES = ["-DOMPI_SKIP_MPICXX", "-DMPICH_SKIP_MPICXX"]


def _icet_paths():
    icet_root = os.path.abspath(os.environ.get("ICET_DIR") or os.path.join(_REPO_ROOT, "thirdparty", "layered-icet"))
    icet_build = os.path.join(icet_root, "build")
    include_paths = [os.path.join(icet_root, "src", "include"), os.path.join(icet_build, "src", "include")]
    lib_dir = os.path.join(icet_build, "lib")
    if not os.path.isfile(os.path.join(icet_build, "src", "include", "IceTConfig.h")):
        raise RuntimeError(
            f"[icet] layered-icet build not found under {icet_root} (missing build/src/include/IceTConfig.h). "
            "Build thirdparty/layered-icet (scripts/install_volume_deps.sh) or point ICET_DIR at a built tree."
        )
    return include_paths, lib_dir


def _split_mpicc_flags(tokens):
    """Split MPI compiler-wrapper flags into (cflags, ldflags); other tokens are dropped."""
    cflags, ldflags = [], []
    tokens = iter(tokens)
    for tok in tokens:
        if tok.startswith(("-I", "-D")):
            cflags.append(tok)
        elif tok == "-isystem":
            cflags += [tok, next(tokens, "")]
        elif tok.startswith("-isystem"):
            cflags.append(tok)
        elif tok == "-pthread":
            cflags.append(tok)
            ldflags.append(tok)
        elif tok.startswith(("-L", "-l", "-Wl,")):
            ldflags.append(tok)
        elif tok == "-Xlinker":
            ldflags += [tok, next(tokens, "")]
        elif os.path.isabs(tok) and (tok.endswith((".so", ".a")) or ".so." in os.path.basename(tok)):
            ldflags.append(tok)  # some wrappers name libraries by full path
    return cflags, ldflags


def _run(cmd):
    try:
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return shlex.split(out)


def _mpicc_flags(mpicc=None):
    mpicc = mpicc or os.environ.get("MPICC") or shutil.which("mpicc")
    if not mpicc:
        return None
    # Open MPI
    compile_tokens = _run([mpicc, "--showme:compile"])
    link_tokens = _run([mpicc, "--showme:link"])
    if compile_tokens is not None and link_tokens is not None:
        cflags, _ = _split_mpicc_flags(compile_tokens)
        _, ldflags = _split_mpicc_flags(link_tokens)
        return cflags, ldflags, f"{mpicc} --showme"
    # MPICH (and derivatives): "<compiler> <flags...>"
    show_tokens = _run([mpicc, "-show"])
    if show_tokens:
        cflags, ldflags = _split_mpicc_flags(show_tokens[1:])
        return cflags, ldflags, f"{mpicc} -show"
    return None


def _mpi4py_flags():
    try:
        import mpi4py

        config = mpi4py.get_config()
    except Exception:
        return None
    mpicc = config.get("mpicc")
    if mpicc and shutil.which(mpicc):
        found = _mpicc_flags(mpicc)
        if found is not None:
            return found
    include_dirs = config.get("include_dirs")
    library_dirs = config.get("library_dirs")
    if include_dirs or library_dirs:
        def to_list(v):
            return v.split(os.pathsep) if isinstance(v, str) else list(v or [])

        cflags = [f"-I{d}" for d in to_list(include_dirs)]
        ldflags = [f"-L{d}" for d in to_list(library_dirs)] + ["-lmpi"]
        return cflags, ldflags, "mpi4py.get_config()"
    return None


def _cray_wrapper_requested():
    return os.environ.get("THREEDGRUT_MPI_WRAPPER", "").lower() == "cray"


def mpi_flags():
    """Return (cflags, ldflags, source) for compiling and linking against the MPI C library."""
    # On Cray PE the CC wrapper adds Cray MPICH (and its transport libraries) itself. Explicit MPI flags or an
    # mpicc found on PATH there (e.g. from a conda env) would be the wrong MPI, so this check comes first.
    if _cray_wrapper_requested():
        return [], [], "THREEDGRUT_MPI_WRAPPER=cray (MPI supplied by the CC wrapper)"
    if os.environ.get("CRAY_MPICH_DIR"):
        return [], [], "CRAY_MPICH_DIR (MPI supplied by the CC wrapper)"

    inc_dir = os.environ.get("MPI_INCLUDE_DIR")
    lib_dir = os.environ.get("MPI_LIB_DIR")
    explicit_c = [f"-I{inc_dir}"] if inc_dir else None
    explicit_ld = [f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}", "-lmpi"] if lib_dir else None
    if explicit_c is not None and explicit_ld is not None:
        return explicit_c, explicit_ld, "MPI_INCLUDE_DIR/MPI_LIB_DIR"

    for discover in (_mpicc_flags, _mpi4py_flags):
        found = discover()
        if found is not None:
            cflags, ldflags, source = found
            if explicit_c is not None or explicit_ld is not None:
                source += " (partly overridden by MPI_INCLUDE_DIR/MPI_LIB_DIR)"
            return explicit_c or cflags, explicit_ld or ldflags, source
    if explicit_c is not None or explicit_ld is not None:
        return explicit_c or [], explicit_ld or ["-lmpi"], "MPI_INCLUDE_DIR/MPI_LIB_DIR (partial)"

    raise RuntimeError(
        "[icet] Could not locate MPI. Put mpicc on PATH, set MPI_INCLUDE_DIR and MPI_LIB_DIR, "
        "or on Cray PE set THREEDGRUT_MPI_WRAPPER=cray and CXX=CC."
    )


def setup_icet(verbose=True):
    """Compile (if needed) and load the IceT compositing extension; returns the module."""
    icet_include_paths, icet_lib_dir = _icet_paths()
    mpi_cflags, mpi_ldflags, mpi_source = mpi_flags()
    if not mpi_cflags and not mpi_ldflags and "CXX" not in os.environ:
        print("[icet] warning: relying on the Cray CC wrapper for MPI, but CXX is not set (expected CXX=CC)", flush=True)
    if verbose:
        print(f"[icet] MPI flags from {mpi_source}: {' '.join(mpi_cflags + mpi_ldflags) or '(none)'}", flush=True)

    return torch.utils.cpp_extension.load(
        name=EXTENSION_NAME,
        sources=[os.path.join(os.path.dirname(__file__), "icet_bindings.cpp")],
        extra_cflags=["-O3", *_MPI_C_ONLY_DEFINES, *mpi_cflags],
        extra_ldflags=[
            f"-L{icet_lib_dir}",
            "-lIceTCore",
            "-lIceTMPI",
            f"-Wl,-rpath,{icet_lib_dir}",
            *mpi_ldflags,
        ],
        extra_include_paths=icet_include_paths,
        with_cuda=False,
        verbose=verbose,
    )
