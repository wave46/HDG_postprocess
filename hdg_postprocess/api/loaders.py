from pathlib import Path


def load_solution(solpath, solname_base=None, meshpath=None, meshname_base=None, n_partitions=1):
    """Load a single solution by its .h5 path, or use a directory and solution basename."""
    from hdg_postprocess.formats import load_HDG_solution_from_file

    if solname_base is None:
        solution_file = Path(solpath)
        if solution_file.suffix != ".h5" or n_partitions != 1:
            raise ValueError("Give a single .h5 solution path or supply the directory and solution basename.")
        solpath = f"{solution_file.parent}/"
        solname_base = solution_file.stem

    return load_HDG_solution_from_file(solpath, solname_base, meshpath, meshname_base, n_partitions)


def load_mesh(meshpath, meshname_base, n_partitions=1):
    """Load a mesh using the structured HDGmesh API."""
    from hdg_postprocess.formats import load_HDG_mesh_from_file

    return load_HDG_mesh_from_file(meshpath, meshname_base, n_partitions)
