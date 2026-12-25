from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from hdg_postprocess.api import load_reference_element
from hdg_postprocess.core.mesh.plotting import plot_raw_meshes
from hdg_postprocess.formats import load_from_file

from helpers import require_scenario_data, scenario_map


def test_raw_mesh_colors_each_partition():
    triangle = np.array([[0., 0.], [1., 0.], [0., 1.]])
    mesh = SimpleNamespace(
        n_partitions=2,
        raw=SimpleNamespace(vertices=[triangle, 1 - triangle],
                            connectivity=[np.array([[0, 1, 2]])] * 2),
        metadata=SimpleNamespace(reference_element=None,
                                 extent=dict(minr=0, maxr=1, minz=0, maxz=1)),
        mesh_parameters={"element_type": "triangle"},
    )
    fig, ax = plt.subplots()
    try:
        plot_raw_meshes(mesh, ax=ax)
        first, second = ax.collections
        assert not np.allclose(first.get_edgecolor(), second.get_edgecolor())
    finally:
        plt.close(fig)


def test_mesh_ops_compatibility_surface(manifest_path, project_root):
    scenarios = scenario_map(manifest_path)
    cfg = scenarios["legacy_mesh_west"]
    require_scenario_data(cfg)
    mesh = load_from_file.load_HDG_mesh_from_file(cfg["mesh_path"], cfg["mesh_base"], cfg["n_partitions"])

    mesh.assembly.full()
    assert mesh.metadata.flags.combined_to_full

    _ = mesh.geometry.connectivity_big
    assert mesh.derived_geometry.connectivity_big is not None

    locator = mesh.geometry.element_locator
    probe = cfg["element_probe"]
    assert int(locator(probe[0], probe[1])) >= 0

    ref = load_reference_element(project_root / cfg["reference_element"])
    mesh.metadata.reference_element = ref
    _ = mesh.geometry.gauss_volumes
    assert mesh.derived_geometry.gauss_volumes is not None

    adjacent = mesh.geometry.adjacent_elements(int(locator(probe[0], probe[1])))
    assert len(adjacent) > 0
