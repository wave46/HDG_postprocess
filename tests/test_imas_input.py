import h5py
import numpy as np
import pytest

from hdg_postprocess.imas.input import (
    DensityTarget,
    EquilibriumInput,
    load_equilibrium_file,
    load_imas_equilibrium,
    prepare_cold_start_inputs,
    read_control_trace,
    read_heating_trace,
    stage_ohmic_run,
    stage_transient_run,
    write_gaussian_heating,
    write_run_launcher,
)
from hdg_postprocess.imas.catalog import inspect_imas_entries
from hdg_postprocess.imas.wall import (
    join_wall_surfaces, mesh_wall_geometry, plot_startup_mesh, wall_span_picker, write_wall_geometry,
)


TIME = np.array([0.0, 1.0, 2.0, 3.0])
R = np.array([1.0, 1.5, 2.0])
Z = np.array([-1.0, 1.0])
PSI = np.arange(24, dtype=float).reshape(4, 2, 3)
BPHI = np.full_like(PSI, 2.0)
PSI_SEP = PSI[:, 0, 2]


@pytest.fixture
def native_equilibrium(tmp_path):
    path = tmp_path / "source.h5"
    with h5py.File(path, "w") as data:
        data["time"] = TIME
        data["grid/r"] = R
        data["grid/z"] = Z
        data["equilibrium/psi"] = PSI
        data["equilibrium/Bphi"] = BPHI
        data["equilibrium/psiSep"] = PSI_SEP
        data["equilibrium/cocos"] = 17
    return path


@pytest.fixture
def run_inputs(tmp_path):
    mesh = tmp_path / "source.msh"
    mesh.write_text(
        "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n"
        "$Nodes\n3\n1 1.2 -0.5 0\n2 1.8 -0.5 0\n3 1.8 0.5 0\n$EndNodes\n"
        "$Elements\n4\n1 1 2 5 5 1 2\n2 1 2 6 6 2 3\n3 1 2 7 7 3 1\n"
        "4 2 2 1 1 1 2 3\n$EndElements\n"
    )
    template = tmp_path / "param_initial.txt"
    template.write_text(
        "&SWITCH_LST target_variable=2, transport_1d=.true., impurity_radiation=.true. /\n"
        "&INPUT_LST field_path='old.h5', transport_model_path='transport.nml',"
        " impurity_model_path='impurity.nml', zeff_path='zeff.h5' /\n"
        "&ADAPT_LST adaptivity=.true. /\n&TIME_LST /\n"
        "&PHYS_LST bcflags(5:7) = 55, 56, 50, diff_n=20.0, Pohmic=4.8e-14, "
        "density_source=1.59, ener_source_e=150, ener_source_ee=150, sigma_source=0.05, "
        "fluxg_trunc=0.2, part_source=0, ener_source=0 /\n"
        "&LSSOLV_LST sollib=1 /\n"
    )
    ref = tmp_path / "reference_nodes.h5"
    with h5py.File(ref, "w") as data:
        data["fixture"] = 0
    return dict(mesh=mesh, param_template=template, reference_nodes=ref)


def test_imas_equilibrium_only_matches_external_source(tmp_path, native_equilibrium):
    imas = pytest.importorskip("imas")
    uri = str(tmp_path / "equilibrium.nc")
    with imas.DBEntry(uri, "x") as entry:
        ids = entry.factory.equilibrium()
        ids.ids_properties.homogeneous_time = 1
        ids.time = TIME
        ids.time_slice.resize(TIME.size)
        for i, time_slice in enumerate(ids.time_slice):
            time_slice.global_quantities.psi_boundary = PSI_SEP[i]
            time_slice.profiles_2d.resize(2)
            profile = time_slice.profiles_2d[1]
            profile.grid_type.index = 1
            profile.grid.dim1 = R
            profile.grid.dim2 = Z
            profile.psi = PSI[i].T
            profile.b_field_phi = BPHI[i].T
        entry.put(ids, occurrence=2)

    selections = inspect_imas_entries([{"uri": uri, "label": "Equilibrium", "run": 5}])
    assert [(item.ids, item.occurrence, item.time_range) for item in selections] == [
        ("equilibrium", 2, (0.0, 3.0)),
    ]
    window = (1.2, 2.1)
    imas_input = load_imas_equilibrium(uri, occurrence=2, grid_index=1, window=window, cocos=17)
    external = load_equilibrium_file(native_equilibrium, window=window)
    np.testing.assert_array_equal(imas_input.time, [1.0, 2.0, 3.0])
    for name in ("time", "r", "z", "psi_sep"):
        np.testing.assert_array_equal(getattr(imas_input, name), getattr(external, name))
    for name in ("psi", "Bphi"):
        np.testing.assert_array_equal(imas_input.fields[name], external.fields[name])
    assert imas_input.cocos == external.cocos
    with pytest.raises(ValueError, match="cover"):
        load_imas_equilibrium(uri, occurrence=2, grid_index=1, window=(-1.0, 1.0))


def test_prepare_fixed_equilibrium_retains_native_density_samples(tmp_path, native_equilibrium):
    pytest.importorskip("f90nml")
    equilibrium = load_equilibrium_file(native_equilibrium, frame=0)
    target = DensityTarget(TIME, np.array([4.0, 20.0, 6.0, 4.0]),
                           np.array([[1.0, 0.1], [2.0, 0.1]]), 0.0)
    paths, traces = prepare_cold_start_inputs(tmp_path, equilibrium, (0.5, 2.5), target=target)
    saved_time, density = read_control_trace(paths["target_density_path"], "target_density")
    np.testing.assert_array_equal(saved_time, [0.5, 1.0, 2.0, 2.5])
    np.testing.assert_array_equal(density, [12.0, 20.0, 6.0, 5.0])
    np.testing.assert_array_equal(traces["Line density"][1], density / 2)


def test_gaussian_heating_conserves_power_and_species_split(tmp_path):
    r = np.linspace(1.0, 3.0, 21)
    z = np.linspace(-1.0, 1.0, 21)
    psi = ((r - 2.0) ** 2 + z[:, None] ** 2)[None, ...]
    psi = np.repeat(psi, 2, axis=0)
    times = np.array([0.0, 1.0])
    equilibrium = EquilibriumInput(
        times, r, z, np.full(2, 0.64), {"psi": psi, "Bphi": np.ones_like(psi)},
        psi_axis=np.zeros(2), axis_rz=np.array([[2.0, 0.0], [2.0, 0.0]]),
    )
    product = write_gaussian_heating(tmp_path / "heat.h5", equilibrium, (times, [100.0, 200.0]),
                                     rho_center=0.45, rho_sigma=0.2, absorbed_fraction=0.5,
                                     ion_fraction=0.25)
    time, power = read_heating_trace(product)
    np.testing.assert_array_equal(time, times)
    np.testing.assert_allclose(power, [50.0, 100.0])
    with h5py.File(product, "r") as h5:
        ions, electrons = h5["heating/ions"][:], h5["heating/electrons"][:]
    np.testing.assert_allclose(3 * ions, electrons)
    assert not np.any(ions[psi >= 0.64])


@pytest.mark.parametrize("override_nodes", [False, True])
@pytest.mark.parametrize("legacy_pohmic", [False, True])
def test_stage_fixed_ohmic_run_preserves_case_settings(tmp_path, native_equilibrium, run_inputs,
                                                      override_nodes, legacy_pohmic):
    f90nml = pytest.importorskip("f90nml")
    source = load_equilibrium_file(native_equilibrium, frame=2)
    destination = tmp_path / "runs" / "ohmic"
    settings = dict(start=10.0, stop=10.01, dt=0.005, puff=4e18, zeff=1.1)
    if not override_nodes:
        run_inputs.pop("reference_nodes")
    if not legacy_pohmic:
        template = run_inputs["param_template"]
        modern = f90nml.read(template)
        modern["phys_lst"].pop("pohmic")
        modern.write(template, force=True)
    run = stage_ohmic_run(destination, source, **run_inputs, **settings)
    deck = f90nml.read(run / "param.txt")

    assert deck["switch_lst"]["ohmicsrc"]
    assert deck["switch_lst"]["target_variable"] == 0
    assert not deck["switch_lst"]["transport_1d"]
    assert not deck["switch_lst"]["impurity_radiation"]
    assert deck["input_lst"]["field_path"] == "equilibrium.h5"
    assert deck["input_lst"]["zeff_path"] == ""
    assert deck["input_lst"]["transport_model_path"] == ""
    assert deck["input_lst"]["impurity_model_path"] == ""
    assert deck["phys_lst"]["bcflags"] == [55, 56, 50]
    assert deck["phys_lst"].start_index["bcflags"] == [5]
    assert deck["phys_lst"]["diff_n"] == 20.0
    assert not {"pohmic", "density_source", "ener_source_e", "ener_source_ee", "sigma_source",
                "fluxg_trunc", "part_source", "ener_source"} & deck["phys_lst"].keys()
    assert deck["phys_lst"]["epn"] == 2.5
    assert "import_diffusion_1d" not in deck["switch_lst"]
    assert "diffusion_1d_path" not in deck["input_lst"]
    assert deck["phys_lst"]["puff"] == 4e18
    assert deck["phys_lst"]["zeff"] == 1.1
    assert deck["time_lst"]["time_units"] == "seconds"
    assert deck["time_lst"]["t_start"] == 10.0
    assert deck["lssolv_lst"]["sollib"] == 1

    np.testing.assert_array_equal(load_equilibrium_file(run / "equilibrium.h5").fields["psi"], PSI[2:3])
    assert (run / "mesh.msh").read_bytes() == run_inputs["mesh"].read_bytes()
    table = run / "positionFeketeNodesTri2D.h5"
    assert table.is_file() == override_nodes
    if override_nodes:
        assert table.read_bytes() == run_inputs["reference_nodes"].read_bytes()
    assert (run / "outputs").is_dir()
    with pytest.raises(FileExistsError):
        stage_ohmic_run(destination, source, **run_inputs, **settings)


def test_stage_checks_run_window_and_stored_fields(tmp_path, native_equilibrium, run_inputs):
    pytest.importorskip("f90nml")
    source = load_equilibrium_file(native_equilibrium)
    destination = tmp_path / "run"
    with pytest.raises(ValueError, match="cover the run time window"):
        stage_ohmic_run(destination, source, **run_inputs, start=1.0, stop=4.0, dt=0.1, puff=0)
    with pytest.raises(ValueError, match="requires Br, Bz and Jtor"):
        stage_ohmic_run(
            destination, source, **run_inputs, start=1.0, stop=2.0, dt=0.1, puff=0,
            compute_from_flux=False,
        )
    assert not destination.exists()


def test_stage_tagged_geometry_reads_wall_spans_in_contour_order(tmp_path, native_equilibrium, run_inputs):
    f90nml = pytest.importorskip("f90nml")
    points = [[1.1, -0.5], [1.9, -0.5], [1.9, 0.5], [1.1, 0.5]]
    with pytest.raises(ValueError, match="outline is open"):
        join_wall_surfaces([("Reference wall", points)])
    plain, no_tags = join_wall_surfaces([("Reference wall", points)], close_open_outline=True)
    np.testing.assert_array_equal(plain, points)
    assert no_tags == {}
    contour, recorded = join_wall_surfaces([
        ("Puff", points[:2]), ("Wall", points[1:]), ("Pump", [points[-1], points[0]]),
    ])
    assert recorded == {"puff": [(0, 1)], "pump": [(3, 0)]}
    with pytest.raises(ValueError, match="disjoint"):
        write_wall_geometry(tmp_path / "overlap.geo", contour, pump=[(3, 1)], puff=[(0, 1)], mesh_size=0.1)
    geometry = write_wall_geometry(tmp_path / "outline.geo", contour, mesh_size=0.1, max_mesh_size=0.2, **recorded)
    geometry_text = geometry.read_text()
    assert 'Physical Curve("PUMP", 5) = {4};' in geometry_text
    assert 'Physical Curve("PUFF", 6) = {1};' in geometry_text
    assert 'Mesh.MeshSizeMax = 0.2;' in geometry_text
    clockwise = write_wall_geometry(tmp_path / "clockwise.geo", contour[::-1],
                                    pump=[(0, 1)], puff=[(2, 3)], mesh_size=0.1)
    assert 'Curve Loop(1) = {4, 3, 2, 1};' in clockwise.read_text()
    assert 'Line(1) = {2, 1};' in clockwise.read_text()

    deck = f90nml.read(run_inputs["param_template"])
    deck["switch_lst"].update(read_gmsh=True, target_variable=0, transport_1d=False,
                              impurity_radiation=False)
    deck["input_lst"]["zeff_path"] = ""
    deck["time_lst"].update(time_mode="adaptive", time_units="seconds", t_start=0.0, t_final=3.0)
    run = stage_transient_run(tmp_path / "geo", load_equilibrium_file(native_equilibrium),
                              mesh=geometry, param_template=deck, input_files={})
    assert (run / "geometry.geo").read_bytes() == geometry.read_bytes()
    assert not (run / "mesh.msh").exists()
    assert f90nml.read(run / "param.txt")["adapt_lst"]["geometry_path"] == "geometry.geo"
    assert "diffusion_1d_path" not in f90nml.read(run / "param.txt")["input_lst"]
    launcher = write_run_launcher(run, tmp_path / "solver")
    assert '"$PWD/"geometry.geo' in launcher.read_text()


def test_stage_prescribed_transport_profile(tmp_path, native_equilibrium, run_inputs):
    f90nml = pytest.importorskip("f90nml")
    from hdg_postprocess.imas.input import configure_cold_start_deck

    profile = tmp_path / "profile.h5"
    profile.write_bytes(b"prescribed transport")
    model = tmp_path / "transport.nml"
    model.write_text("&transport_model_1d_lst transport_model='prescribed', profile_path='profile.h5' /\n")
    deck = f90nml.read(run_inputs["param_template"])
    deck["utils_lst"] = {}
    deck["switch_lst"].update(read_gmsh=True, import_diffusion_1d=False)
    deck["input_lst"]["diffusion_1d_path"] = ""
    deck["adapt_lst"]["adaptivity"] = False
    deck["time_lst"].update(time_mode="adaptive", time_units="seconds", t_start=0.0, t_final=3.0)
    assets = {"transport_model_path": model}
    deck = configure_cold_start_deck(deck, assets, {"Puff": ([0.0], [1e20]), "Effective charge": ([0.0], [1.5])})
    run = stage_transient_run(tmp_path / "run", load_equilibrium_file(native_equilibrium),
                              mesh=run_inputs["mesh"], param_template=deck, input_files=assets)
    staged = f90nml.read(run / "param.txt")
    assert staged["switch_lst"]["transport_1d"]
    assert "import_diffusion_1d" not in staged["switch_lst"]
    assert "diffusion_1d_path" not in staged["input_lst"]
    assert f90nml.read(run / "transport_model.nml")["transport_model_1d_lst"]["profile_path"] == "transport_profiles.h5"
    assert (run / "transport_profiles.h5").read_bytes() == profile.read_bytes()
    assert f90nml.read(model)["transport_model_1d_lst"]["profile_path"] == "profile.h5"


@pytest.mark.parametrize("explicit_profile", [False, True])
def test_stage_migrates_legacy_diffusion(tmp_path, native_equilibrium, run_inputs, explicit_profile):
    f90nml = pytest.importorskip("f90nml")
    from hdg_postprocess.imas.input import configure_cold_start_deck

    profile = tmp_path / "legacy.h5"
    profile.write_bytes(b"legacy diffusion table")
    template = run_inputs["param_template"]
    deck = f90nml.read(template)
    deck["utils_lst"] = {}
    deck["switch_lst"].update(read_gmsh=True, import_diffusion_1d=not explicit_profile, transport_1d=False)
    deck["input_lst"]["diffusion_1d_path"] = "legacy.h5" if not explicit_profile else ""
    deck["adapt_lst"]["adaptivity"] = False
    deck["time_lst"].update(time_mode="adaptive", time_units="seconds", t_start=0.0, t_final=3.0)
    deck.write(template, force=True)
    assets = {"diffusion_1d_path": profile} if explicit_profile else {}
    deck = configure_cold_start_deck(template, assets, {"Puff": ([0.0], [1e20]), "Effective charge": ([0.0], [1.5])})
    run = stage_transient_run(tmp_path / "run", load_equilibrium_file(native_equilibrium),
                              mesh=run_inputs["mesh"], param_template=deck, input_files=assets)
    staged = f90nml.read(run / "param.txt")
    assert staged["switch_lst"]["transport_1d"]
    assert "import_diffusion_1d" not in staged["switch_lst"]
    assert "diffusion_1d_path" not in staged["input_lst"]
    model = f90nml.read(run / "transport_model.nml")["transport_model_1d_lst"]
    assert model == dict(transport_model="prescribed", profile_path="transport_profiles.h5",
                         profile_operation="add", transport_region_policy="legacy_all_regions")
    assert (run / "transport_profiles.h5").read_bytes() == profile.read_bytes()

    deck["switch_lst"]["transport_1d"] = True
    with pytest.raises(ValueError, match="requires separate review"):
        configure_cold_start_deck(deck, assets, {"Puff": ([0.0], [1e20]), "Effective charge": ([0.0], [1.5])})
    with pytest.raises(ValueError, match="requires separate review"):
        stage_transient_run(tmp_path / "combined", load_equilibrium_file(native_equilibrium),
                            mesh=run_inputs["mesh"], param_template=deck, input_files=assets)
    assert not (tmp_path / "combined").exists()


def test_stage_ohmic_migrates_legacy_diffusion(tmp_path, native_equilibrium, run_inputs):
    f90nml = pytest.importorskip("f90nml")
    profile = tmp_path / "legacy.h5"
    profile.write_bytes(b"legacy diffusion table")
    template = run_inputs["param_template"]
    deck = f90nml.read(template)
    deck["switch_lst"].update(import_diffusion_1d=True, transport_1d=False)
    deck["input_lst"]["diffusion_1d_path"] = profile.name
    deck.write(template, force=True)
    run = stage_ohmic_run(tmp_path / "ohmic", load_equilibrium_file(native_equilibrium, frame=2),
                          **run_inputs, start=10.0, stop=10.01, dt=0.005, puff=4e18)
    staged = f90nml.read(run / "param.txt")
    assert staged["switch_lst"]["transport_1d"]
    assert "import_diffusion_1d" not in staged["switch_lst"]
    assert "diffusion_1d_path" not in staged["input_lst"]
    assert (run / "transport_profiles.h5").read_bytes() == profile.read_bytes()
    assert f90nml.read(run / "transport_model.nml")["transport_model_1d_lst"]["profile_operation"] == "add"


def test_wall_picks_shorter_arc_and_preserves_zoom():
    pytest.importorskip("ipympl")
    from matplotlib.backend_bases import MouseEvent

    points = np.array([[1., 0.], [2., 0.], [2., 2.], [1., 2.]])
    panel, spans = wall_span_picker(points)
    modes, buttons, _, _, canvas = panel.children
    axis = canvas.figure.axes[0]
    limits = (0.9, 2.1)
    axis.set_xlim(limits)
    canvas.draw()

    def pick(vertex):
        x, y = axis.transData.transform(points[vertex])
        event = MouseEvent("button_press_event", canvas, x, y, button=1)
        canvas.callbacks.process(event.name, event)

    modes.value = "puff"
    pick(0)
    pick(3)
    assert spans()["puff"] == [(3, 0)]
    assert axis.get_xlim() == limits
    modes.value = "pump"
    pick(1)
    pick(2)
    assert spans()["pump"] == [(1, 2)]
    buttons.children[0].click()
    assert spans() == {"puff": [(3, 0)], "pump": []}
    canvas.close()


def test_fitted_wall_preserves_tag_endpoints_and_hole(tmp_path):
    contour = np.array([[1., 0.], [3., 0.], [3., 1.], [2.5, 1.15], [2., 1.2],
                        [1.5, 1.15], [1., 1.]])
    hole = np.array([[1.7, 0.3], [2.3, 0.3], [2.3, 0.7], [1.7, 0.7]])
    geometry = write_wall_geometry(tmp_path / "rounded.geo", contour, pump=[(0, 1)], puff=[(2, 3)],
                                   holes=[hole], mesh_size=0.1, curve_tolerance=0.002, corner_radius=0.02)
    text = geometry.read_text()
    assert "Circle(" in text and "Bezier(" in text and "Plane Surface(1) = {1, 2};" in text
    assert "Point(1) = {1, 0, 0, 0.1};" in text and "Point(2) = {3, 0, 0, 0.1};" in text
    assert 'Physical Curve("PUMP", 5) = {1};' in text
    assert 'Physical Curve("PUFF", 6)' in text
    with pytest.raises(ValueError, match="within the exterior"):
        write_wall_geometry(tmp_path / "outside.geo", contour, pump=[], puff=[],
                            holes=[hole + [2, 0]], mesh_size=0.1, curve_tolerance=0.002)


def test_fitted_wall_combines_nearly_straight_tagged_span(tmp_path):
    outline = np.array([[1., 0.], [1.3, 0.0001], [1.7, -0.0001], [2., 0.], [2.5, 0.15],
                        [2.6, 0.65], [1.7, 1.3], [0.6, 1.], [0.5, 0.15]])
    geometry = write_wall_geometry(tmp_path / "wall.geo", outline, pump=[(0, 3)], puff=[],
                                   mesh_size=0.15, curve_tolerance=0.003)
    text = geometry.read_text()
    assert 'Physical Curve("PUMP", 5) = {1};' in text
    assert 'Line(1) = {1, 2};' in text


def test_mesh_uses_gmsh_from_solver_environment(tmp_path):
    from shlex import quote

    sdk = tmp_path / "Gmsh SDK"
    executable = sdk / "bin/gmsh"
    executable.parent.mkdir(parents=True)
    executable.write_text('#!/bin/sh\ntest "$MESH_ENV_TEST" = ready || exit 1\necho mesh > "$6"\n')
    executable.chmod(0o755)
    environment = tmp_path / "solver setup.sh"
    environment.write_text(f"export MHDG_GMSH_DIR={quote(str(sdk))}\nexport MESH_ENV_TEST=ready\n"
                           "unset GMSH_EXECUTABLE\n")
    geometry = tmp_path / "wall.geo"
    geometry.touch()
    mesh = mesh_wall_geometry(geometry, tmp_path / "wall.msh", environment=environment)
    assert mesh.read_text() == "mesh\n"


def test_startup_mesh_preview_reads_physical_tags(tmp_path):
    mesh = tmp_path / "mesh.msh"
    mesh.write_text(
        "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n"
        "$Nodes\n4\n10 1 0 0\n20 2 0 0\n30 2 1 0\n40 1 1 0\n$EndNodes\n"
        "$Elements\n4\n1 1 2 5 1 10 20\n2 1 2 6 2 30 40\n"
        "3 2 2 4 1 10 20 30\n4 2 2 4 1 10 30 40\n$EndElements\n"
    )
    figure, counts = plot_startup_mesh(mesh)
    assert counts == {"cells": 2, "longest_corner_edge_m": pytest.approx(np.sqrt(2)), "pump": 1, "puff": 1}
    assert [line.get_text() for line in figure.axes[0].get_legend().get_texts()] == ["Pump", "Puff"]


@pytest.mark.parametrize("edit_template", [False, True])
def test_stage_moving_run_preserves_feedback_and_active_files(tmp_path, native_equilibrium, run_inputs, edit_template):
    f90nml = pytest.importorskip("f90nml")
    template = run_inputs["param_template"]
    deck = f90nml.read(template)
    deck["switch_lst"].update(read_gmsh=True, target_variable=1, external_heating=True)
    deck["time_lst"].update(time_mode="adaptive", time_units="seconds", t_start=0.0, t_final=3.0, tis=1)
    deck["utils_lst"] = {"line_integrated_density_diagnostics": True}
    deck.write(template, force=True)
    equilibrium = load_equilibrium_file(native_equilibrium)
    files = {}
    for key in ("target_density_path", "external_heating_path", "transport_model_path",
                "impurity_model_path", "zeff_path", "geometry_path"):
        path = tmp_path / key
        if key == "target_density_path":
            with h5py.File(path, "w") as data:
                for name, value in zip(("x_lower", "y_lower", "x_upper", "y_upper"),
                                       (1.1, -0.5, 1.9, 0.5)):
                    data[name] = value
        else:
            path.write_text(key)
        files[key] = path
    with pytest.raises(ValueError, match="target_density_path"):
        stage_transient_run(
            tmp_path / "incomplete", equilibrium, **run_inputs,
            input_files={key: path for key, path in files.items() if key != "target_density_path"},
        )
    if edit_template:
        deck["time_lst"]["dt_max"] = 0.2
    run = stage_transient_run(
        tmp_path / "run", equilibrium, mesh=run_inputs["mesh"],
        param_template=deck if edit_template else template,
        input_files=files, window=(0.25, 2.5),
    )
    staged = f90nml.read(run / "param.txt")
    assert staged["time_lst"]["time_mode"] == "adaptive"
    assert staged["time_lst"]["t_start"] == 0.25
    assert staged["switch_lst"]["me"]
    assert staged["switch_lst"]["target_variable"] == 1
    assert staged["input_lst"]["density_chord"] == [1.1, -0.5, 1.9, 0.5]
    assert staged["phys_lst"].start_index["bcflags"] == [5]
    if edit_template:
        assert staged["time_lst"]["dt_max"] == 0.2
        assert deck["time_lst"]["t_start"] == 0.0
        assert deck["input_lst"]["field_path"] == "old.h5"
        assert "dt_max" not in f90nml.read(template)["time_lst"]
    for key, file in files.items():
        group = "adapt_lst" if key == "geometry_path" else "input_lst"
        assert (run / staged[group][key]).read_bytes() == file.read_bytes()
    assert not (run / "positionFeketeNodesTri2D.h5").exists()
    launcher = write_run_launcher(run, tmp_path / "solver binary", mpi_ranks=4, omp_threads=3)
    assert 'mpirun -n 4' in launcher.read_text()
    assert '"$PWD/mesh.msh"' in launcher.read_text()
