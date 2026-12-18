import numpy as np

from hdg_postprocess.core.solution import transport_1d_postprocess as transport_1d_ops


class SolutionTransport1DGroup:
    """Thin read-only wrapper around one saved transport_1d HDF5 subgroup."""

    def __init__(self, data):
        self._data = data or {}

    def __bool__(self):
        return bool(self._data)

    def __contains__(self, name):
        return name in self._data

    def __getitem__(self, name):
        return np.asarray(self._data[name])

    def __getattr__(self, name):
        if name in self._data:
            return np.asarray(self._data[name])
        raise AttributeError(name)

    def get(self, name, default=None):
        value = self._data.get(name, default)
        if value is default:
            return default
        return np.asarray(value)

    def keys(self):
        return self._data.keys()

    def items(self):
        return ((key, np.asarray(value)) for key, value in self._data.items())

    def as_dict(self):
        return {key: np.asarray(value) for key, value in self._data.items()}


class SolutionTransport1D:
    """Facade for saved and derived 1D transport postprocessing data.

    The facade exposes three levels of access:
    - saved grouped HDF5 data via ``profiles``, ``coefficients``, and ``params``
    - 1D profile reconstruction via raw/effective/derived helpers
    - projection of saved or effective coefficients onto solution views
    """

    def __init__(self, solution):
        self._solution = solution

    def _root(self):
        if not self._solution.raw.transport_1d:
            return {}
        return self._solution.raw.transport_1d[0]

    @property
    def available(self):
        root = self._root()
        return bool(root)

    @property
    def datasets(self):
        if not self.available:
            return {}
        return dict(self._root())

    def _group(self, name):
        if not self.available:
            return SolutionTransport1DGroup({})
        group = self._root().get(name, {})
        return SolutionTransport1DGroup(group)

    @property
    def profiles(self):
        return self._group("profiles")

    @property
    def coefficients(self):
        return self._group("coefficients")

    @property
    def params(self):
        return self._group("params")

    def get(self, name, default=None):
        if not self.available:
            return default
        root = self._root()
        if name in root:
            value = root.get(name, default)
        elif name in root.get("profiles", {}):
            value = root["profiles"].get(name, default)
        elif name in root.get("coefficients", {}):
            value = root["coefficients"].get(name, default)
        elif name in root.get("params", {}):
            value = root["params"].get(name, default)
        else:
            value = default
        if value is default:
            return default
        return np.asarray(value)

    @property
    def rho_grid(self):
        return self.get("rho_grid")

    @property
    def shell_weight(self):
        return self.get("shell_weight")

    @property
    def U_fs(self):
        return self.get("U_fs")

    @property
    def Q_fs(self):
        return self.get("Q_fs")

    @property
    def Q_rad_fs(self):
        return self.get("Q_rad_fs")

    @property
    def Q_rad_sum(self):
        return self.get("Q_rad_sum")

    @property
    def chi_i_fs(self):
        return self.get("chi_i_fs")

    @property
    def chi_e_fs(self):
        return self.get("chi_e_fs")

    @property
    def d_fs(self):
        return self.get("d_fs")

    @property
    def nu_mom_fs(self):
        return self.get("nu_mom_fs")

    @property
    def vpinch_fs(self):
        return self.get("vpinch_fs")

    @property
    def coefficient_names(self):
        return transport_1d_ops.coefficient_keys()

    @property
    def derived_names(self):
        return transport_1d_ops.derived_keys()

    def raw_profiles(self, *, dimensional=False):
        """Return saved 1D transport coefficient profiles on rho_grid."""
        return transport_1d_ops.raw_transport_profiles(self._solution, dimensional=dimensional)

    def effective_profiles(self, *, dimensional=True, rho=None, region="main"):
        """Reconstruct effective coefficients on the main or an explicit radial branch."""
        return transport_1d_ops.effective_transport_profiles(self._solution, dimensional=dimensional, rho=rho, region=region)

    def derived_profiles(self, *, dimensional=True):
        """Return derived 1D plasma profiles reconstructed from U_fs and Q_rad_fs."""
        return transport_1d_ops.derived_transport_profiles(self._solution, dimensional=dimensional)

    def profile(self, name, *, effective=True, dimensional=True, rho=None, region="main"):
        """Return a single 1D transport profile by name."""
        return transport_1d_ops.transport_profile(
            self._solution,
            name,
            effective=effective,
            dimensional=dimensional,
            rho=rho, region=region,
        )

    def coefficient_profiles(self, *, view=None, effective=True, dimensional=True, rho=None, region="main"):
        """Return 1D transport coefficients or projected transport fields.

        With ``view=None`` the result is a 1D bundle on ``rho_grid``.
        With ``view='simple' | 'full' | 'gauss'`` the result is projected to the
        requested solution view and includes the local ``rho`` field. Effective
        mesh fields use local topology. For 1D output, ``rho`` overrides the
        saved grid and ``region`` selects main/core/main_sol/private_flux.
        """
        return transport_1d_ops.transport_coefficients(
            self._solution,
            view=view,
            effective=effective,
            dimensional=dimensional,
            rho=rho, region=region,
        )

    def rho(self, *, view="simple"):
        """Return the local rho_pol_norm field on the requested transport view."""
        return transport_1d_ops.transport_rho_field(self._solution, view=view)

    def project(self, name, *, view="simple", effective=True, dimensional=True):
        """Project one transport coefficient profile onto a solution view."""
        return transport_1d_ops.project_transport_profile(
            self._solution,
            name,
            view=view,
            effective=effective,
            dimensional=dimensional,
        )

    def projected_profiles(self, *, view="simple", effective=True, dimensional=True):
        """Project all available transport coefficients onto a solution view."""
        return transport_1d_ops.projected_transport_profiles(
            self._solution,
            view=view,
            effective=effective,
            dimensional=dimensional,
        )
