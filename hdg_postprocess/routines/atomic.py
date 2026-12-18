import numpy as np
from .plasma import calculate_Ti_cons, calculate_u_cons


def _flatten_solution_nodes(solutions):
    if solutions.ndim > 2:
        shape = solutions.shape[:2]
        return solutions.reshape(shape[0] * shape[1], solutions.shape[2]), shape
    return solutions, None


def _reshape_node_values(values, shape):
    if shape is None:
        return values
    return values.reshape(shape)


def _reshape_node_matrix(values, shape):
    if shape is None:
        return values
    return values.reshape(shape[0], shape[1], values.shape[1])


def _te_from_internal_energy(solutions, T0, Mref, energy_idx):
    return T0 * 2 / 3 / Mref * solutions[:, energy_idx] / solutions[:, 0]


def _te_from_total_energy(solutions, T0, Mref):
    return T0 * 2 / 3 / Mref * (
        solutions[:, 2] / solutions[:, 0] - 0.5 * solutions[:, 1] ** 2 / solutions[:, 0] ** 2
    )


def _masked_te_ne_from_internal_energy(
    solutions, T0, n0, Mref, tol, energy_idx=3, *, te_fallback=1e-10, ne_fallback=None
):
    te = np.full_like(solutions[:, 0], te_fallback)
    ne = np.full_like(solutions[:, 0], n0 * 1e-20 if ne_fallback is None else ne_fallback)
    good_idx = (solutions[:, 0] > tol) & (solutions[:, energy_idx] > tol)
    te[good_idx] = _te_from_internal_energy(solutions[good_idx], T0, Mref, energy_idx)
    ne[good_idx] = n0 * solutions[good_idx, 0]
    return te, ne


def _rho_view(solutions, cons_idx):
    return solutions[..., cons_idx[b"rho"]]


def _rhon_view(solutions, cons_idx):
    return solutions[..., cons_idx[b"rhon"]]


def _reaction_source(density_a, density_b, sigma):
    return density_a * density_b * sigma


def _plasma_neutral_reaction_source(solutions, sigma, n0, cons_idx):
    return _reaction_source(n0 * solutions[..., 0], n0 * _rhon_view(solutions, cons_idx), sigma)


def _neutral_parallel_energy_gain(solutions, sigma, n0, energy_scale, cons_idx):
    if b"Gamman" not in cons_idx:
        return 0.0
    momentum = solutions[..., cons_idx[b"Gamman"]]
    density = _rhon_view(solutions, cons_idx)
    momentum_squared_over_density = np.divide(
        momentum**2, density, out=np.zeros_like(momentum, dtype=float), where=density > 0.0,
    )
    return (
        0.5 * energy_scale * n0**2 * _rho_view(solutions, cons_idx) * momentum_squared_over_density * sigma
    )


def _electron_electron_reaction_source(solutions, sigma, n0, cons_idx):
    electron_density = n0 * _rho_view(solutions, cons_idx)
    return _reaction_source(electron_density, electron_density, sigma)

def compute_iz_rate_NRL(te,te_min):

    Ery=13.6
    te = np.maximum(te,te_min)
    E0 = te/Ery
    return 1e-11*np.sqrt(E0)/(Ery**1.5)/(6+E0)*np.exp(-1/E0)

def compute_cx_rate_legacy(te):
    return 2.5e-15/np.exp(-0.5)*np.exp(-1/2/te)

def compute_rec_rate_NRL(te,te_min):
    Ery = 13.6
    E0 = np.minimum(Ery/te,Ery/0.1)
    sigmavrec = 5.2e-20*np.sqrt(E0)*(0.43 + 0.5*np.log(E0) + 0.469*(E0**(-1./3)))
    return sigmavrec

def eirene_fit_1D_log(te,params):
    """
    This routine calculates AMJUEL 1D rate (typically on temperature) in loglog space
    for given temperature and coefficients
    Also used for extrapolation of thermal OpenADAS case
    """
    result = np.zeros_like(te)
    for i in range(params.shape[0]):
        result+=params[i]*np.log(te)**i
    return result
def d_eirene_fit_1D_dte(te,params):
    """
    calculates derivative of AMJUEL 1D spline in loglog space
    """
    res = np.zeros_like(te)
    for i in range(1,params.shape[0]):
        res+=i*params[i]*np.log(te)**(i-1)
    return res

def eirene_fit_1D(te,params,te_min,te_max):
    """
    This routine calculates extrapolated AMJUEL 1D rate (typically on temperature) 
    for given temperature and coefficients
    Also used for extrapolation of thermal OpenADAS case
    """
    result = np.zeros_like(te)
    #good indices
    index_1 = (te>=te_min)&(te<=te_max)
    result[index_1] = eirene_fit_1D_log(te[index_1],params)
    #bad indices
    index_2 = (te<te_min)
    result[index_2] = eirene_fit_1D_log(te_min*np.ones_like(te[index_2]),params)
    result[index_2] += (d_eirene_fit_1D_dte(te_min*np.ones_like(te[index_2]),params)*
                        (np.log(te[index_2])-np.log(te_min*np.ones_like(te[index_2]))))
    
    index_3 = (te>te_max)
    result[index_3] = eirene_fit_1D_log(te_max*np.ones_like(te[index_3]),params)
    result[index_3] += (d_eirene_fit_1D_dte(te_max*np.ones_like(te[index_3]),params)*
                        (np.log(te[index_3])-np.log(te_max*np.ones_like(te[index_3]))))
    
    return np.exp(result)/1e6


def d_eirene_fit_dte(M,params):
    """
    partial derivative value in log log space
    """
    t_shape,ne_shape = params.shape
    te,ne = M
    result = 0
    for i in range(1,t_shape):
        for j in range(ne_shape):
            result+=params[i,j]*i*np.log(ne/1e14)**(j)*np.log(te)**(i-1)
    return result

def eirene_fit(M,params,te_min,te_max,ne_min, ne_max):
    te,ne = M
    t_shape,ne_shape = params.shape    
    result = np.zeros_like(te) 
    ## region 1, in the range of applicability
    # part in good ne, te:
    index_1 = (ne>=ne_min)*(ne<=ne_max)*(te>=te_min)*(te<=te_max) 
    for i in range(t_shape):
        for j in range(ne_shape):
            result[index_1]+=params[i,j]*np.log(ne[index_1]/1e14)**j*np.log(te[index_1])**i
    ##region 2
    # ne<ne_min, te in good range:
    index_2 = (ne<ne_min)*(te>=te_min)*(te<=te_max) 
    for i in range(t_shape):
        result[index_2]+=params[i,0]*np.log(te[index_2])**i


    ##region 3 
    #ne<ne_min, te<te_min 
    index_3 = (ne<ne_min)*(te<te_min)
    for i in range(t_shape):
        #for j in range(ne_shape):
        result[index_3]+=params[i,0]*np.log(te_min)**i
    result[index_3] += d_eirene_fit_dte(np.vstack([te_min*np.ones_like(te[index_3]),ne_min*np.ones_like(ne[index_3])]), params)*(np.log(te[index_3])-np.log(te_min))
   
    ##region 4 
    #ne good, te<te_min 
    index_4 = (ne>=ne_min)*(ne<=ne_max)*(te<te_min)
    for i in range(t_shape):
        for j in range(ne_shape):
            result[index_4]+=params[i,j]*np.log(ne[index_4]/1e14)**j*np.log(te_min)**i
    result[index_4] += d_eirene_fit_dte(np.vstack([te_min*np.ones_like(te[index_4]),ne[index_4]]), params)*(np.log(te[index_4])-np.log(te_min))

    ##region 5 
    #ne>ne_max, te<te_min 
    index_5 = (ne>ne_max)*(te<te_min)
    for i in range(t_shape):
        for j in range(ne_shape):
            result[index_5]+=params[i,j]*np.log(ne_max/1e14)**j*np.log(te_min)**i
    result[index_5] += d_eirene_fit_dte(np.vstack([te_min*np.ones_like(te[index_5]),ne_max*np.ones_like(ne[index_5])]), params)*(np.log(te[index_5])-np.log(te_min))

    ##region 6 
    #ne>ne_max, te norm
    index_6 = (ne>ne_max)*(te>=te_min)*(te<=te_max) 
    for i in range(t_shape):
        for j in range(ne_shape):
            result[index_6]+=params[i,j]*np.log(ne_max/1e14)**j*np.log(te[index_6])**i

    ##region 7 
    #ne>ne_max, te>te_max
    index_7 = (ne>ne_max)*(te>te_max)
    for i in range(t_shape):
        for j in range(ne_shape):
            result[index_7]+=params[i,j]*np.log(ne_max/1e14)**j*np.log(te_max)**i
    result[index_7] += d_eirene_fit_dte(np.vstack([te_max*np.ones_like(te[index_7]),ne_max*np.ones_like(ne[index_7])]), params)*(np.log(te[index_7])-np.log(te_max))        
    

    ##region 8 
    #ne normal, te>te_max
    index_8 = (ne>=ne_min)*(ne<=ne_max)*(te>te_max)
    for i in range(t_shape):
        for j in range(ne_shape):
            result[index_8]+=params[i,j]*np.log(ne[index_8]/1e14)**j*np.log(te_max)**i
    result[index_8] += d_eirene_fit_dte(np.vstack([te_max*np.ones_like(te[index_8]),ne[index_8]]), params)*(np.log(te[index_8])-np.log(te_max)) 

    ##region 9 
    #ne<ne_min, te>te_max
    index_9 = (ne<ne_min)*(te>te_max)
    for i in range(t_shape):
        #for j in range(ne_shape):
        result[index_9]+=params[i,0]*np.log(te_max)**i
    result[index_9] += d_eirene_fit_dte(np.vstack([te_max*np.ones_like(te[index_9]),ne_min*np.ones_like(ne[index_9])]), params)*(np.log(te[index_9])-np.log(te_max))    
    


    if (result>1).any():
        print('WARNING')
        print(ne,te)
    result = np.exp(result)/1e6
    return result


def saved_hydrogen_atomic_parameters(parameters):
    """Convert the solver's saved log-polynomial model to the atomic-parameter bundle."""
    rates = parameters["physics"].get("hydrogen_rates")
    if rates is None or np.asarray(rates["schema_version"]).item() != 1:
        return None

    scales = parameters["adimensionalization"]
    temperature_scale = scales["temperature_scale"]
    density_scale = scales["density_scale"]
    rate_scale = density_scale * scales["time_scale"]
    energy_rate_scale = (
        rate_scale * scales["charge_scale"] / scales["mass_scale"]
        * (scales["time_scale"] / scales["length_scale"]) ** 2
    )
    electron_fit = {
        "temperature_scale": temperature_scale,
        "density_scale": density_scale,
        "temperature_limits_adim": rates["electron_temperature_limits_adim"],
        "density_limits_adim": rates["density_limits_adim"],
        "temperature_floor_adim": np.asarray(rates["electron_temperature_fallback_adim"]).item(),
        "density_floor_adim": np.asarray(rates["density_fallback_adim"]).item(),
        "state_tolerance_adim": np.asarray(rates["state_tolerance_adim"]).item(),
    }
    atomic = {
        key: {**electron_fit, "alpha_adim": np.asarray(rates[name]).T, "rate_scale": scale}
        for key, name, scale in (
            ("iz", "ionization_coefficients_adim", rate_scale),
            ("rec", "recombination_coefficients_adim", rate_scale),
            ("Eiz", "ionization_energy_coefficients_adim", energy_rate_scale),
            ("Erec", "recombination_energy_coefficients_adim", energy_rate_scale),
        )
    }
    atomic["rec"]["recombination_energy_ev"] = np.asarray(rates["recombination_energy_ev"]).item()
    atomic["cx"] = {
        "alpha_adim": rates["charge_exchange_coefficients_adim"],
        "temperature_scale": temperature_scale,
        "temperature_limits_adim": rates["ion_temperature_limits_adim"],
        "temperature_floor_adim": np.asarray(rates["ion_temperature_floor_adim"]).item(),
        "rate_scale": rate_scale,
    }
    return atomic


def _saved_atomic_rate(temperature, params, density=None):
    temperature = np.asarray(temperature) / params["temperature_scale"]
    if density is None:
        temperature = np.maximum(temperature, params["temperature_floor_adim"])
    fit_temperature = np.clip(temperature, *params["temperature_limits_adim"])
    log_fit_temperature = np.log(fit_temperature)
    delta = np.log(temperature) - log_fit_temperature
    alpha = params["alpha_adim"]
    if density is None:
        log_rate = eirene_fit_1D_log(fit_temperature, alpha) + d_eirene_fit_1D_dte(fit_temperature, alpha) * delta
        if np.any(log_rate > 6.0 * np.log(10.0)):
            raise ValueError("Saved HDG charge-exchange fit exceeded its valid rate range.")
    else:
        log_fit_density = np.log(np.clip(np.asarray(density) / params["density_scale"], *params["density_limits_adim"]))
        log_fit_temperature, log_fit_density = np.broadcast_arrays(log_fit_temperature, log_fit_density)
        log_rate = np.polynomial.polynomial.polyval2d(log_fit_temperature, log_fit_density, alpha)
        derivative = np.polynomial.polynomial.polyder(alpha, axis=0)
        log_rate += np.polynomial.polynomial.polyval2d(log_fit_temperature, log_fit_density, derivative) * delta
    log_rate = np.where(log_rate >= -100.0, log_rate, -np.inf)
    return np.exp(log_rate) / (1e6 * params["rate_scale"])


def _saved_electron_rate_cons(solutions, params, Mref):
    solutions, shape = _flatten_solution_nodes(solutions)
    te, ne = _masked_te_ne_from_internal_energy(
        solutions, params["temperature_scale"], params["density_scale"], Mref, params["state_tolerance_adim"],
        te_fallback=params["temperature_floor_adim"] * params["temperature_scale"],
        ne_fallback=params["density_floor_adim"] * params["density_scale"],
    )
    return _reshape_node_values(_saved_atomic_rate(te, params, density=ne), shape)


def calculate_iz_rate(te,ne,iz_parameters):
    """
    calculates iz rate for given te,ne
    """
    if "alpha_adim" in iz_parameters:
        return _saved_atomic_rate(te, iz_parameters, density=ne)
    database = iz_parameters['database']
    
    if database == "AMJUEL 2.1.5JH":
        alpha = iz_parameters['alpha']
        te_min = iz_parameters['te_min']
        te_max = iz_parameters['te_max']
        ne_min = iz_parameters['ne_min']
        ne_max = iz_parameters['ne_max']
        return eirene_fit(np.vstack([te,ne]),alpha,te_min,te_max,ne_min,ne_max)
    elif database == "NRL":
        te_min = iz_parameters['te_min']
        return(compute_iz_rate_NRL(te,te_min))

def calculate_rec_rate(te,ne,parameters):
    """
    calculates rec rate for given te,ne
    """
    if "alpha_adim" in parameters:
        return _saved_atomic_rate(te, parameters, density=ne)
    database = parameters['database']
    
    if (database == "AMJUEL 2.1.8JH") or (database == "AMJUEL 2.1.8a"):
        alpha = parameters['alpha']
        te_min = parameters['te_min']
        te_max = parameters['te_max']
        ne_min = parameters['ne_min']
        ne_max = parameters['ne_max']
        return eirene_fit(np.vstack([te,ne]),alpha,te_min,te_max,ne_min,ne_max)
    elif database == "NRL":
        te_min = parameters['te_min']
        return(compute_rec_rate_NRL(te,te_min))

def calculate_rec_rate_cons(solutions,parameters,T0,n0,Mref,tol=1e-20):
    """
    calculates iz rate for given te,ne
    """
    if "alpha_adim" in parameters:
        return _saved_electron_rate_cons(solutions, parameters, Mref)
    database = parameters['database']
    
    solutions, shape = _flatten_solution_nodes(solutions)
    if (database == "AMJUEL 2.1.8JH") or (database == "AMJUEL 2.1.8a"):
        alpha = parameters['alpha']
        te_min = parameters['te_min']
        te_max = parameters['te_max']
        ne_min = parameters['ne_min']
        ne_max = parameters['ne_max']
        te, ne = _masked_te_ne_from_internal_energy(solutions, T0, n0, Mref, tol)
        res = eirene_fit(np.vstack([te,ne]),alpha,te_min,te_max,ne_min,ne_max)
        
    elif database == "NRL":
        te_min = parameters['te_min']
        te = _te_from_internal_energy(solutions, T0, Mref, 3)

        res = compute_rec_rate_NRL(te,te_min)
    return _reshape_node_values(res, shape)

def calculate_cx_rate(te,parameters):
    """
    calculates cx rate for given te,ne
    """
    if "alpha_adim" in parameters:
        return _saved_atomic_rate(te, parameters)
    database = parameters['database']
    
    if database == "OpenADAS expanded":
        alpha = parameters['alpha']
        te_min = parameters['te_min']
        te_max = parameters['te_max']
        return eirene_fit_1D(te,alpha,te_min,te_max)
    elif database == "Legacy":
        return compute_cx_rate_legacy(te)

def calculate_cx_rate_cons(solutions,parameters,T0,Mref,tol=1e-20):
    """
    calculates cx rate for given te,ne
    """
    if "alpha_adim" in parameters:
        solutions, shape = _flatten_solution_nodes(solutions)
        ti = _te_from_total_energy(solutions, T0, Mref)
        return _reshape_node_values(_saved_atomic_rate(ti, parameters), shape)
    database = parameters['database']
    alpha = parameters['alpha']
    te_min = parameters['te_min']
    te_max = parameters['te_max']
    solutions, shape = _flatten_solution_nodes(solutions)

    if database == "OpenADAS expanded":
        te = _te_from_total_energy(solutions, T0, Mref)
        te = np.maximum(te,1e-10)

        res= eirene_fit_1D(te,alpha,te_min,te_max)
        return _reshape_node_values(res, shape)

def calculate_iz_rate_cons(solutions,iz_parameters,T0,n0,Mref,tol=1e-20):
    """
    calculates iz rate for given te,ne
    """
    if "alpha_adim" in iz_parameters:
        return _saved_electron_rate_cons(solutions, iz_parameters, Mref)
    database = iz_parameters['database']
    alpha = iz_parameters['alpha']
    te_min = iz_parameters['te_min']
    te_max = iz_parameters['te_max']
    ne_min = iz_parameters['ne_min']
    ne_max = iz_parameters['ne_max']
    solutions, shape = _flatten_solution_nodes(solutions)
    if database == "AMJUEL 2.1.5JH":
        te, ne = _masked_te_ne_from_internal_energy(solutions, T0, n0, Mref, tol)
        res = eirene_fit(np.vstack([te,ne]),alpha,te_min,te_max,ne_min,ne_max)
    elif database == "NRL":
        te = _te_from_internal_energy(solutions, T0, Mref, 3)
        res = compute_iz_rate_NRL (te, te_min)
    return _reshape_node_values(res, shape)

def calculate_Eiz_rate_cons(solutions,Eiz_parameters,T0,n0,Mref,tol=1e-20):
    """
    calculates Eiz rate for given te,ne
    """
    if "alpha_adim" in Eiz_parameters:
        return _saved_electron_rate_cons(solutions, Eiz_parameters, Mref)
    database = Eiz_parameters['database']
    alpha = Eiz_parameters['alpha']
    te_min = Eiz_parameters['te_min']
    te_max = Eiz_parameters['te_max']
    ne_min = Eiz_parameters['ne_min']
    ne_max = Eiz_parameters['ne_max']
    solutions, shape = _flatten_solution_nodes(solutions)
    if database == "AMJUEL 2.1.5JH":
        te, ne = _masked_te_ne_from_internal_energy(solutions, T0, n0, Mref, tol)
        res = eirene_fit(np.vstack([te,ne]),alpha,te_min,te_max,ne_min,ne_max)
    elif database == "NRL":
        raise ValueError('NRL database not implemented for Eiz')
    return _reshape_node_values(res, shape)

def calculate_cooling_factor_cons(solutions,cooling_parameters,T0,Mref,kb,tol=1e-20):
    """
    calculates cooling factor for given conservative solutions
    """
    database = cooling_parameters['database']
    alpha = cooling_parameters['alpha']
    te_min = cooling_parameters['te_min']
    te_max = cooling_parameters['te_max']
    solutions, shape = _flatten_solution_nodes(solutions)
    
    if database == "ADAS":
        te = np.full_like(solutions[:, 0], 1e-10)
        good_idx = (solutions[:, 0] > tol) & (solutions[:, 3] > tol)
        te[good_idx] = _te_from_internal_energy(solutions[good_idx], T0, Mref, 3)

        res = eirene_fit_1D(te,alpha,te_min,te_max)
    elif database == "NRL":
        raise ValueError('NRL database not implemented for cooling factor')
    
    return _reshape_node_values(res, shape)#/kb

def calculate_impurity_cooling_factors_cons(
    solutions, coefficients_adim, Mref, tol=1e-20, *, temperature_limits=None, log_rate_limits=None
):
    """
    Calculate per-impurity adimensional cooling factors from saved coefficient columns.

    The optional limits reproduce the solver's extrapolation and rate guards.
    """
    coefficients_adim = np.asarray(coefficients_adim, dtype=float)
    if coefficients_adim.ndim != 2:
        raise ValueError("coefficients_adim must be a two-dimensional array")

    solutions, shape = _flatten_solution_nodes(solutions)
    te_adim = np.full_like(solutions[:, 0], 1e-10)
    good_idx = (solutions[:, 0] > tol) & (solutions[:, 3] > tol)
    te_adim[good_idx] = 2 / 3 / Mref * solutions[good_idx, 3] / solutions[good_idx, 0]
    te_adim = np.maximum(te_adim, tol)

    cooling_factors = np.zeros((solutions.shape[0], coefficients_adim.shape[1]))
    fit_temperature = te_adim if temperature_limits is None else np.clip(te_adim, *temperature_limits)
    for impurity_index, coefficients in enumerate(coefficients_adim.T):
        log_rate = eirene_fit_1D_log(fit_temperature, coefficients)
        if temperature_limits is not None:
            log_rate += d_eirene_fit_1D_dte(fit_temperature, coefficients) * (
                np.log(te_adim) - np.log(fit_temperature)
            )
        if log_rate_limits is not None:
            lower, upper = log_rate_limits
            if np.any(log_rate[good_idx] > upper):
                raise ValueError(f"Impurity cooling fit {impurity_index + 1} exceeded its valid rate range.")
            log_rate = np.where(good_idx & (log_rate >= lower), log_rate, -np.inf)
        cooling_factors[:, impurity_index] = np.exp(log_rate) / 1e6
    return _reshape_node_matrix(cooling_factors, shape)


def calculate_total_impurity_cooling_factor_cons(solutions, coefficients_adim, concentrations, Mref, tol=1e-20):
    """
    Calculate concentration-weighted total impurity cooling from saved coefficient columns.
    """
    cooling_factors = calculate_impurity_cooling_factors_cons(solutions, coefficients_adim, Mref, tol=tol)
    return np.sum(cooling_factors * np.asarray(concentrations, dtype=float), axis=-1)

def calculate_Erec_rate_cons(solutions,Erec_parameters,T0,n0,Mref,tol=1e-20):
    """
    calculates Erec rate for given te,ne
    """
    if "alpha_adim" in Erec_parameters:
        return _saved_electron_rate_cons(solutions, Erec_parameters, Mref)
    database = Erec_parameters['database']
    alpha = Erec_parameters['alpha']
    te_min = Erec_parameters['te_min']
    te_max = Erec_parameters['te_max']
    ne_min = Erec_parameters['ne_min']
    ne_max = Erec_parameters['ne_max']
    solutions, shape = _flatten_solution_nodes(solutions)
    if (database == "AMJUEL 2.1.8JH") or (database == "AMJUEL 2.1.8a"):
        te, ne = _masked_te_ne_from_internal_energy(solutions, T0, n0, Mref, tol)
        res = eirene_fit(np.vstack([te,ne]),alpha,te_min,te_max,ne_min,ne_max)
    elif database == "NRL":
        raise ValueError('NRL database not implemented for Erec')
    return _reshape_node_values(res, shape)

def calculate_iz_source(te,ne,nn,iz_parameters):
    """
    calculates ionization source for given plasma density, electron temperature and neutral density
    """

    sigma_iz = calculate_iz_rate(te,ne,iz_parameters)
    return ne*nn*sigma_iz


def calculate_iz_source_cons(solutions,iz_parameters,T0,n0,Mref,cons_idx):
    """
    calculates ionization source for given conservative solutions
    todo make indexing not hardcoded
    """
    sigma_iz = calculate_iz_rate_cons(solutions,iz_parameters,T0,n0,Mref)
    return _plasma_neutral_reaction_source(solutions, sigma_iz, n0, cons_idx)

def calculate_ion_gain_due_to_iz_cons(solutions,iz_parameters,T0,n0,Mref,R_E,kb,cons_idx):
    """
    calculates ion gains due to ionization for given conservative solutions
    """
    sigma_iz = calculate_iz_rate_cons(solutions,iz_parameters,T0,n0,Mref)
    ti = calculate_Ti_cons(solutions,T0,Mref,cons_idx)
    thermal_gain = 1.5 * kb * _plasma_neutral_reaction_source(solutions, sigma_iz, n0, cons_idx) * R_E * ti
    return thermal_gain + _neutral_parallel_energy_gain(solutions, sigma_iz, n0, kb * T0 / Mref, cons_idx)

def calculate_ion_sink_due_to_rec_cons(solutions,rec_parameters,T0,n0,Mref,E0):
    """
    calculates ion losses due to recombination for given conservative solutions
    """
    sigma_rec = calculate_rec_rate_cons(solutions,rec_parameters,T0,n0,Mref)
    return E0 * n0**2 * solutions[..., 0] * solutions[..., 2] * sigma_rec

def calculate_ion_sink_due_to_cx_cons(solutions,cx_parameters,T0,n0,Mref,u0,mi,cons_idx):
    """
    calculates ion losses due to charge exchange for given conservative solutions
    """
    sigma_cx = calculate_cx_rate_cons(solutions,cx_parameters,T0,Mref)
    u = calculate_u_cons(solutions,u0,cons_idx)
    ion_loss = 0.5 * mi * _plasma_neutral_reaction_source(solutions, sigma_cx, n0, cons_idx) * u**2
    return ion_loss - _neutral_parallel_energy_gain(solutions, sigma_cx, n0, mi * u0**2, cons_idx)

def calculate_ion_total_loss_cons(solutions,iz_parameters,rec_parameters,cx_parameters,T0,n0,Mref,R_E,kb,mi,E0,u0,cons_idx):
    """
    calculates total ion losses for given conservative solutions
    """
    ion_gain_iz = calculate_ion_gain_due_to_iz_cons(solutions,iz_parameters,T0,n0,Mref,R_E,kb,cons_idx)
    ion_sink_rec = calculate_ion_sink_due_to_rec_cons(solutions,rec_parameters,T0,n0,Mref,E0)
    ion_sink_cx = calculate_ion_sink_due_to_cx_cons(solutions,cx_parameters,T0,n0,Mref,u0,mi,cons_idx)

    res = ion_sink_cx+ion_sink_rec-ion_gain_iz
    return res

def calculate_electron_sink_due_to_iz_cons(solutions,Eiz_parameters,T0,n0,Mref,kb,cons_idx):
    """
    calculates electron losses due to ionization for given conservative solutions
    """
    sigma_Eiz = calculate_Eiz_rate_cons(solutions,Eiz_parameters,T0,n0,Mref)
    return kb * _plasma_neutral_reaction_source(solutions, sigma_Eiz, n0, cons_idx)

def calculate_electron_sink_due_to_cooling_factor_cons(solutions,cooling_parameters,impurity_concentration,T0,n0,Mref,kb):
    """
    calculates electron losses due to cooling factor for given conservative solutions
    """
    cooling_factor = calculate_cooling_factor_cons(solutions,cooling_parameters,T0,Mref,kb)
    return kb * n0**2 * solutions[..., 0] ** 2 * cooling_factor * impurity_concentration

def calculate_impurity_radiation_cons(solutions, cooling_factors, concentrations, source_scale):
    """
    Calculate per-impurity electron radiation sinks from per-impurity cooling factors.
    """
    return (
        source_scale
        * solutions[..., 0][..., None] ** 2
        * cooling_factors
        * np.asarray(concentrations, dtype=float)
    )


def calculate_total_impurity_radiation_cons(solutions, cooling_factors, concentrations, source_scale):
    """
    Calculate total electron radiation sink from per-impurity cooling factors.
    """
    return np.sum(calculate_impurity_radiation_cons(solutions, cooling_factors, concentrations, source_scale), axis=-1)

def calculate_electron_sink_due_to_rec_cons(solutions,Erec_parameters,T0,n0,Mref,kb,cons_idx):
    """
    calculates electron losses due to recombination for given conservative solutions
    """
    sigma_Erec = calculate_Erec_rate_cons(solutions,Erec_parameters,T0,n0,Mref)
    return kb * _electron_electron_reaction_source(solutions, sigma_Erec, n0, cons_idx)

def calculate_electron_gain_due_to_rec_cons(solutions,rec_parameters,T0,n0,Mref,kb,cons_idx):
    """
    calculates electron gains due to recombination for given conservative solutions
    """
    sigma_rec = calculate_rec_rate_cons(solutions,rec_parameters,T0,n0,Mref)
    return rec_parameters.get("recombination_energy_ev", 13.6) * kb * _electron_electron_reaction_source(
        solutions, sigma_rec, n0, cons_idx
    )

def calculate_electron_total_loss_cons(solutions,Eiz_parameters,Erec_parameters,rec_parameters,T0,n0,Mref,kb,cons_idx):
    """
    calculates total electron losses for given conservative solutions
    """
    electron_sink_iz = calculate_electron_sink_due_to_iz_cons(solutions,Eiz_parameters,T0,n0,Mref,kb,cons_idx)
    electron_sink_rec = calculate_electron_sink_due_to_rec_cons(solutions,Erec_parameters,T0,n0,Mref,kb,cons_idx)
    electron_gain_rec = calculate_electron_gain_due_to_rec_cons(solutions,rec_parameters,T0,n0,Mref,kb,cons_idx)

    res = electron_sink_iz+electron_sink_rec-electron_gain_rec
    return res

def calculate_total_loss_cons(solutions,iz_parameters,rec_parameters,cx_parameters,Eiz_parameters,Erec_parameters,T0,n0,Mref,R_E,kb,mi,E0,u0,cons_idx):
    """
    calculates total losses for given conservative solutions
    """
    ion_total_loss = calculate_ion_total_loss_cons(solutions,iz_parameters,rec_parameters,cx_parameters,T0,n0,Mref,R_E,kb,mi,E0,u0,cons_idx)
    electron_total_loss = calculate_electron_total_loss_cons(
        solutions,Eiz_parameters,Erec_parameters,rec_parameters,T0,n0,Mref,kb,cons_idx
    )

    res = ion_total_loss+electron_total_loss
    return res

def calculate_cx_source(te,ne,nn,cx_parameters):
    """
    calculates charge-exchange source for given plasma density, electron temperature and neutral density
    """

    sigma_cx = calculate_cx_rate(te,cx_parameters)
    return ne*nn*sigma_cx


def calculate_cx_source_cons(solutions,cx_parameters,T0,n0,Mref,cons_idx):
    """
    calculates charge-exchange source for given conservative solutions
    todo make indexing not hardcoded
    """
    sigma_cx = calculate_cx_rate_cons(solutions,cx_parameters,T0,Mref)
    return _plasma_neutral_reaction_source(solutions, sigma_cx, n0, cons_idx)
