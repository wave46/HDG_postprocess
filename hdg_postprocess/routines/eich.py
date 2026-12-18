"""Eich main-lobe fits and fractional-window sensitivity, in OMP millimetres.

Use ``fit_parallel_eich(x, q, "auto")`` for the common -5 mm to 70%-of-peak
window. Set ``endpoint_fraction=.60`` to extend it to 60% of the peak.
Sensitivity trials use ±5 percentage points, not confidence intervals.
Fluxes are supplied in MW/m²; no solution loading or plotting is involved.
"""
import numpy as np
from scipy.optimize import least_squares as _least_squares
from scipy.special import log_ndtr as _log_ndtr
from scipy.signal import find_peaks as _find_peaks, savgol_filter as _savgol_filter


def eich_parallel_profile(x_mm, q0, lambda_q_mm, S_mm, shift_mm, background):
    """Eich exponential/Gaussian convolution; q in MW/m², lengths in mm."""
    distance = np.asarray(x_mm)-shift_mm
    a = S_mm/(2*lambda_q_mm)
    exponent = a*a-distance/lambda_q_mm+_log_ndtr(-np.sqrt(2)*(a-distance/S_mm))
    return q0*np.exp(np.clip(exponent,-745,700))+background


def fit_parallel_eich(x_mm, q_MW_m2, window_mm=(-5.,25.), *, endpoint_fraction=.70):
    """Fit uniformly in mapped distance, avoiding adaptive-sampling weights.

    With window_mm="auto", endpoint_fraction is the remaining fraction of the
    first peak (0.60 means a 40% decline); sensitivity uses ±5 percentage points.
    Numeric windows ignore endpoint_fraction and retain their explicit bounds.
    Include the peak and private-flux side to constrain the Gaussian spreading;
    a SOL-tail-only window cannot identify all five free parameters reliably.
    """
    if isinstance(window_mm, str):
        if window_mm != 'auto':
            raise ValueError("Use 'auto' or a numeric (xmin, xmax) window")
        return fit_parallel_eich_auto(x_mm, q_MW_m2, endpoint_fraction=endpoint_fraction)
    x = np.asarray(x_mm); q = np.asarray(q_MW_m2)
    valid = np.isfinite(x)&np.isfinite(q)&(x>=window_mm[0])&(x<=window_mm[1])
    x,q = x[valid],q[valid]
    order = np.argsort(x)
    x,indices = np.unique(x[order],return_index=True); q = q[order][indices]
    if len(x)<12 or x.min()>=0 or x.max()<=0 or q.max()<=0:
        raise ValueError('Eich fit needs ≥12 finite points and a window spanning x=0; include the first peak and its inner side.')
    grid = np.linspace(x.min(),x.max(),400)
    measured = np.interp(grid,x,q); scale = q.max()
    shift_low,shift_high = max(-10.,x.min()),min(10.,x.max())
    bounds = ([0.,.02,.02,shift_low,0.],[1000*scale,200.,200.,shift_high,scale])
    span = x.max()-x.min()
    initial = [2*scale, span/4, span/20, np.clip(0., shift_low+1e-9, shift_high-1e-9),
               max(0., min(measured[0], measured[-1], .05*scale))]
    best = _least_squares(
        lambda p: (eich_parallel_profile(grid, *p)-measured)/scale,
        initial, bounds=bounds, max_nfev=2000, xtol=1e-10, ftol=1e-10, gtol=1e-10)
    predicted = eich_parallel_profile(grid,*best.x)
    fraction = (best.x-np.asarray(bounds[0]))/(np.asarray(bounds[1])-bounds[0])
    variance = np.sum((measured-measured.mean())**2)
    result = dict(zip(('q0_MW_m2','lambda_q_mm','S_mm','shift_mm','background_MW_m2'),map(float,best.x)))
    result.update(
        R_squared=float(1-np.sum((predicted-measured)**2)/variance) if variance>0 else float('nan'),
        normalized_RMSE=float(np.sqrt(np.mean((predicted-measured)**2))/scale),
        fit_window_mm=[float(x.min()),float(x.max())],requested_window_mm=list(window_mm),
        samples=int(len(x)),optimizer_success=bool(best.success),
        shape_parameter_at_bound=bool(np.any(fraction[1:4]<1e-4) or np.any(fraction[1:4]>1-1e-4)),
        peak_at_window_edge=bool(np.argmax(measured) in (0,len(measured)-1)),
    )
    return result,grid,predicted


def fit_parallel_eich_auto(x_mm, q_MW_m2, *, endpoint_fraction=.70):
    """Fit the same main-lobe fraction in every independently processed profile.

    Left boundary -5 mm; right boundary the first falling endpoint_fraction of
    the first peak, before a resolved later upturn. The default is 0.70; use
    0.60 or 0.50 for a longer decay interval. Fractions must lie strictly between
    0.05 and 0.95 so both ±0.05 sensitivity trials remain between zero and one.
    Sensitivity never changes which fit is reported. No search for a later
    stable group and no smoothing across puff/density. Landmarks alone use a
    smoothed profile; each fit uses the saved native samples.
    """
    if not np.isfinite(endpoint_fraction) or not .05 < endpoint_fraction < .95:
        raise ValueError("endpoint_fraction must be between 0.05 and 0.95 (exclusive)")
    endpoint_fraction = float(endpoint_fraction)
    fractions = (round(endpoint_fraction+.05, 12), endpoint_fraction,
                 round(endpoint_fraction-.05, 12))
    sensitivity_label = f'{100*fractions[-1]:g}–{100*fractions[0]:g}%'
    x, q = np.asarray(x_mm), np.asarray(q_MW_m2)
    valid = np.isfinite(x) & np.isfinite(q)
    order = np.argsort(x[valid])
    x, ids = np.unique(x[valid][order], return_index=True)
    q = q[valid][order][ids]
    empty = dict.fromkeys(('q0_MW_m2', 'lambda_q_mm', 'S_mm', 'shift_mm', 'background_MW_m2',
                           'R_squared', 'normalized_RMSE'), float('nan'))
    empty.update(auto=True, method='peak_fraction', status='no resolved first SOL peak',
                 endpoint_fraction=endpoint_fraction, trials=[], sensitivity_complete=False,
                 window_status='not evaluated', lambda_range_mm=[], S_range_mm=[],
                 requested_window_mm=[-5., float('nan')], fit_window_mm=[-5., float('nan')],
                 optimizer_success=False, shape_parameter_at_bound=False,
                 peak_at_window_edge=False, samples=0)
    if len(x) < 12 or x.min() >= 0 or x.max() <= 0 or q.max() <= 0:
        return empty, np.array([]), np.array([])
    grid = np.arange(max(-5., x.min()), x.max(), .05)
    if len(grid) < 31:
        return empty, np.array([]), np.array([])
    smooth = _savgol_filter(np.interp(grid, x, q), 31, 3)
    peaks, _ = _find_peaks(smooth, height=.5*smooth.max(), prominence=.1*smooth.max())
    peaks = peaks[grid[peaks] >= 0]
    if not len(peaks):
        return empty, np.array([]), np.array([])
    peak_id = peaks[0]
    peak, peak_flux = float(grid[peak_id]), float(smooth[peak_id])
    minima, _ = _find_peaks(-smooth, prominence=.02*smooth.max())
    later = minima[grid[minima] > peak+1.]
    upturn = float(grid[later[0]]) if len(later) else float('nan')
    cap = upturn if np.isfinite(upturn) else float(x.max())
    trials = []
    for fraction in fractions:
        # Always the first falling crossing; a later shoulder cannot supply it.
        crossed = np.flatnonzero((grid > peak) & (grid < cap) & (smooth <= fraction*peak_flux))
        trial = dict(fraction=fraction, end_mm=float('nan'), eligible=False)
        if not len(crossed):
            trial['error'] = f'{fraction:.0%} crossing not reached before upturn / profile end'
        else:
            i = crossed[0]
            end = grid[i-1]+(fraction*peak_flux-smooth[i-1])*(grid[i]-grid[i-1])/(smooth[i]-smooth[i-1])
            trial['end_mm'] = float(end)
            try:
                fit, _, _ = fit_parallel_eich(x, q, (-5., float(end)))
                eligible = (fit['optimizer_success'] and not fit['shape_parameter_at_bound']
                            and not fit['peak_at_window_edge'] and fit['normalized_RMSE'] <= .02)
                trial.update(fit, eligible=bool(eligible))
                if not eligible:
                    trial['error'] = 'check RMS / bounds / peak / optimizer'
            except ValueError as exc:
                trial['error'] = str(exc)
        trials.append(trial)
    metadata = dict(auto=True, method='peak_fraction', endpoint_fraction=endpoint_fraction,
                    peak_mm=peak, peak_flux_MW_m2=peak_flux, upturn_mm=upturn, trials=trials)
    selected = trials[1].copy()
    if not selected['eligible']:
        empty.update(metadata, status=selected['error'])
        return empty, np.array([]), np.array([])
    usable = [trial for trial in trials if trial['eligible']]
    complete = len(usable) == 3 and len({trial['samples'] for trial in usable}) == 3
    ranges = {key: [min(trial[key] for trial in usable), max(trial[key] for trial in usable)]
              for key in ('lambda_q_mm', 'S_mm')}
    sensitive = any((bounds[1]-bounds[0])/selected[key] > .10 for key, bounds in ranges.items())
    flags = (['window-sensitive'] if sensitive else [])
    if not complete:
        flags.append(f'incomplete {sensitivity_label} sensitivity')
    selected.update(metadata, status='ok', sensitivity_complete=complete,
                    window_status='; '.join(flags) if flags else 'stable',
                    lambda_range_mm=ranges['lambda_q_mm'], S_range_mm=ranges['S_mm'])
    grid = np.linspace(*selected['fit_window_mm'], 400)
    params = [selected[key] for key in ('q0_MW_m2', 'lambda_q_mm', 'S_mm', 'shift_mm', 'background_MW_m2')]
    return selected, grid, eich_parallel_profile(grid, *params)
