import lightkurve as lk 
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from sigfig import round 

'''
Performs analyses on data collected by the Transiting Exoplanet Survey Satellite (TESS) on eclipsing binaries

Parabolic fitting on minima and maxima for each cycle of a given target
'''

# Defining functions for basic values
def time_value(lc_data):
    '''
    Converts time columns from light curve data 
    into decimal values for later calculations

    lc_data = flux vs. time light curve data
    '''
    time = np.array(lc_data['time'].value, dtype=float)
    return time

def epoch_value(epoch_data):
    '''
    Converts epoch from light curve data
    into a decimal value for later calculations
    '''
    epoch = epoch_data.value
    return epoch

def period_value(period_data):
    '''
    Converts period from light curve data
    into a decimal value for later calculations
    '''
    period = period_data.value
    return period

def acquire_sap_flux(lc_data):
    '''
    Obtains SAP flux values from original light curve data
    '''
    sap_flux = np.array(lc_data['flux'].value, dtype=float)
    return sap_flux

def acquire_binned_sap_flux(binned_lc_data):
    '''
    Obtains SAP flux values from original binned light curve data 
    '''
    binned_sap_flux = np.array(binned_lc_data['flux'].value, dtype=float)
    return binned_sap_flux

def calc_binned_sap_flux_median(binned_lc_data):
    '''
    Finds and prints the median value of binned SAP flux data
    '''
    binned_sap_flux = acquire_binned_sap_flux(binned_lc_data)
    median_binned_sap_flux = np.median(binned_sap_flux)

    print(f'Median flux value for binned phase-folded light curve: {median_binned_sap_flux} e^- s^-1')
    return median_binned_sap_flux

# Defining function for cycle acquisition
def parse_cycles(time, epoch, period, sap_flux, median_binned_sap_flux):
    '''
    Splits layered light curve data into individual cycles,
    outputs their number of data points and median flux with deviance 
    percentages from the binned median flux, and plots each cycle

    Outputting values help with determining valid cycle deviance thresholds for later analysis
    Plotting helps with visually determining invalid vs. valid cycles for later analysis

    Parameters:
    time: time data converted to decimal values
    epoch: epoch (start of data collection) converted to a decimal value
    period: orbital period converted to a decimal value
    sap_flux: SAP flux data converted to decimal values
    median_binned_sap_flux: median of binned SAP flux data converted to a decimal value

    Returns:
    Individual cycles found, each cycle's number of data points, 
    and each cycle's median flux value
    '''  
    # Calculating the number of cycles to be parsed through using the "unwrapped" phase
    unwrapped_phase = (time - epoch) / period
    cycles = np.ceil(unwrapped_phase).astype(int) # Rounding up to an integer

    unique_cycles = np.unique(cycles)
    
    # Defining dictionaries for storing cycles' data point counts and median fluxes
    cycle_pts = {}
    cycle_medians = {}

    for c_masked in unique_cycles:
        c = int(c_masked) # Forcing cycle numbers to be considered as integers
        
        cycle_pts[c] = 0 # Initializing as 0 points before parsing
        
        # Calculating start and end times for each cycle
        cycle_start = epoch + (c * period)
        cycle_end = cycle_start + period
        
        # Masking to isolate points belonging only to current cycle c and are within the overlapped data
        mask = (time >= cycle_start) & (time < cycle_end)

        # Checking that there are enough data points to plot (skips if otherwise)
        if np.sum(mask) > 10:
            cycle_time = time[mask]
            cycle_flux = sap_flux[mask]
            
            # Storing each cycle's number of data points while ignoring potential NaN values
            cycle_pts[c] = np.sum(mask)
                        
            # Storing each cycle's median flux value while ignoring potential NaN values
            cycle_medians[c] = np.nanmedian(sap_flux[mask]) 
            
            # Storing deviation of current cycle's median flux from binned median flux
            median_dev = (np.abs(cycle_medians[c] - median_binned_sap_flux) / median_binned_sap_flux)

            # Outputting each cycle's number of data points, median flux, and median flux deviance percentage
            print(f'\nFor Cycle {c}:')
            print(f'Number of data points: {cycle_pts[c]}')
            print(f'Median flux: {cycle_medians[c]} e^- s^-1')
            print(f'Deviation percentage from binned median flux: {median_dev * 100}%')

            # Plotting each cycle
            plt.figure(figsize=(8,4))
            plt.plot(cycle_time, cycle_flux, '.')
            plt.title(f'Flux vs. Time for Cycle {c}')
            plt.xlabel('Time [BTJD days]')
            plt.ylabel(r'Flux [$e^- s^{-1}$]')
            plt.grid(linestyle='--')
            plt.show()
            
        if cycle_pts[c] > 0:
            cycle_medians[c] = np.nanmedian(sap_flux[mask])
        else:
            cycle_medians[c] = np.nan

    return unique_cycles, cycle_pts, cycle_medians

# Defining function for testing and parabolic fitting
def parabolic_fitting(PDF_title, unique_cycles, cycle_pts, cycle_medians, median_binned_sap_flux, 
                      period, minimum_pts, flux_tolerance, epoch, time, 
                      sap_flux, fit_window_minima, fit_window_maxima):
    '''
    Tests each cycle based on number of data points and deviance from 
    the median binned flux value

    Cycles that pass both tests have their data converted from
    flux to magnitude and from time to normalized phase
    
    Valid cycles are then parabollically fitted and plotted (from phase = -0.25 to 1.25)

    Differences in minima and maxima, along with respective uncertainties, are calculated and plotted
    
    All values and plots are saved to corresponding CSV files and PDFs, respectively
    '''

    '''
    1.) Primary minimum = parabola around phase = 0.0
    2.) Primary maximum = parabola around phase = 0.25
    3.) Secondary minimum = parabola around phase = 0.5
    4.) Secondary maximum = parabola around phase = 0.75

    For a quadratic ax^2 + bx + c = 0, x = -b/2a and y = c - (b^2/4a)

    Change in minimum magnitude = Δm_min = m_min,II - m_min,I
    Change in maximum magnitude = Δm_max = m_max,II - m_max,I

    Parameters:
    PDF_title: name of the PDF that all fitted cycle plots will be stored on; title is also used for related CSV files
    unique_cycles: individual cycles found from parsing through data
    cycle_pts: array storing the number of data points for each cycle
    median_binned_sap_flux: median of binned SAP flux data converted to a decimal value
    period: orbital period converted to a decimal value
    exp_time: exposure time of given target; units must correspond to period units
    minimum_pts: chosen number of minimum data points that a cycle should at least have to be considered valid
    flux_tolerance: chosen deviance threshold (e.g. 0.05 = 5% deviance) that a cycle's median flux value cannot supersede to be considered valid
    epoch: epoch (start of data collection) converted to a decimal value
    time: time data converted to decimal values
    sap_flux: SAP flux data converted to decimal values
    fit_window_minima: leftmost side of the x-axis (phase) of the window in which the parabola will be fitted over the data
    fit_window_maxima: rightmost side of the x-axis (phase) of the window in which the parabola will be fitted over the data

    Returns: Calculates fitted phase and magnitude values with uncertainties at phases = 0.0, 0.25, 0.50, and 0.75; 
    and calculated differences in minima and maxima for each fitted cycle with uncertainties 
    '''
    # Initializing a PDF file where fitted plots will eventually be saved for this dataset
    pdf_filename = f'{PDF_title}.pdf'
    pdf_pages = PdfPages(pdf_filename)

    valid_cycles = []
    
    # Creating lists to store cycles' fit values and uncertainties at respective phases (0.0, 0.25, 0.5, and 0.75)
    fitted_cycles_00 = []
    vertex_phases_00, vertex_phases_sigma_00 = [], []
    vertex_magnitudes_00, vertex_magnitudes_sigma_00 = [], []
    
    fitted_cycles_25 = []
    vertex_phases_25, vertex_phases_sigma_25 = [], []
    vertex_magnitudes_25, vertex_magnitudes_sigma_25 = [], []
    
    fitted_cycles_50 = []
    vertex_phases_50, vertex_phases_sigma_50 = [], []
    vertex_magnitudes_50, vertex_magnitudes_sigma_50 = [], []
    
    fitted_cycles_75 = []
    vertex_phases_75, vertex_phases_sigma_75 = [], []
    vertex_magnitudes_75, vertex_magnitudes_sigma_75 = [], []

    for c in unique_cycles: # Starting with the zeroth cycle
        if c < 0:
            continue

        current_pts = cycle_pts.get(c, 0)
        current_median = cycle_medians.get(c, np.nan)

        if np.isnan(current_median): # Skipping cycles with no data
            continue

        # Printing cycle's number of data points and median flux deviance percentage
        print(f'\nCycle {c} number of data points: {current_pts} pts')
        print(f'Cycle {c} median flux deviation percentage: {np.abs(current_median - median_binned_sap_flux) / median_binned_sap_flux*100}%')

        data_pts_condition = current_pts >= minimum_pts
        
        # Deviation = |(current median flux - binned median flux) / binned median flux| <- *In decimal form
        median_flux_condition = ((np.abs(current_median - median_binned_sap_flux) / median_binned_sap_flux) <= flux_tolerance) 

        # Testing both conditions and fitting valid cycles accordingly
        if data_pts_condition & median_flux_condition:
            valid_cycles.append(c)
            
            strict_cycle_start = epoch + (c * period)
            strict_cycle_end = strict_cycle_start + period

            # Creating a mask on each cycle for later conversions
            plot_mask = (time >= strict_cycle_start) & (time < strict_cycle_end)
    
            # Converting valid cycles to magnitude vs. (normalized) phase
            if np.sum(plot_mask) > 10: # Checking for potential gaps in data (skips if they exist)
                cycle_time = time[plot_mask]
                cycle_flux = sap_flux[plot_mask]

                cycle_magnitude = -2.5 * np.log10(cycle_flux / 5500) 
                cycle_norm_phase = ((cycle_time - epoch) / period) - c

                # Defining the "filter" (mask) on the data based on the fit window established earlier)
                #fit_mask_00 = (continuous_phase >= -fit_window_minima) & (continuous_phase <= fit_window_minima)
                fit_mask_00 = (cycle_norm_phase <= fit_window_minima) | (cycle_norm_phase >= (1.0 - fit_window_minima))
                #continuous_phase = np.where(cycle_norm_phase > 0.5, cycle_norm_phase - 1.0, cycle_norm_phase)
                continuous_phase = np.where(cycle_norm_phase > 0.5, cycle_norm_phase - 1.0, cycle_norm_phase)
                # ^Ensures that the phase data "wraps" around, allowing a fit from -0.05 to 0.05 at phase = 0.0 to be made
                
                x_fit_00 = continuous_phase[fit_mask_00]
                y_fit_00 = cycle_magnitude[fit_mask_00]
    
                # Fitting accordingly for primary and secondary minima (at phase = 0.0 and 0.5) and maxima (as phase = 0.25 and 0.75)
    
                # PHASE = 0.0
                
                if len(x_fit_00) >= 5: # Working with at least five data points
                    coeffs, cov = np.polyfit(x_fit_00, y_fit_00, 2, cov=True)
                    A0, B0, C0 = coeffs[0], coeffs[1], coeffs[2]
    
                    v00_phase = -B0 / (2 * A0)
                    v00_magnitude = C0 - ((B0**2) / (4 * A0))

                    # Calculating model's predicted (y) values for fitted data 
                    y_predicted_00 = np.polyval(coeffs, x_fit_00)
                    
                    # Taking the standard deviations to obtain magnitude uncertainty
                    v00_magnitude_sigma = np.std(y_fit_00 - y_predicted_00)
    
                    # Calculating phase error using vertical (magnitude) error, number of data points (N), and steepness (governed by coeff. A)
                    # phase_sigma ~ magnitude_RMS_sigma / (sqrt(N) * |2A|)
                    N = len(x_fit_00)
                    v00_phase_sigma = v00_magnitude_sigma / (np.sqrt(N) * np.abs(2 * A0))
        
                    fitted_cycles_00.append(c)
                    vertex_phases_00.append(v00_phase)
                    vertex_phases_sigma_00.append(v00_phase_sigma)
                    vertex_magnitudes_00.append(v00_magnitude)
                    vertex_magnitudes_sigma_00.append(v00_magnitude_sigma)
                    
                # Repeating this structure for the rest of the phases:
        
                # PHASE = 0.25
                fit_mask_25 = (cycle_norm_phase >= (0.25 - fit_window_maxima)) & (cycle_norm_phase <= (0.25 + fit_window_maxima))
    
                x_fit_25 = cycle_norm_phase[fit_mask_25]
                y_fit_25 = cycle_magnitude[fit_mask_25]
                
                if len(x_fit_25) >= 5: 
                    coeffs, cov = np.polyfit(x_fit_25, y_fit_25, 2, cov=True)
                    A25, B25, C25 = coeffs[0], coeffs[1], coeffs[2]
    
                    v25_phase = -B25 / (2 * A25)
                    v25_magnitude = C25 - ((B25**2) / (4 * A25))
    
                    y_predicted_25 = np.polyval(coeffs, x_fit_25)
                    v25_magnitude_sigma = np.std(y_fit_25 - y_predicted_25)
                    
                    N = len(x_fit_25)
                    v25_phase_sigma = v25_magnitude_sigma / (np.sqrt(N) * np.abs(2 * A25))

                    fitted_cycles_25.append(c)
                    vertex_phases_25.append(v25_phase)
                    vertex_phases_sigma_25.append(v25_phase_sigma)
                    vertex_magnitudes_25.append(v25_magnitude)
                    vertex_magnitudes_sigma_25.append(v25_magnitude_sigma)
    
                # PHASE = 0.5
                fit_mask_50 = (cycle_norm_phase >= (0.50 - fit_window_minima)) & (cycle_norm_phase <= (0.50 + fit_window_minima))
    
                x_fit_50 = cycle_norm_phase[fit_mask_50]
                y_fit_50 = cycle_magnitude[fit_mask_50]
                
                if len(x_fit_50) >= 5: 
                    coeffs, cov = np.polyfit(x_fit_50, y_fit_50, 2, cov=True)
                    A50, B50, C50 = coeffs[0], coeffs[1], coeffs[2]
                    
                    v50_phase = -B50 / (2 * A50)
                    v50_magnitude = C50 - ((B50**2) / (4 * A50))
    
                    y_predicted_50 = np.polyval(coeffs, x_fit_50)
                    v50_magnitude_sigma = np.std(y_fit_50 - y_predicted_50)
                    
                    N = len(x_fit_50)
                    v50_phase_sigma = v50_magnitude_sigma / (np.sqrt(N) * np.abs(2 * A50))
    
                    fitted_cycles_50.append(c)
                    vertex_phases_50.append(v50_phase)
                    vertex_phases_sigma_50.append(v50_phase_sigma)
                    vertex_magnitudes_50.append(v50_magnitude)
                    vertex_magnitudes_sigma_50.append(v50_magnitude_sigma)
                
                # PHASE = 0.75
                fit_mask_75 = (cycle_norm_phase >= (0.75 - fit_window_maxima)) & (cycle_norm_phase <= (0.75 + fit_window_maxima))
    
                x_fit_75 = cycle_norm_phase[fit_mask_75]
                y_fit_75 = cycle_magnitude[fit_mask_75]
                
                if len(x_fit_75) >= 5: 
                    coeffs, cov = np.polyfit(x_fit_75, y_fit_75, 2, cov=True)
                    A75, B75, C75 = coeffs[0], coeffs[1], coeffs[2]
                    
                    v75_phase = -B75 / (2 * A75)
                    v75_magnitude = C75 - ((B75**2) / (4 * A75))
                    
                    y_predicted_75 = np.polyval(coeffs, x_fit_75)
                    v75_magnitude_sigma = np.std(y_fit_75 - y_predicted_75)
                    
                    N = len(x_fit_75)
                    v75_phase_sigma = v75_magnitude_sigma / (np.sqrt(N) * np.abs(2 * A75))
                    
                    fitted_cycles_75.append(c)
                    vertex_phases_75.append(v75_phase)
                    vertex_phases_sigma_75.append(v75_phase_sigma)
                    vertex_magnitudes_75.append(v75_magnitude)
                    vertex_magnitudes_sigma_75.append(v75_magnitude_sigma)
                    
                    # Outputting fit results (rounded and unrounded)
                    print(f'\nFor Cycle {c} (using significant figure conventions):') 
                    print(f'Primary Minimum Magnitude: {round(v00_magnitude, v00_magnitude_sigma, cutoff=9)} | Phase: {round(v00_phase, v00_phase_sigma, cutoff=9)}')
                    print(f'Primary Maximum Magnitude: {round(v25_magnitude, v25_magnitude_sigma, cutoff=9)} | Phase: {round(v25_phase, v25_phase_sigma, cutoff=9)}')
                    print(f'Secondary Minimum Magnitude: {round(v50_magnitude, v50_magnitude_sigma, cutoff=9)} | Phase: {round(v50_phase, v50_phase_sigma, cutoff=9)}')
                    print(f'Secondary Maximum Magnitude: {round(v75_magnitude, v75_magnitude_sigma, cutoff=9)} | Phase: {round(v75_phase, v75_phase_sigma, cutoff=9)}')
                    #^round(value, uncertainty, cutoff=up to how many decimal places) e.g. 99 is two numbers, so up to two decimal places

                    print(f'\nFor Cycle {c}:') 
                    print(f'Primary Minimum Magnitude: {v00_magnitude} ± {v00_magnitude_sigma} | Phase: {v00_phase} ± {v00_phase_sigma}')
                    print(f'Primary Maxima Magnitude: {v25_magnitude} ± {v25_magnitude_sigma} | Phase: {v25_phase} ± {v25_phase_sigma}')
                    print(f'Secondary Minimum Magnitude: {v50_magnitude} ± {v50_magnitude_sigma} | Phase: {v50_phase} ± {v50_phase_sigma}')
                    print(f'Secondary Maximum Magnitude: {v75_magnitude} ± {v75_magnitude_sigma} | Phase: {v75_phase} ± {v75_phase_sigma}')

                    # Plotting parabolic fits over data with slightly more (buffered) data on the ends
                    buffered_cycle_start = epoch + ((c - 0.25) * period)
                    buffered_cycle_end = epoch + ((c + 1.25) * period)
                
                    # Mask to isolate points belonging only to current cycle c and are within the overlapped data
                    buffered_mask = (time >= buffered_cycle_start) & (time < buffered_cycle_end)
                
                    buffered_cycle_time = time[buffered_mask]
                    buffered_cycle_flux = sap_flux[buffered_mask]
                
                    buffered_cycle_norm_phase = (buffered_cycle_time - (epoch + c * period)) / period
                    buffered_cycle_magnitude = -2.5 * np.log10(buffered_cycle_flux / 5500)

                    plt.figure(figsize=(10,5))
                    plt.plot(buffered_cycle_norm_phase, buffered_cycle_magnitude, '.', label='Data')
                    plt.xlim(-0.25, 1.25)
        
                    '''
                    Quadratic vertex form: f(x) = a(x - h) + k, where the vertex = (h, k)
                    x = model_phase_##
                    h = v##_phase
                    k = v##_magnitude
                    '''
                    
                    # PHASE = 0.0
                    
                    model_phase_00 = np.linspace(v00_phase - fit_window_minima, v00_phase + fit_window_minima, 100)
                    model_magnitude_00 = A0 * (model_phase_00 - v00_phase)**2 + v00_magnitude 
                    plt.plot(model_phase_00, model_magnitude_00, 'r-', lw=2.5, label = 'Fit around phase = 0.0')
                    
                    # Also plotting the interpolation point (fit vertex)
                    plt.plot(v00_phase, v00_magnitude, color = 'r', marker = 'o', markersize = 8, label = 'Interpolation point near phase = 0.0')
        
                    # PHASE = 0.25
                    model_phase_25 = np.linspace(v25_phase - fit_window_maxima, v25_phase + fit_window_maxima, 100)
                    model_magnitude_25 = A25 * (model_phase_25 - v25_phase)**2 + v25_magnitude
                    plt.plot(model_phase_25, model_magnitude_25, color = 'hotpink', linestyle = '-', lw=2.5, label = 'Fit around phase = 0.25')
                    plt.plot(v25_phase, v25_magnitude, color = 'hotpink', marker = 'o', markersize = 8, label = 'Interpolation point near phase = 0.25')
        
                    # PHASE = 0.50
                    model_phase_50 = np.linspace(v50_phase - fit_window_minima, v50_phase + fit_window_minima, 100)
                    model_magnitude_50 = A50 * (model_phase_50 - v50_phase)**2 + v50_magnitude
                    plt.plot(model_phase_50, model_magnitude_50, 'm-', lw=2.5, label = 'Fit around phase = 0.50')
                    plt.plot(v50_phase, v50_magnitude, color = 'm', marker = 'o', markersize = 8, label = 'Interpolation point near phase = 0.50')
        
                    # PHASE = 0.75
                    model_phase_75 = np.linspace(v75_phase - fit_window_maxima, v75_phase + fit_window_maxima, 100)
                    model_magnitude_75 = A75 * (model_phase_75 - v75_phase)**2 + v75_magnitude
                    plt.plot(model_phase_75, model_magnitude_75, color = 'brown', linestyle = '-', lw=2.5, label = 'Fit around phase = 0.75')
                    plt.plot(v75_phase, v75_magnitude, color = 'brown', marker = 'o', markersize = 8, label = 'Interpolation point near phase = 0.75')

                    plt.title(f'Apparent Magnitude vs. Phase with Fit for Cycle {c}')
                    plt.xlabel('Phase')
                    plt.ylabel('Apparent Magnitude')
                    plt.legend(bbox_to_anchor=(1.05, 1))
                    plt.grid(linestyle='--')
                    plt.gca().invert_yaxis()
                    plt.tight_layout()
                    pdf_pages.savefig() # Appending current cycle's fitted plot to a single PDF
                    plt.show()
                    plt.close() # Closing current plot to avoid potential memory issues, or "leaks"
                    

    # Closing PDF file once all plots have been appended to it
    pdf_pages.close()

    # Saving and exporting all values as a CSV file
    
    final_results = pd.DataFrame({'Cycle': fitted_cycles_00,
                                  'Pri m_min': vertex_magnitudes_00,
                                  'Pri m_min_err': vertex_magnitudes_sigma_00,
                                  'Pri p_min': vertex_phases_00,
                                  'Pri p_min_err': vertex_phases_sigma_00,
                                  'Pri m_max': vertex_magnitudes_25,
                                  'Pri m_max_err': vertex_magnitudes_sigma_25,
                                  'Pri p_max': vertex_phases_25,
                                  'Pri p_max_err': vertex_phases_sigma_25,
                                  'Sec m_min': vertex_magnitudes_50,
                                  'Sec m_min_err': vertex_magnitudes_sigma_50,
                                  'Sec p_min': vertex_phases_50,
                                  'Sec p_min_err': vertex_phases_sigma_50,
                                  'Sec m_max': vertex_magnitudes_75,
                                  'Sec m_max_err': vertex_magnitudes_sigma_75,
                                  'Sec p_max': vertex_phases_75,
                                  'Sec p_max_err': vertex_phases_sigma_75
                                 })
    
    final_results.to_csv(f'{PDF_title} - Fit Results.csv', index=False)
    
    # Turning lists into NumPy arrays for organizational/neatness purposes
    vertex_phases_00, vertex_phases_sigma_00, vertex_magnitudes_00, vertex_magnitudes_sigma_00, fitted_cycles_00 = np.array(vertex_phases_00), np.array(vertex_phases_sigma_00), np.array(vertex_magnitudes_00), np.array(vertex_magnitudes_sigma_00), np.array(fitted_cycles_00)
    vertex_phases_25, vertex_phases_sigma_25, vertex_magnitudes_25, vertex_magnitudes_sigma_25, fitted_cycles_25 = np.array(vertex_phases_25), np.array(vertex_phases_sigma_25), np.array(vertex_magnitudes_25), np.array(vertex_magnitudes_sigma_25), np.array(fitted_cycles_25)
    vertex_phases_50, vertex_phases_sigma_50, vertex_magnitudes_50, vertex_magnitudes_sigma_50, fitted_cycles_50 = np.array(vertex_phases_50), np.array(vertex_phases_sigma_50), np.array(vertex_magnitudes_50), np.array(vertex_magnitudes_sigma_50), np.array(fitted_cycles_50)
    vertex_phases_75, vertex_phases_sigma_75, vertex_magnitudes_75, vertex_magnitudes_sigma_75, fitted_cycles_75 = np.array(vertex_phases_75), np.array(vertex_phases_sigma_75), np.array(vertex_magnitudes_75), np.array(vertex_magnitudes_sigma_75), np.array(fitted_cycles_75)

    # Outputting the list of fitted cycles
    print(f'\nList of fitted cycles:\n{fitted_cycles_00}')

    print(f'\nWindow used for fitting minima = {fit_window_minima}')
    print(f'Window used for fitting maxima = {fit_window_maxima}')
    
    # Creating an array to store the differences in the minima and maxima
    dm_minima = []
    dm_maxima = []
    
    for cycle in range(len(fitted_cycles_00)):
        minima_diff = vertex_magnitudes_50[cycle] - vertex_magnitudes_00[cycle] # Secondary minimum magnitude - Primary minimum magnitude
        dm_minima.append(minima_diff)
        
        maxima_diff = vertex_magnitudes_75[cycle] - vertex_magnitudes_25[cycle] # Secondary maximum magnitude - Primary maximum magnitude
        dm_maxima.append(maxima_diff)

    # Creating an array to store the uncertainties in differences in the minima and maxima
    dm_minima_sigma = []
    dm_maxima_sigma = []
    
    for cycle in range(len(fitted_cycles_00)):
        # delta_m_sigma = √pri_magnitude_sigma^2 + sec_magnitude_sigma^2
        minima_diff_sigma = np.sqrt(vertex_magnitudes_sigma_00[cycle]**2 + vertex_magnitudes_sigma_50[cycle]**2) 
        dm_minima_sigma.append(minima_diff_sigma)
        
        maxima_diff_sigma = np.sqrt(vertex_magnitudes_sigma_25[cycle]**2 + vertex_magnitudes_sigma_75[cycle]**2) 
        dm_maxima_sigma.append(maxima_diff_sigma)
    
    # Saving and exporting differences in fit values to a CSV file
    dm_results = pd.DataFrame({'Cycle': fitted_cycles_00,
                                  'Delta m_min': dm_minima,
                                  'Delta m_min_err': dm_minima_sigma,
                                  'Delta m_max': dm_maxima,
                                  'Delta m_max_err': dm_maxima_sigma
                                 })
    
    dm_results.to_csv(f'{PDF_title} - Apparent Magnitude Difference Results.csv', index=False)
    
    # Plotting and labeling accordingly
    plt.figure(figsize=(9,4.5))
    plt.errorbar(final_results['Cycle'], dm_minima, yerr = dm_minima_sigma, fmt = '.', color = 'green', label = r'$\Delta m_{min}$')
    plt.errorbar(final_results['Cycle'], dm_maxima, yerr = dm_maxima_sigma, fmt = '.', color = 'purple', label = r'$\Delta m_{max}$')

    plt.title('Differences in Apparent Magntiude for Fitted Cycles')
    plt.xlabel('Cycle')
    plt.ylabel('Apparent Magnitude')
    plt.legend()
    plt.grid(linestyle='--')
    plt.gca().invert_yaxis()
    plt.savefig(f'{PDF_title} - Differences in Apparent Magntiude for Fitted Cycles Plot.png')
    plt.show() 

    return final_results, dm_results
