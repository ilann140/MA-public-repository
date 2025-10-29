"""
METHOD 2
With method 2, we will calculate the trajectory of the asteroid based on two celestial bodies (the Sun and the Earth). 

this code calculates the inputed body's trajectory, transforms the orbital coordinates into the ecliptic plane, and returns the points.

v3: this is NOT A STANDALONE FILE, it is intended to be imported as a module in another script.

"""

import numpy as np

#VARIABLES & CONSTANTS
#Constants:
G = 6.67430e-11  #Gravitational constant
M_sun = 1.988416e30 #Mass of the sun
mu_sun = G * M_sun



# Eccentric anomaly update (iterative solution to Kepler's equation)
def E_func(Me, e, theta_prev=None, E_prev=None,E0_method=2, error=1e-13, max_iterations=10000):
    # Note about notation: 
    # E_0 is the initial guess for E in the Newton-Raphson iteration, not to be confused with E0, which is the E at t=0
    # E_prev is the E from the previous time step. It will be used as the initial guess for the Newton-Raphson iteration of the current time step.
    # E_k is the most recent estimate of E within the Newton-Raphson iteration.
    # E_now is the newly updated estimate of E within the Newton-Raphson iteration. Mathematically, E_now = E_k+1.
    
    # OPTION A: use previous E for E_0
    if E0_method == 0:
        E_0 = E_prev

    # OPTION B: use formula based on previous theta for E_0
    if E0_method == 1:
        E_0 = 2 * np.arctan(np.sqrt((1 - e)/(1 + e)) * np.tan(theta_prev / 2))

    # OPTION C: use series expansion based formula. Reliable for e < ~0.6
    if E0_method == 2:
        E_0 = Me + e * np.sin(Me) + 0.5*e**2*np.sin(2*Me)

    # Option D: use Me as E_0
    if E0_method == 3:
        E_0 = Me

    # Option E: use pi as E_0. recommended for e >0.8
    if E0_method == 4:
        E_0 = np.pi
    
    if E0_method == 5:
        E_0 = E_prev + 0.8*np.pi

    E_0 = np.mod(E_0, 2*np.pi)
    
    E_k = E_0
    iterations = 0

    while True:
        # E_k is E_{n}
        # E_k1 is E_{n+1}
        E_k1 = E_k - ((E_k - e * np.sin(E_k)-Me) / (1 - e*np.cos(E_k)))
        iterations += 1
        #print(f"{abs(E_k1 - E_k):e}")
        if abs(E_k1 - E_k) < error:
            break
        if iterations >= max_iterations:
            print(f"Error: max iterations reached ({iterations}).")
            raise RecursionError("Max iterations reached in E_func")
        E_k = E_k1

    return E_k,E_0,iterations
    #return E_now


def E_func_tests(E_prev, Me, e, theta_prev): # not used for the calculations
    print("E0_method \tE0 (deg) \tE (deg) \tIterations")
    for E0_method in range(6):
        E_now,E_0,iterations = E_func(Me, e, theta_prev,E0_method=E0_method, E_prev=E_prev, error=1e-13, max_iterations=10000)
        print(f"{E0_method} \t\t{(np.mod(np.rad2deg(E_0), 360)):8.4f} \t{(np.mod(np.rad2deg(E_now), 360)):8.4f} \t{iterations}") 
    #exit()


def orbital_to_ecliptic(x_orb, y_orb, z_orb, i, Omega, omega):
    """
    Transform coordinates from orbital plane to ecliptic plane (Earth's reference)
    
    Parameters:
    x_orb, y_orb, z_orb: coordinates in orbital plane
    i: inclination (radians)
    Omega: longitude of ascending node (radians) 
    omega: argument of periapsis (radians)
    
    Returns: (x_ecl, y_ecl, z_ecl) in ecliptic coordinates
    """
    # Standard perifocal -> ecliptic (inertial) rotation.
    # Perifocal (orbital) coordinates are [x_orb, y_orb, z_orb] where z_orb==0.
    # Rotation sequence to go from perifocal to ecliptic:
    # 1) rotate by argument of periapsis (omega) about z
    # 2) rotate by inclination (i) about x
    # 3) rotate by longitude of ascending node (Omega) about z
    # Combined rotation matrix R = R_z(Omega) @ R_x(i) @ R_z(omega)

    cos_O = np.cos(Omega); sin_O = np.sin(Omega)
    cos_i = np.cos(i);     sin_i = np.sin(i)
    cos_w = np.cos(omega); sin_w = np.sin(omega)

    # Build combined rotation matrix elements explicitly
    R11 = cos_O * cos_w - sin_O * sin_w * cos_i
    R12 = -cos_O * sin_w - sin_O * cos_w * cos_i
    R13 = sin_O * sin_i

    R21 = sin_O * cos_w + cos_O * sin_w * cos_i
    R22 = -sin_O * sin_w + cos_O * cos_w * cos_i
    R23 = -cos_O * sin_i

    R31 = sin_w * sin_i
    R32 = cos_w * sin_i
    R33 = cos_i

    x_ecl = R11 * x_orb + R12 * y_orb + R13 * z_orb
    y_ecl = R21 * x_orb + R22 * y_orb + R23 * z_orb
    z_ecl = R31 * x_orb + R32 * y_orb + R33 * z_orb
    #Omega: Longitude of ascending node
    #omega: Argument of periapsis
    #dbprint(f"Transform to ecliptic called. i={np.rad2deg(i)} deg, Omega={np.rad2deg(Omega)} deg, omega={np.rad2deg(omega)} deg")
    #dbprint(f"Orbital coords:  x={x_orb}, y={y_orb}, z={z_orb}")
    #dbprint(f"Ecliptic coords: x={x_ecl}, y={y_ecl}, z={z_ecl}")
    #exit()
    return x_ecl, y_ecl, z_ecl
   

def calculate_points_kepler(*,t_0, t_max, t_delta, t_p, T, a, e, theta_0, omega, i=0, Omega=0):
    points = []

    theta_list = [theta_0]
    radii_list = []

    # TIMESTEP 0:
    t = t_0
    
    E_prev = 2 * np.arctan(np.sqrt((1 - e)/(1 + e)) * np.tan(theta_0 / 2))
    
    while t <= t_max:
        #point,E_now = intermediate(t, E, T, a, e, thetas_list, TP,radii_list, omega, i=0, Omega=0)
        Me = (2 * np.pi) / T * (t - t_p)

        E_now,E_0,iterations = E_func(Me, e, theta_list[-1], E_prev, E0_method=2)  # Update the eccentric anomaly
        
        r = a * (1 - e * np.cos(E_now))  # Radial distance from the Sun
        
        if t == t_0:
            theta = theta_list[0]  # Use the provided initial true anomaly
        else:
            theta = 2 * np.arctan(np.sqrt((1+e)/(1-e)) * np.tan(E_now/2))  # True anomaly
            theta_list.append(theta)

        radii_list.append(r)

        # Calculate position in orbital plane
        x_orb = r * np.cos(theta)
        y_orb = r * np.sin(theta)
        z_orb = 0  

        # Transform to ecliptic coordinates
        point = orbital_to_ecliptic(x_orb, y_orb, z_orb, i, Omega, omega)
        points.append([*point])    
        
        # t(n+1):
        t += t_delta
        E_prev = E_now
    return points, theta_list, radii_list


def print_theta_table(name1, theta_list_1, name2, theta_list_2, *, date_strings=None, factor=1):
    #raise NotImplementedError("This function is not implemented yet.")
    #print(len(theta_list_1), len(theta_list_2), len(date_strings), factor)
    #print(f"Theta table --- Interval: {theta_table_interval/3600} hours, or {theta_table_interval/(24*3600)} days.")
    if len(theta_list_1) != len(theta_list_2):
        print(f"Error: theta lists must have the same length. ({len(theta_list_1)} != {len(theta_list_2)})")
        return
    print(f"Printing theta table: {f"starting on {date_strings[0]} ; ending on {date_strings[-1]} ;" if date_strings else 'No value'} points given: {len(theta_list_1)} ; points to display: {len(theta_list_1) // factor} - factor: {factor}")
    print(f"i\tDate & Time\t\t{name1} Theta (deg)\t{name2} Theta (deg)")
    for i in range(0,len(theta_list_1),factor):
        print(f"{i//factor:>2}\t{date_strings[i] if date_strings else 'No value'}\t{(np.mod(np.rad2deg(theta_list_1[i]), 360)):8.4f}\t{(np.mod(np.rad2deg(theta_list_2[i]), 360)):8.4f}")


def print_radius_table(name1, radii_list_1, name2, radii_list_2, *, date_strings=None, factor=1):
    #raise NotImplementedError("This function is not implemented yet.")
    #factor = theta_table_interval // calc_interval
    #print(len(thetas_earth), len(thetas_ast), len(date_strings), factor)

    print(f"Printing radius table: {f"starting on {date_strings[0]} ; ending on {date_strings[-1]} ;" if date_strings else 'No value'} points given: {len(radii_list_1)} ; points to display: {len(radii_list_1) // factor} - factor: {factor}")
    print(f"1 AU = {149597870700:e} m")
    print(f"i\tDate & Time\t\t{name1} Radius (m)\t{name2} Radius (m)")
    for i in range(0,len(radii_list_1),factor):
        print(f"{i//factor:>2}\t{date_strings[i] if date_strings else 'No value'}\t{(radii_list_1[i]):e}\t{(radii_list_2[i]):e}")




if __name__ == "__main__":
    print("This is method2_v3.py, a module for calculating asteroid trajectories using Kepler's equations and transforming them into ecliptic coordinates.")
    print("It is not intended to be run as a standalone script.")
    # Example usage (uncomment and fill in parameters to test):
    print(calculate_points_kepler(t_0=0, t_max=5, t_delta=1, t_p=0, T=1, a=0, e=0, theta_0=0, omega=0))
    print("Done.")