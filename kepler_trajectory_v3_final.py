"""
METHOD 2
With method 2, we will calculate the trajectory of the asteroid based on two celestial bodies (the Sun and the Earth). We will switch between individual pulls from each celestial body using the Sphere of Influence (SOI).

this code calculates the asteroid's trajectory, transforms the orbital coordinates into the ecliptic plane, and plots it in 3D along with the Earth's orbit.

v3: this version gives the same results, but both trajectories are iterated at the same time, allowing SOI transitions to be detected, and ultimately allowing other bodies to modify the asteroid's trajectory.

"""


import matplotlib.pyplot as plt
from matplotlib import animation
from mpl_toolkits.mplot3d import Axes3D
import matplotlib
matplotlib.use("TkAgg")
import numpy as np
import juliandate as jd

def dbprint(msg):
    debug = False
    if debug:
        print(msg)

#VARIABLES & CONSTANTS
#Constants:
G = 6.67430e-11  #Gravitational constant
M_sun = 1.988416e30 #Mass of the sun
mu = G * M_sun

#Earth parameters (Source: https://nssdc.gsfc.nasa.gov/planetary/factsheet/earthfact.html)
m_earth = 5.9722e24  #Mass of the Earth
a_earth = 149.598e9 
e_earth = 0.01671022 

T_earth = 365.256 * 24 * 3600  # Sidereal orbit period (days)

TP_earth = 2460680.061303796 * 24 * 3600  #Time of perihelion passage for Earth  Source: https://www.phpsciencelabs.com/nasa-jpl-horizons-perigees-and-apogees-calculators/NASA-JPL-Horizons-Earth-Perihelion-Aphelion-Calculator.php
theta_0_earth = np.deg2rad(357.5737) #true anomaly at t_0, source: JPL Horizons
omega_earth = np.deg2rad(102.937) #argument of periapsis of Earth

SOI =  a_earth * (m_earth/M_sun)**(2/5) #Sphere of Influence around the Earth
#with the above formula, SOI = 924 648 405.4199588


# Asteroid parameters:
simulation_name = "Apophis"

if simulation_name == "Apophis":
    e_ast = 0.191131
    a_ast = 137986417117 #Semi-major axis of Apophis
    
    T_ast = 323.6 * 24 * 3600  # Orbital period of Apophis in seconds
    
    #source for T0 and TP_ast: JPL Horizons (https://ssd.jpl.nasa.gov/horizons/app.html#/)
    TP_ast_theoretical = 2459101.0394224627 #Time of perihelion passage for Apophis 
    TP_ast = (jd.from_gregorian(2020, 9, 8, 12, 0, 0, 0) + 0.5394224627) * 24 * 3600
    dbprint(f"Theoretical TP_ast (JD): {TP_ast_theoretical}, Calculated TP_ast (JD): {TP_ast/86400}")
    # Additional orbital elements for 3D transformation
    i_ast = np.deg2rad(3.336751320066756)      # Inclination (source: JPL Horizons)
    Omega_ast = np.deg2rad(204.0389272089208) # Longitude of ascending node (JPL)
    omega_ast = np.deg2rad(126.6520518368553) # Argument of periapsis (JPL)

    theta_0_ast = np.deg2rad(150.2399) #source : jpl horizons
    #T_interesting = 2462384.4087868 #the famous close encounter on 13/4/2029


# Simulation parameters:
calc_interval = 3600*1
theta_table_interval = 3600*24*10 
sim_interval = 3600*24*1

if sim_interval % calc_interval != 0 or theta_table_interval % calc_interval != 0:
    print("Error: Simulation interval must be a multiple of calculation interval.")
    #exit()

t_0 = jd.from_gregorian(2029, 1, 1, 0, 0, 0, 0) * 24 * 3600
#print(f"t_0 (JD): {t_0/86400} days or {t_0} seconds")
t_span = 3600*24*365
t_max = t_0 + t_span
print(f"Time span: {t_max - t_0} seconds or {(t_max - t_0)/(24*3600)} days. \nStart date: {jd.to_gregorian(t_0/86400)}, In JD: {t_0/86400}")

error = 1e-13  # Convergence error for the Newton-Raphson method
max_iterations = 10000  # Max iterations for Newton-Raphson

distances = []  # To store distances for SOI detection




# Eccentric anomaly update (iterative solution to Kepler's equation)
def E_func(E_prev, Me, e, theta_prev,E0_method=1):
    # Note about notation: 
    # E_0 is the initial guess for E in the Newton-Raphson iteration, not to be confused with E0, which is the E at t=0
    # E_prev is the E from the previous time step. It will be used as the initial guess for the Newton-Raphson iteration of the current time step.
    # E_k is the most recent estimate of E within the Newton-Raphson iteration.
    # E_new is the newly updated estimate of E within the Newton-Raphson iteration. Mathematically, E_new = E_k+1.
    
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
    #dbprint(current_body)
    #dbprint(f"E_0 using theta: {round(np.rad2deg(E_0))} degrees, using E_prev: {round(np.rad2deg(E_prev))} degrees")

    E_k = E_0
    iterations = 0

    while True:
        E_new = E_k - ((E_k - e * np.sin(E_k)-Me) / (1 - e*np.cos(E_k)))
        iterations += 1
        #print(f"{abs(E_new - E_k):e}")
        if abs(E_new - E_k) < error:
            break
        if iterations >= max_iterations:
            print(f"Error: max iterations reached ({iterations}).")
            exit()
        if iterations > 1000:
            dbprint(f"date:{greg_date(t_global/86400)}\titeration {iterations}\tE0_method: {E0_method}\tE0 (deg): {np.rad2deg(E_0):.2f}\tE (deg): {np.rad2deg(E_new)%360:.2f}\tMe (deg): {np.rad2deg(Me)%360:.2f}\terr:{abs(E_new - E_k):e}")
        E_k = E_new
    #dbprint("final guess E (deg):", np.rad2deg(E_new))
    #dbprint(f"{iterations} iterations used for E calculation")
    
    return E_new,E_0,iterations
    #return E_new


def E_func_tests(E_prev, Me, e, theta_prev):
    print("E0_method \tE0 (deg) \tE (deg) \tIterations")
    for E0_method in range(6):
        E_new,E_0,iterations = E_func(E_prev, Me, e, theta_prev,E0_method=E0_method)
        print(f"{E0_method} \t\t{(np.mod(np.rad2deg(E_0), 360)):8.4f} \t{(np.mod(np.rad2deg(E_new), 360)):8.4f} \t{iterations}") 
    #exit()


def detect_SOI(earth_point, ast_point):
    x_earth, y_earth, z_earth = earth_point
    x_ast, y_ast, z_ast = ast_point
    distance = np.sqrt((x_earth - x_ast)**2 + (y_earth - y_ast)**2 + (z_earth - z_ast)**2)
    #dbprint(f"Distance between Earth and Asteroid: {distance} m. SOI is 924648405 m")
    distances.append(distance)
    return distance < SOI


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



    
def intermediate(t, E_prev,T,a,e, theta_list,t_p,radii_list, transform_to_ecliptic, i=0, Omega=0, omega=0):
    Me = (2 * np.pi) / T * (t - t_p)

    E_new,E_0,iterations = E_func(E_prev, Me, e, theta_list[-1])  # Update the eccentric anomaly
    
    if t == t_0+calc_interval*5 and False:# tests efficiency of newton-raphson using different E_0 values
        E_func_tests(E_prev, Me, e, theta_list[-1])

    r = a * (1 - e * np.cos(E_new))  # Radial distance from the Sun
    
    if t == t_0:
        theta = theta_list[0]  # Use the provided initial true anomaly
    else:
        theta = 2 * np.arctan(np.sqrt((1+e)/(1-e)) * np.tan(E_new/2))  # True anomaly
        #theta = np.arctan2(np.sqrt(1-e**2) * np.sin(E_new), np.cos(E_new) - e)
        #theta = E_new
        theta_list.append(theta)

    #print(f"t: {t}, Me: {np.rad2deg(Me)%360}, E_old: {np.rad2deg(E_old)}, E_new: {np.rad2deg(E_new)%360}, r: {r}, theta (deg): {np.mod(np.rad2deg(theta), 360)}")
    #exit()
    radii_list.append(r)


    # Calculate position in orbital plane
    x_orb = r * np.cos(theta)
    y_orb = r * np.sin(theta)
    z_orb = 0  


    if transform_to_ecliptic:
        # Transform to ecliptic coordinates
        x, y, z = orbital_to_ecliptic(x_orb, y_orb, z_orb, i, Omega, omega)
        #return (x, y, z),E_new
    else:
        x, y, z = x_orb, y_orb, z_orb
        #return (x_orb, y_orb, z_orb),E_new
        print("ERROR: no transformation to ecliptic was applied")
        pass
    #if t == t_0+calc_interval*5:
    #    dbprint(f"body: {current_body}, t = {t}, E_new = {E_new}, theta = {theta}, r1 = {r}, r2 = {a*(1-e**2)/(1+e*np.cos(theta))}, perifocal coords: ({x_orb}, {y_orb}, {z_orb}), ecliptic coords: ({x}, {y}, {z})")
    return (x, y, z), E_new


#                            ¦-------Earth---------------------------------------------------¦¦---------Asteroid----------------------------------------------------¦
def calculate_all_points(t_0, TP_earth, T_earth, a_earth, e_earth, theta_0_earth, omega_earth, TP_ast, T_ast, a_ast, e_ast, theta_0_ast, i_ast, Omega_ast, omega_ast): #this is v2
    global current_body
    global t_global

    ast_points = []
    earth_points = []

    date_strings = []#"2029/1/1, 0:0:0"]

    thetas_earth = [theta_0_earth]
    thetas_ast = [theta_0_ast]

    radii_earth = []#r_0_earth]
    radii_ast = []#r_0_ast]

    # TIMESTEP 0:
    t = t_0
    
    current_body = "earth"
    E_earth = 2 * np.arctan(np.sqrt((1 - e_earth)/(1 + e_earth)) * np.tan(theta_0_earth / 2))
    current_body = "asteroid"
    E_ast = 2 * np.arctan(np.sqrt((1 - e_ast)/(1 + e_ast)) * np.tan(theta_0_ast / 2))

    while t <= t_max:
        t_global = t
        current_body = "earth"
        earth_point,E_earth_new = intermediate(t, E_earth, T_earth, a_earth, e_earth, thetas_earth, TP_earth,radii_earth, transform_to_ecliptic=True, i=0, Omega=0, omega=omega_earth)
        current_body = "asteroid"
        ast_point,E_ast_new = intermediate(t, E_ast, T_ast, a_ast, e_ast, thetas_ast, TP_ast, radii_ast, transform_to_ecliptic=True, i=i_ast, Omega=Omega_ast, omega=omega_ast)

        E_earth = E_earth_new
        E_ast = E_ast_new

        #dbprint(f"points: \n Earth:{earth_point} \n \n Asteroid: {ast_point}")
        if detect_SOI(earth_point,ast_point):
            dbprint("SOI DETECTED!")

        else:
            pass

        date = greg_date(t/(24*3600))

        earth_points.append(earth_point)    
        ast_points.append(ast_point)

        date_strings.append(date)

        t += calc_interval
    return earth_points, ast_points, date_strings, thetas_earth, thetas_ast, radii_earth, radii_ast


def greg_date(J):
    Y, M, D, h, m, s, ms = day = jd.to_gregorian(J)
    #return f"{Y}/{M}/{D} {h}:{m}:{s}.{ms}"
    if ms > 500000:
        s += 1
    return f"{Y:04}/{M:02}/{D:02} {h:02}:{m:02}:{s:02}"



def print_points(earth_points, ast_points):
    print("Printing points...")

    print("\n Earth points:")
    #print(earth_points)
    for point in earth_points:
        print(point)

    print("\n Asteroid points:")
    #print(ast_points)
    for point in ast_points:
        print(point)

    print("Printing completed.")


#3d plot function
def plot(earth_points, ast_points):
    print("plotting...")
    sim_earth_points = []
    sim_ast_points = []
    factor = sim_interval // calc_interval
    for i in range(0,len(earth_points),factor):
        sim_earth_points.append(earth_points[i])
        sim_ast_points.append(ast_points[i])
        
    
    # Create 3D figure and axes
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Asteroid points
    ast_x_coords = [point[0] for point in sim_ast_points]
    ast_y_coords = [point[1] for point in sim_ast_points]
    ast_z_coords = [point[2] for point in sim_ast_points]

    ax.plot(ast_x_coords, ast_y_coords, ast_z_coords, 'o-', color="#803E2F", 
            linewidth=2, markersize=3, label='Apophis')
    
    # Earth points
    earth_x_coords = [point[0] for point in sim_earth_points]
    earth_y_coords = [point[1] for point in sim_earth_points]
    earth_z_coords = [point[2] for point in sim_earth_points]

    ax.plot(earth_x_coords, earth_y_coords, earth_z_coords, 'o-', color="#107DD6", 
            linewidth=2, markersize=3, label='Earth')
    
    # Sun at origin
    ax.scatter(0, 0, 0, color='orange', s=300, label='Sun')
    
    # Set labels and title
    ax.set_xlabel('X (meters)')
    ax.set_ylabel('Y (meters)')
    ax.set_zlabel('Z (meters)')
    ax.set_title(f'3D Orbital Trajectories: Earth and {simulation_name}')
    
    # Make axes equal (approximately)
    max_range = max(max(ast_x_coords + earth_x_coords), max(ast_y_coords + earth_y_coords))
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range/10, max_range/10])  # Z-axis smaller for better view
    
    ax.legend()
    print("plot completed.")
    plt.show(block=True)  # Keeps the plot window open (fixes bug on linux)


#ChatGPT-generated animated plot, to see close encounters better
def animated_plot(earth_points, ast_points, interval_ms=50, date_strings=None):
    sim_earth_points = []
    sim_ast_points = []
    sim_date_strings = []
    factor = sim_interval // calc_interval
    for i in range(0,len(earth_points),factor):
        sim_earth_points.append(earth_points[i])
        sim_ast_points.append(ast_points[i])
        sim_date_strings.append(date_strings[i])

    # Prepare data
    earth_x = [p[0] for p in sim_earth_points]
    earth_y = [p[1] for p in sim_earth_points]
    earth_z = [p[2] for p in sim_earth_points]
    ast_x = [p[0] for p in sim_ast_points]
    ast_y = [p[1] for p in sim_ast_points]
    ast_z = [p[2] for p in sim_ast_points]

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Init empty lines (markers show points)
    earth_line, = ax.plot([], [], [], 'o-', color="#107DD6", linewidth=2, markersize=3, label='Earth')
    ast_line,   = ax.plot([], [], [], 'o-', color="#803E2F", linewidth=2, markersize=3, label='Apophis')
    # Latest point markers (distinct color/size); no legend entry
    latest_earth_pt, = ax.plot([], [], [], linestyle='None', marker='o', color='#00C3FF', markersize=8, label='_nolegend_')
    latest_ast_pt,   = ax.plot([], [], [], linestyle='None', marker='o', color='#FFD166', markersize=8, label='_nolegend_')
    ax.scatter(0, 0, 0, color='orange', s=300, label='Sun')
    
    # Add date text display
    date_text = ax.text2D(0.02, 0.98, "", transform=ax.transAxes, fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Axes limits similar to plot()
    max_range = max(max(ast_x + earth_x), max(ast_y + earth_y))
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range/10, max_range/10])
    ax.set_xlabel('X (meters)')
    ax.set_ylabel('Y (meters)')
    ax.set_zlabel('Z (meters)')
    ax.set_title(f'3D Orbital Trajectories (animated): Earth and {simulation_name}')
    ax.legend()

    def init():
        earth_line.set_data([], [])
        earth_line.set_3d_properties([])
        ast_line.set_data([], [])
        ast_line.set_3d_properties([])
        latest_earth_pt.set_data([], [])
        latest_earth_pt.set_3d_properties([])
        latest_ast_pt.set_data([], [])
        latest_ast_pt.set_3d_properties([])
        date_text.set_text("")
        return earth_line, ast_line, latest_earth_pt, latest_ast_pt, date_text

    frames = min(len(earth_x), len(ast_x))

    def update(n):
        # n is 1-based (see frames below)
        earth_line.set_data(earth_x[:n], earth_y[:n])
        earth_line.set_3d_properties(earth_z[:n])
        ast_line.set_data(ast_x[:n], ast_y[:n])
        ast_line.set_3d_properties(ast_z[:n])

        i = n - 1
        latest_earth_pt.set_data([earth_x[i]], [earth_y[i]])
        latest_earth_pt.set_3d_properties([earth_z[i]])
        latest_ast_pt.set_data([ast_x[i]], [ast_y[i]])
        latest_ast_pt.set_3d_properties([ast_z[i]])
        
        # Update date display if date_strings provided
        if sim_date_strings and i < len(sim_date_strings):
            date_text.set_text(f"Date: {sim_date_strings[i]}")
        else:
            date_text.set_text(f"Frame: {n}")
            
        return earth_line, ast_line, latest_earth_pt, latest_ast_pt, date_text

    # Create animation and keep a persistent reference to avoid GC before rendering
    anim = animation.FuncAnimation(
        fig, update, init_func=init, frames=range(1, frames + 1),
        interval=interval_ms, blit=False, repeat=False
    )
    # Attach to figure to extend lifetime even if the local variable goes out of scope
    fig._anim = anim
    plt.show(block=True)
    return anim


def print_theta_table(thetas_earth, thetas_ast, date_strings):
    factor = theta_table_interval // calc_interval
    #print(len(thetas_earth), len(thetas_ast), len(date_strings), factor)
    print(f"Theta table --- Interval: {theta_table_interval/3600} hours, or {theta_table_interval/(24*3600)} days.")
    print("i\tDate & Time\t\tEarth Theta (deg)\tAsteroid Theta (deg)")
    for i in range(0,len(thetas_earth),factor):
        print(f"{i//factor:>2}\t{date_strings[i]}\t{(np.mod(np.rad2deg(thetas_earth[i]), 360)):8.4f}\t{(np.mod(np.rad2deg(thetas_ast[i]), 360)):8.4f}")


def print_radius_table(radii_earth, radii_ast, date_strings):
    factor = theta_table_interval // calc_interval
    #print(len(thetas_earth), len(thetas_ast), len(date_strings), factor)
    print(f"Radius table --- Interval: {theta_table_interval/3600} hours, or {theta_table_interval/(24*3600)} days. 1 AU = {149597870700:e} m")
    print("i\tDate & Time\t\tEarth Radius\tAsteroid Radius (m)")
    for i in range(0,len(radii_earth),factor):
        print(f"{i//factor:>2}\t{date_strings[i]}\t{(radii_earth[i]):e}\t{(radii_ast[i]):e}")



def main(): #to be clear, this is v2
    earth_points, ast_points, date_strings, thetas_earth, thetas_ast, radii_earth, radii_ast = calculate_all_points(t_0, TP_earth, T_earth, a_earth, e_earth, theta_0_earth, omega_earth, TP_ast, T_ast, a_ast, e_ast, theta_0_ast, i_ast, Omega_ast, omega_ast)

    print(f"closest distance: {min(distances)} m. SOI is {SOI} m, actual encounter distance is {31600*1000} m")
    print(f"IN SCIENTIFIC NOTATION: closest distance: {min(distances):e} m. SOI is {SOI:e} m, actual encounter distance is {(31600000+6371008.8):e} m")

    # RESULT OUTPUT OPTIONS: (comment/uncomment as desired)
    #   TABLES:
    #print_theta_table(thetas_earth, thetas_ast, date_strings)
    #print_radius_table(radii_earth, radii_ast, date_strings)

    #   DATA POINTS:
    #print_points(earth_points, ast_points)

    #   PLOTS:
    #plot(earth_points, ast_points)
    _anim = animated_plot(earth_points, ast_points, interval_ms=100, date_strings=date_strings)

print("------------------------------")
print("\nProgram has started.")

main()

print("\nProgram has ended.")