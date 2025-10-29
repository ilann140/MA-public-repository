"""
METHOD 2
With method 2, we will calculate the trajectory of the asteroid based on two celestial bodies (the Sun and the Earth). We will switch between individual pulls from each celestial body using the Sphere of Influence (SOI).

this code calculates the asteroid's trajectory, transforms the orbital coordinates into the ecliptic plane, and plots it in 3D along with the Earth's orbit.

v1: this called the same function separately for the Earth and the Asteroid, which isn't adapted to detecting an entrance into the SOI
v2: this version gives the same results, but both trajectories are iterated at the same time, allowing SOI transitions to be detected, and ultimately allowing other bodies to modify the asteroid's trajectory.

this is the last file in which the v1 implementation is present. I will be using v2 going forward.
"""


import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import platform
os = platform.system()
if os == 'Linux': #TkAgg doesn't work on my machine, so this should only run it for you.
    plt.use('TkAgg')  # Use TkAgg backend, else it doesn't work on my machine. 
import numpy as np

#VARIABLES & CONSTANTS
#Constants:
G = 6.67430e-11  #Gravitational constant
M_sun = 1.988416e30 #Mass of the sun
mu = G * M_sun

#Earth parameters (Source: https://nssdc.gsfc.nasa.gov/planetary/factsheet/earthfact.html)
m_earth = 5.9722e24  #Mass of the Earth
a_earth = 149.598e9 
e_earth = 0.01671022 
E0_earth = 0 #Initial eccentric anomaly for Earth
T_earth = 365.256 * 24 * 3600  # Sidereal orbit period (days)

SOI =  a_earth * (m_earth/M_sun)**(2/5) #Sphere of Influence around the Earth
#with this formula, SOI = 924648405.4199588
SOI = 22631801399 #this is a fake SOI to test my function

#Asteroid parameters:
simulation_name = "Apophis"

if simulation_name == "Apophis":
    e_ast = 0.191131
    a_ast = 137986417117 #Semi-major axis of Apophis
    E0_ast = 1 #E_0
    T_ast = 323.6 * 24 * 3600  # Orbital period of Apophis in seconds
    
    # Additional orbital elements for 3D transformation
    i_ast = np.radians(3.331)      # Inclination (degrees → radians)
    Omega_ast = np.radians(204.446) # Longitude of ascending node
    omega_ast = np.radians(126.393) # Argument of periapsis


#Simulation parameters:
#interval = 3600*24*10 #10 days
interval = 3600*24 #1 day
t_max = 3600*24*323.6 #Apophis' period

#t = 0 #uncomment if using v1 (global t). comment if using v2 (local t)

distances = []  # To store distances for SOI detection


def Me_func(T,t):
    #return E - e * np.sin(E)
    return (2 * np.pi/T) * t


# Eccentric anomaly update (iterative solution to Kepler's equation)
def E_func(E, Me, e):
    return E - (E - e * np.sin(E) - Me) / (1 - e * np.cos(E))
     

def r_func(t,a,e):
    E = E_func(E, e)
    return a * (1 - e * np.cos(E))


def detect_SOI(earth_point, ast_point):
    x_earth, y_earth, z_earth = earth_point
    x_ast, y_ast, z_ast = ast_point
    distance = np.sqrt((x_earth - x_ast)**2 + (y_earth - y_ast)**2 + (z_earth - z_ast)**2)
    #print(f"Distance between Earth and Asteroid: {distance} m. SOI is 924648405 m")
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
    # Rotation matrices
    cos_Omega, sin_Omega = np.cos(Omega), np.sin(Omega)
    cos_i, sin_i = np.cos(i), np.sin(i)
    cos_omega, sin_omega = np.cos(omega), np.sin(omega)
    
    # Combined rotation matrix (from orbital to ecliptic)
    P11 = cos_Omega * cos_omega - sin_Omega * sin_omega * cos_i
    P12 = -cos_Omega * sin_omega - sin_Omega * cos_omega * cos_i
    P13 = sin_Omega * sin_i
    
    P21 = sin_Omega * cos_omega + cos_Omega * sin_omega * cos_i
    P22 = -sin_Omega * sin_omega + cos_Omega * cos_omega * cos_i
    P23 = -cos_Omega * sin_i
    
    P31 = sin_omega * sin_i
    P32 = cos_omega * sin_i
    P33 = cos_i
    
    # Apply transformation
    x_ecl = P11 * x_orb + P12 * y_orb + P13 * z_orb
    y_ecl = P21 * x_orb + P22 * y_orb + P23 * z_orb
    z_ecl = P31 * x_orb + P32 * y_orb + P33 * z_orb
    
    return x_ecl, y_ecl, z_ecl



#OLD
def calculate_points(E0,T,a,e, transform_to_ecliptic=False, i=0, Omega=0, omega=0):
    t = 0
    E = E0
    points = []
    while t <= t_max:
        Me = Me_func(T,t) # Mean anomaly at time t
        E = E_func(E, Me, e)  # Update the eccentric anomaly
        r = a * (1 - e * np.cos(E))  # Radial distance from the Sun
        
        # Calculate position in orbital plane
        x_orb = r * np.cos(E)
        y_orb = r * np.sin(E)
        z_orb = 0  # Assume orbital plane for now
        
        if transform_to_ecliptic:
            # Transform to ecliptic coordinates
            x, y, z = orbital_to_ecliptic(x_orb, y_orb, z_orb, i, Omega, omega)
            points.append((x, y, z))
        else:
            # Keep in orbital plane (Earth - add z=0 for 3D compatibility)
            points.append((x_orb, y_orb, 0))

        t += interval
        #print(points)
        #exit()
    return points

    
def intermediate(t, E_old,T,a,e, transform_to_ecliptic, i=0, Omega=0, omega=0):
    Me = Me_func(T,t) # Mean anomaly at time t
    E_new = E_func(E_old, Me, e)  # Update the eccentric anomaly
    r = a * (1 - e * np.cos(E_new))  # Radial distance from the Sun
        
    # Calculate position in orbital plane
    x_orb = r * np.cos(E_new)
    y_orb = r * np.sin(E_new)
    z_orb = 0  # Assume orbital plane for now

    if transform_to_ecliptic:
        # Transform to ecliptic coordinates
        x, y, z = orbital_to_ecliptic(x_orb, y_orb, z_orb, i, Omega, omega)
        return (x, y, z),E_new
    else:
        # Keep in orbital plane (Earth - add z=0 for 3D compatibility)
        return (x_orb, y_orb, z_orb),E_new

#                        ¦-------Earth----------------------¦¦---------Asteroid--------------------------------------¦
def calculate_all_points(E0_earth, T_earth, a_earth, e_earth, E0_ast, T_ast, a_ast, e_ast, i_ast, Omega_ast, omega_ast):
    t = 0
    E_earth = E0_earth
    E_ast = E0_ast
    ast_points = []
    earth_points = []
    while t <= t_max:
        earth_point,E_earth_new = intermediate(t, E_earth, T_earth, a_earth, e_earth, transform_to_ecliptic=False)
        ast_point,E_ast_new = intermediate(t, E_ast, T_ast, a_ast, e_ast, transform_to_ecliptic=True, i=i_ast, Omega=Omega_ast, omega=omega_ast)  
        
        E_earth = E_earth_new
        E_ast = E_ast_new

        if detect_SOI(earth_point,ast_point):
            print("SOI DETECTED!")
            #exit()

        else:
            pass

        #print(f"t: {t}, Earth point: {earth_point}, Asteroid point: {ast_point}, SOI: {detect_SOI(earth_point, ast_point)}")

        earth_points.append(earth_point)    
        ast_points.append(ast_point)

        t += interval
        #print(points)
        #exit()
    return earth_points, ast_points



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


#old 2d plot function
""" 
def plot(earth_points, ast_points):
    print("plotting...")
    #Asteroid:
    ast_x_coords = [point[0] for point in ast_points]
    ast_y_coords = [point[1] for point in ast_points]

    plt.plot(ast_x_coords, ast_y_coords, 'o-', color="#803E2F")  # 'o-' means circles connected by lines
    
    #Earth:
    earth_x_coords = [point[0] for point in earth_points]
    earth_y_coords = [point[1] for point in earth_points]

    plt.plot(earth_x_coords, earth_y_coords, 'o-', color="#107DD6")

    #Sun
    plt.scatter(0, 0, color='orange', s=200, label='Sun') # Plot a point at (0,0) - representing the Sun
    
    plt.legend()
    print("plot completed.")
    plt.show(block=True)  # Keeps the plot window open (fixes bug on linux)
"""

#3d plot function
def plot(earth_points, ast_points):
    print("plotting...")
    
    # Create 3D figure and axes
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Asteroid points
    ast_x_coords = [point[0] for point in ast_points]
    ast_y_coords = [point[1] for point in ast_points]
    ast_z_coords = [point[2] for point in ast_points]
    
    ax.plot(ast_x_coords, ast_y_coords, ast_z_coords, 'o-', color="#803E2F", 
            linewidth=2, markersize=3, label='Apophis')
    
    # Earth points
    earth_x_coords = [point[0] for point in earth_points]
    earth_y_coords = [point[1] for point in earth_points]
    earth_z_coords = [point[2] for point in earth_points]
    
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



def main_v1():
    print("running...")
    # Earth in ecliptic plane (reference)
    earth_points = calculate_points(E0_earth, T_earth, a_earth, e_earth, transform_to_ecliptic=False)
    print("Earth points calculated.")
    
    # Asteroid transformed to ecliptic plane
    ast_points = calculate_points(E0_ast, T_ast, a_ast, e_ast, transform_to_ecliptic=True, i=i_ast, Omega=Omega_ast, omega=omega_ast)
    print("Asteroid points calculated and transformed to ecliptic coordinates.")
    
    print_points(earth_points, ast_points)
    plot(earth_points, ast_points)
    


def main_v2():
    earth_points, ast_points = calculate_all_points(E0_earth, T_earth, a_earth, e_earth, E0_ast, T_ast, a_ast, e_ast, i_ast, Omega_ast, omega_ast)

    print(f"closest distance: {min(distances)} m. SOI is 924648405 m")
    #print_points(earth_points, ast_points)
    plot(earth_points, ast_points)


print("------------------------------")
print("\n Program has started.")

main_v1()
#main_v2()