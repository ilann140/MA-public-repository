"""
METHOD 1
The goal of this method is to model the orbital path of an asteroid around ONE celestial body (the Sun)
This code calculates said trajectory and plots it on a 2d plot.

"""



import matplotlib.pyplot as plt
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

#Asteroid parameters:
e = 0.191131
a = 137986417117 #Semi-major axis of Apophis
E0 = 1 #E_0 
T_ast = 323.6 * 24 * 3600  # Orbital period of Apophis in seconds

#Simulation parameters:
interval = 3600*24*10 #10 days
t_max = 3600*24*323.6 #Apophis' period
t = 0

#Other
points = []


def Me_func(E):
    #return E - e * np.sin(E)
    return (2 * np.pi/t_max) * t

# Eccentric anomaly update (iterative solution to Kepler's equation)
def E_func(E, M):
    return E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
     
def r_func(t):
    E = E_func(t)
    return a * (1 - e * np.cos(E))


def plot():
    x_coords = [point[0] for point in points]
    y_coords = [point[1] for point in points]

    # Plot the points connected by lines
    plt.plot(x_coords, y_coords, 'o-', color = "#803E2F")  # 'o-' means circles connected by lines
    
    # Plot a point at (0,0) - representing the Sun
    plt.scatter(0, 0, color='orange', s=200, label='Sun')
    
    plt.legend()
    plt.show(block=True)  # Keeps the plot window open (fixes bug on linux)


def main():
    global t
    E = E0  # Start with the initial eccentric anomaly
    print("running...")
    while t <= t_max:
        M = (2 * np.pi / T_ast) * t  # Mean anomaly at time t
        E = E_func(E, M)  # Update the eccentric anomaly
        r = a * (1 - e * np.cos(E))  # Radial distance from the Sun
        x = r * np.cos(E)
        y = r * np.sin(E)
        points.append((x, y))
        t += interval
    print(points)
    print("plotting...")
    plot()
    print("done.")


main()
