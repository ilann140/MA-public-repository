"""
METHOD 3
With method 3, we will calculate the trajectory of the asteroid based on an n-Body simulation.

v1: this version DOES calculate with multiple large bodies

tips:
- This uses the JPL Horizons API to get ephemerides for the planets/moon,
    as well as the initial r0 and v0 (of the asteroid), which requires the “astroquery” package.
- The the ephemerides are saved to a .h5 file using the "h5py" package.
    - this way, you can load a simulation from the file (instead of fetching with the API) by setting the variable “fetch” to False. (Assuming there’s a file corresponding to the right simulation name)
- otherwise the other packages are the same as the last code
- regarding the input date & times, if you want to create your own custom start, end, and interval date & times, 
    I tried to make the code as readable & understandable as possible. This also goes for the rest of the code; 
    I tried to put in comments to explain functions & lines, but if you don’t understand please don’t hesitate to ask me
- Depending on which code interpreter app you use, I would suggest researching some useful keyword shortcuts. 
    E.g. I found out recently that on VS code (with Windows), the f12 key while clicking on any reference of a variable or function will lead me to where it’s defined… that might help you find your way around. 
    - If your app doesn’t allow you to collapse/hide functions, I really feel bad given the length of this code…

"""
# save and load ephemerides to/from file:
import h5py
# fetching data: (Set 'fetch=False' in main() to just load from file)
from astroquery.jplhorizons import Horizons
from astroquery.jplsbdb import SBDB
# math stuff:
from juliandate import to_gregorian, from_gregorian
import numpy as np
# plotting stuff:
import matplotlib.pyplot as plt
from matplotlib import animation
from mpl_toolkits.mplot3d import Axes3D
import matplotlib
#from datetime import datetime, timezone, timedelta
matplotlib.use("TkAgg")
import sys

# DATA FETCHING & STORAGE functions
def fetch_constants(name):
    planetary_constants = {
    "Sun": {"GM": 1.32712440018e20, "mass": 1.98847e30, "radius": 6.957e8},
    "Mercury": {"GM": 2.2032e13, "mass": 3.3011e23, "radius": 2.4397e6},
    "Venus": {"GM": 3.24859e14, "mass": 4.8675e24, "radius": 6.0518e6},
    "Earth": {"GM": 3.986004418e14, "mass": 5.97237e24, "radius": 6.371e6},
    "Moon": {"GM": 4.902801e12, "mass": 7.3477e22, "radius": 1.7371e6},
    "Mars": {"GM": 4.282837e13, "mass": 6.4171e23, "radius": 3.3895e6},
    "Jupiter": {"GM": 1.26686534e17, "mass": 1.898187e27,  "radius": 6.9911e7},
    "Saturn": {"GM": 3.7931187e16,"mass": 5.6834e26,"radius": 5.8232e7},
    "Uranus": {"GM": 5.793939e15,"mass": 8.6810e25,"radius": 2.5362e7},
    "Neptune": {"GM": 6.836529e15,"mass": 1.02413e26,"radius": 2.4622e7}
    }

    if name in planetary_constants:
        return planetary_constants[name]
    else:
        raise ValueError(f"Constants for {name} not found in hardcoded list.")


def generate_epochs(epochs):
    """
    Generate a NumPy array of Julian dates given an epochs dictionary like:
        {'start': '2025-01-01', 'stop': '2025-01-02', 'step': '10s'}

    Supports step units: s (seconds), m (minutes), h (hours), d (days)
    """
    #start = Time(epochs["start"], format="iso", scale="utc").jd
    #stop = Time(epochs["stop"], format="iso", scale="utc").jd
    start = from_gregorian(*[int(x) for x in epochs["start"].split('-')])  # JD
    stop = from_gregorian(*[int(x) for x in epochs["stop"].split('-')])    # JD

    # Extract numeric value and unit from the step string
    step_str = epochs["step"].strip().lower()
    value = float(''.join(c for c in step_str if (c.isdigit() or c == '.')))
    unit = ''.join(c for c in step_str if c.isalpha())

    # Convert step to days
    unit_to_days = {
        "s": 1 / 86400,
        "m": 1 / 1440,
        "h": 1 / 24,
        "d": 1.0
    }

    if unit not in unit_to_days:
        raise ValueError(f"Unsupported step unit '{unit}'. Use s, m, h, or d.")

    step_days = value * unit_to_days[unit]

    # Generate the Julian date array
    times = np.arange(start, stop + step_days, step_days)

    return times


def save_ephemerides_h5(filename, Lbodies, asteroids, epoch_range, frame='ECLIPJ2000'):
    """
    Fetches and saves ephemerides for multiple bodies into an HDF5 file.

    Parameters
    ----------
    filename : str
        Output .h5 file name.
    bodies : dict
        Dictionary mapping body names to Horizons IDs, e.g. {'Earth': 399, 'Mars': 499}.
    epoch_range : dict
        {'start': '2000-01-01', 'stop': '2001-01-01', 'step': '1d'} or list of JDs.
    frame : str
        Reference frame for the ephemerides (default: ECLIPJ2000). :)
    """

    AU = 1.495978707e11  # meters
    DAY = 3600*24         # seconds
    
    step_str = epoch_range["step"].strip().lower()
    unit = ''.join(c for c in step_str if c.isalpha())
    #print(unit)
    if unit == 's':# or unit == 'm':
        raise Exception("epoch_range step cannot be in seconds for this function.")
        #epochs = generate_epochs(epoch_range)
    else:
        epochs = epoch_range

    with h5py.File(filename, "w") as f:
        meta = f.create_group("metadata")
        meta.attrs["frame"] = frame
        meta.attrs["source"] = "NASA JPL Horizons via astroquery"
        meta.attrs["units"] = "{r: m, v: m/s, t: d}"
        meta.attrs["epoch_range"] = str(epoch_range)

        L_grp = f.create_group("L_bodies") #non earth planets & sun
        s_grp = f.create_group("s_bodies") #small bodies, aka asteroids and stuff

        obj = Horizons(id=399, location='@sun', epochs=epochs) # Fetch ephemerides on JPL
        vec = obj.vectors()
        r_earth = np.column_stack([vec['x'], vec['y'], vec['z']]) * AU

        #LARGE BODIES (SUN, PLANETS, MOON)
        for name, id_ in Lbodies.items():
            print(f"Fetching {name} ...")
            obj = Horizons(id=id_, location='@sun', epochs=epoch_range) # Fetch ephemerides on JPL
            vec = obj.vectors() # find/save the vectors table 

            # Extract and convert
            jd = np.array(vec['datetime_jd'])                                   # Julian day
            t = np.array(vec['datetime_jd']) * DAY                              # seconds
            
            r = np.column_stack([vec['x'], vec['y'], vec['z']]) * AU            # m
            v = np.column_stack([vec['vx'], vec['vy'], vec['vz']]) * AU / DAY  # m/s

            r_AU = np.column_stack([vec['x'], vec['y'], vec['z']])              # AU
            #v_AU = np.column_stack([vec['vx'], vec['vy'], vec['vz']])          # AU / day
            r_geo = r - r_earth  # m
            
            # Store under /BodyName/
            #if name == "Earth":
            #    g = f.create_group("Earth")
            #else:
            g = L_grp.create_group(name) 
            g.create_dataset("t", data=t)
            g.create_dataset("jd", data=jd)
            g.create_dataset("r", data=r)
            g.create_dataset("r_AU", data=r_AU)
            g.create_dataset("r_geo", data=r_geo)
            #g.create_dataset("v", data=v)
            #g.create_dataset("v_AU", data=v_AU)

            # Add per-body metadata
            g.attrs["id"] = str(id_)
            g.attrs["n_points"] = len(t)
            g.attrs["origin"] = "@sun"
            g.attrs["frame"] = frame
            g.attrs["units"] = "{r: m, r_AU: AU, t: s, jd: d, r_geo: m}"

            const_data = fetch_constants(name)
            for key, val in const_data.items():
                #print(f"  {key}: {val}")
                g.attrs[key] = val
        
        #ASTEROIDS
        for name, id_ in asteroids.items():
            print(f"Fetching {name} ...")
            obj = Horizons(id=id_, location='@sun', epochs=epoch_range) # Fetch ephemerides on JPL
            vec = obj.vectors() # find/save the vectors table 

            # Extract and convert
            t = np.array(vec['datetime_jd']) * DAY                              # seconds
            jd = np.array(vec['datetime_jd'])                                   # Julian day
            
            r = np.column_stack([vec['x'], vec['y'], vec['z']]) * AU            # m
            v = np.column_stack([vec['vx'], vec['vy'], vec['vz']]) * AU / DAY   # m/s

            r_AU = np.column_stack([vec['x'], vec['y'], vec['z']])              # AU
            v_AU = np.column_stack([vec['vx'], vec['vy'], vec['vz']])           # AU / day

            r_geo = r - r_earth

            # Store under /BodyName/
            g = s_grp.create_group(name)
            g.create_dataset("t", data=t)
            g.create_dataset("jd", data=jd)
            g.create_dataset("r", data=r)
            g.create_dataset("v", data=v)
            g.create_dataset("r_AU", data=r_AU)
            g.create_dataset("v_AU", data=v_AU)
            g.create_dataset("r_geo", data=r_geo)

            # Add per-body metadata
            g.attrs["id"] = str(id_)
            g.attrs["n_points"] = len(t)
            g.attrs["origin"] = "@sun"
            g.attrs["frame"] = frame
            g.attrs["units"] = "{r: m, v: m/s, r_AU: AU, v_AU: AU/day, t: s, jd: d}"
            
    print(f"\nSaved ephemerides for {len(Lbodies)} bodies & {len(asteroids)} asteroid(s) to {filename}")

# DATA LOADING functions
def load_L_body_group(g: h5py.Group):
    """Load a body group into memory: datasets as numpy arrays + attributes."""
    return {
        "t": g["t"][()],         # full dataset to numpy array
        "r": g["r"][()],
        "jd": g["jd"][()],       
        "r_AU": g["r_AU"][()],
        "r_geo": g["r_geo"][()],
        "attrs": dict(g.attrs),  # copy attributes
    }
def load_s_body_group(g: h5py.Group):
    """Load a body group into memory: datasets as numpy arrays + attributes."""
    return {
        "t": g["t"][()],         # full dataset to numpy array
        "jd": g["jd"][()],
        "r": g["r"][()],
        "r_AU": g["r_AU"][()],
        "r_geo": g["r_geo"][()],
        "v": g["v"][()],
        "v_AU": g["v_AU"][()],
        "attrs": dict(g.attrs),  # copy attributes
    }

def load_ephemerides_h5(filename):
    print("Loading ephemerides from", filename)
    with h5py.File(filename, 'r') as f:
        #earth = load_body_group(f['Earth'])
        L_bodies = {name: load_L_body_group(f['L_bodies'][name]) for name in f['L_bodies'].keys()}
        s_bodies = {name: load_s_body_group(f['s_bodies'][name]) for name in f['s_bodies'].keys()}
    print("Loaded")
    #return earth, L_bodies, s_bodies
    return L_bodies, s_bodies


# this function is purely visual, not necessary for the calculations.
def progress_bar(current: int, total: int, *, bar_width: int = 40, label: str = "", n: int = None) -> None: # *: force following values as keyword arguments; "-> None": indicates this function does not return a value
    """Render a single-line progress bar that updates in place."""
    if current > total:
        raise Exception("step in progress_bar cannot be greater than total")
    fraction = current / total #if total else 1.0
    filled = int(bar_width * fraction)
    bar = "#" * filled + "-" * (bar_width - filled)
    percent = fraction * 100
    message = f"\r{label} Progress: |{bar}| {percent:6.2f}% (n:{n}) ; ({current}/{total})"
    print(message, end="", file=sys.stdout, flush=True)
    if current == total:
        print()  # Move to the next line on completion


# MATH FUNCTIONS
def a_func(mu_body, pos_body, pos_ast): #Mu in m^3/s^2, pos in m
    body2ast = pos_ast - pos_body
    d = np.linalg.norm(body2ast)     #m
    a = -(mu_body / d**3) * body2ast #m/s^2
    return a


def tot_a_func(L_bodies, pos_ast, asteroid, n,*, t=None, dt=None):   #tot_a_func(t,earth, L_bodies, asteroid):
    if t:
        if round(t, dt) != round(asteroid['t'][n], dt): #check that the times match
            raise Exception(f"ERROR: t={t} does not match asteroid['t'][n]={asteroid['t'][n]} at n={n}")
    
    a_tot = np.zeros(3)

    for body_name, body in L_bodies.items():
        if t:
            if round(body['t'][n], dt) != round(t, dt):
                raise Exception(f"ERROR: t={t} does not match {body_name}['t'][n]={body['t'][n]} at n={n}")
            
            # future improvement: find the index if the tables don't match (else clause below)
            #else:
            #    alt_index = np.where(body['t'] == t)[0]
        
        mu_body = body['attrs']['GM']
        pos_body = body['r'][n]  #unit: m
        a = a_func(mu_body, pos_body, pos_ast)
        #print(f"distance between asteroid and {body_name}\tat t={t} is {d}m,\tgiving an acceleration of {np.linalg.norm(a)} m/s²") #debug
        a_tot += a
    #print("Total acceleration on asteroid at t =", t, "is", a_tot, "m/s²") #debug
    return a_tot


def integrate_forward_euler(r_n,v_n,a_n,dt):
    v_next = v_n + a_n * dt
    r_next = r_n + v_n * dt
    return r_next, v_next

def integrate_symplectic_euler(r_n,v_n,a_n,dt):
    v_next = v_n + a_n * dt
    r_next = r_n + v_next * dt
    return r_next, v_next

def integrate_leapfrog(r_n,v_n_minus_half,a_n,dt,n):
    #Hi Lars! the notation here is weird, so here's a little guide :) 
    #  a_n is a_{n}
    #  r_n is r_{n}
    #  v_n_half is v_{n+0.5}
    #  r_next is r_{n+1}
    #  v_n_minus_half is v_{n-0.5} , except for n=0 where it is v_{n-1}, hence the if statement
    
    if n == 0: # if it's the first step, we don't know v_{n-0.5}, so we calculate v_{0.5} from v_0, or v_n, instead.
        v_n_half = v_n_minus_half + a_n * dt/2 # In Math: v_{0.5} = v_0 + a_0 * dt/2
    else:
        v_n_half = v_n_minus_half + a_n * dt #   In math: v_{n+0.5} = v_{n-0.5} + a_n * dt
    r_next = r_n + v_n_half * dt
    return r_next, v_n_half # so r_{n+1}, v_{n+0.5}


def calculate_points(L_bodies, asteroid, epochs, integrator='integrate_forward_euler'):
    #print(f"Calculating points from {start} to {stop}")# in steps of {dt}")
    start_jd = epochs['start']         #unit: julian days
    stop_jd = epochs['stop']           #unit: julian days
    dt_jd = epochs['step'] / 86400     #unit: days
    start = epochs['start'] * 86400    #unit: seconds
    stop = epochs['stop'] * 86400      #unit: seconds
    dt = epochs['step']                #unit: seconds
    print(f"\nCalculating points from {start_jd} to {stop_jd} in steps of {dt/3600} h")

    current_jd = start_jd #unit: (julian) days
    t = start_jd * 86400 #unit: seconds
    n = 0
    r_n = asteroid['r'][0] #initial position
    v_n = asteroid['v'][0] #initial velocity
    point_list = []
    #velocity_list = [v_n]
    while current_jd <= stop_jd:
        progress_bar(t-start, stop-start, n=n)
        # time n:
        point_list.append(r_n)
        a_n = tot_a_func(L_bodies, r_n, asteroid, n, t=t)
        if integrator == 'integrate_forward_euler':
            r_next, v_next = integrate_forward_euler(r_n,v_n,a_n,dt) # ...where r_next = r_{n+1}   (and same for v)
        elif integrator == 'integrate_symplectic_euler':
            r_next, v_next = integrate_symplectic_euler(r_n,v_n,a_n,dt) # ...where r_next = r_{n+1}   (and same for v)
        elif integrator == 'integrate_leapfrog':
            r_next, v_next = integrate_leapfrog(r_n,v_n,a_n,dt,n) # ...where r_next = r_{n+1}   (and same for v)
            #where v_next is secretly v_{n+0.5}
        #time n+1:
        n += 1
        t += dt
        current_jd += dt_jd
        r_n = r_next
        v_n = v_next
        #print("\nend of while loop, n =", n, "jd =", jd, "t =", t)
    return point_list



def get_distances(body1, body2=None, ast_points=None): 
    distances = []
    if not body2 and not ast_points:
        raise ValueError("Either body2 or ast_points must be provided.")
    elif body2 and ast_points:
        raise ValueError("Only one of body2 or ast_points should be provided.")
    elif body2:
        for i in range(len(body1['r'])):
            d = np.linalg.norm(body1['r'][i] - body2['r'][i])
            #print(f"Distance between body1 and body2 at index {i} is {d} m")
            distances.append(d)
    elif ast_points:
        #print(f"len(body1['r']) = {len(body1['r'])}, len(ast_points) = {len(ast_points)}")
        for i in range(len(body1['r'])):
            d = np.linalg.norm(body1['r'][i] - ast_points[i])
            #print(f"Distance between body1 and asteroid at index {i} is {d} m")
            distances.append(d)
    else:
        raise Exception("This should never happen.")
    return distances


# OUTPUT, VISUALISATION, and PLOTTING functions
def animated_plot(ast_points, asteroid, L_bodies, L_body_selection, interval_ms=100, center='Sun'):
    if not ast_points:
        raise ValueError("ast_points must contain at least one entry.")
    missing = [name for name in L_body_selection if name not in L_bodies]
    if missing:
        raise KeyError(f"Missing bodies in L_bodies: {missing}")

    # Colour palette for large bodies (fallback colours assigned if name absent).
    ast_sim_color = "#803E2F"
    ast_ephem_color = "#2D728F"
    body_colors = {
        "Sun": "#FDB813",
        "Mercury": "#B5B0A7",
        "Venus": "#C48F65",
        "Earth": "#0F7106",
        "Moon": "#909090",
        "Mars": "#AD6648",
        "Jupiter": "#D2B48C",
        "Saturn": "#E3C07D",
        "Uranus": "#7AC7C4",
        "Neptune": "#5875E6",
    }
    body_linewidth = 1
    ast_linewidth = 0.5
    window_size = (10, 7.5)
    
    if center == 'Sun':
        body_coords = {name: np.asarray(L_bodies[name]["r"]) for name in L_body_selection}
        asteroid_sim = np.asarray(ast_points)
        asteroid_ephem = np.asarray(asteroid["r"])
    elif center == 'Earth':
        body_coords = {name: np.asarray(L_bodies[name]["r_geo"]) for name in L_body_selection}
        asteroid_ephem = np.asarray(asteroid["r_geo"])
        asteroid_sim = np.asarray(ast_points) - L_bodies["Earth"]["r"]

    date_strings = []
    for jd_val in asteroid["jd"]:
        Y, M, D, h, m, s, ms = to_gregorian(jd_val)
        if ms > 500000:
            s += 1
        date_strings.append(f"{Y:04}/{M:02}/{D:02} {h:02}:{m:02}:{s:02}")

    dataset_lengths = [len(asteroid_sim), len(asteroid_ephem)] + [len(coords) for coords in body_coords.values()]
    frames = min(dataset_lengths)
    if frames < 2:
        raise ValueError("Not enough data points to animate.")

    # Consistent spatial limits based on all plotted trajectories (truncated to animation frames).
    combined_arrays = [asteroid_sim[:frames], asteroid_ephem[:frames]] + [coords[:frames] for coords in body_coords.values()]
    combined = np.vstack(combined_arrays)
    mins = combined.min(axis=0)
    maxs = combined.max(axis=0)
    center = (maxs + mins) / 2
    span = max((maxs - mins).max(), 1.0)
    half = span / 2

    fig = plt.figure(figsize=window_size) #12, 8
    ax = fig.add_subplot(111, projection="3d")

    manager = plt.get_current_fig_manager()
    if manager is not None and hasattr(manager, "window"):
        try:
            screen_w = manager.window.winfo_screenwidth()
            screen_h = manager.window.winfo_screenheight()
            margin = 80
            max_w = max(screen_w - margin, 400)
            max_h = max(screen_h - margin, 300)
            target_w = min(fig.get_figwidth() * fig.dpi, max_w)
            target_h = min(fig.get_figheight() * fig.dpi, max_h)
            fig.set_size_inches(target_w / fig.dpi, target_h / fig.dpi, forward=True)
        except Exception:
            pass

    # Assign fallback colours for any bodies not in the predefined list.
    #cmap = plt.cm.get_cmap("tab20", max(len(L_body_selection), 1))
    for idx, name in enumerate(L_body_selection):
        if name not in body_colors:
            #body_colors[name] = cmap(idx % cmap.N)
            body_colors[name] = 'red'

    body_lines = {}
    body_markers = {}
    for name in L_body_selection:
        color = body_colors[name]
        body_lines[name], = ax.plot([], [], [], "-", color=color, linewidth=body_linewidth, label=name)
        body_markers[name], = ax.plot([], [], [], linestyle="None", marker="o", color=color, markersize=6, label="_nolegend_")

    ast_ephem_line, = ax.plot([], [], [], "-", color=ast_ephem_color, linewidth=ast_linewidth, label=f"{asteroid['attrs'].get('id', 'Asteroid')} (ephem)")
    ast_ephem_marker, = ax.plot([], [], [], linestyle="None", marker="D", color=ast_ephem_color, markersize=6, label="_nolegend_")
    ast_ephem_line.set_zorder(1)
    ast_ephem_marker.set_zorder(1)

    ast_sim_line, = ax.plot([], [], [], "-", color=ast_sim_color, linewidth=ast_linewidth, label=f"{asteroid['attrs'].get('id', 'Asteroid')} (sim)")
    ast_sim_marker, = ax.plot([], [], [], linestyle="None", marker="o", color=ast_sim_color, markersize=7, label="_nolegend_")
    ast_sim_line.set_zorder(2)
    ast_sim_marker.set_zorder(2)

    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    ax.set_zlabel("Z (meters)")
    ax.set_title("3D Orbital Trajectories (animated)")
    ax.legend()

    date_text = ax.text2D(0.02, 0.98, "", transform=ax.transAxes, fontsize=12,
                          verticalalignment="top", bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    def init():
        for name in L_body_selection:
            body_lines[name].set_data([], [])
            body_lines[name].set_3d_properties([])
            body_markers[name].set_data([], [])
            body_markers[name].set_3d_properties([])

        for line in (ast_sim_line, ast_ephem_line):
            line.set_data([], [])
            line.set_3d_properties([])
        for marker in (ast_sim_marker, ast_ephem_marker):
            marker.set_data([], [])
            marker.set_3d_properties([])

        date_text.set_text("")
        return [*body_lines.values(), *body_markers.values(),
                ast_sim_line, ast_sim_marker, ast_ephem_line, ast_ephem_marker, date_text]

    def update(frame_idx):
        n = frame_idx
        idx = n - 1

        for name in L_body_selection:
            coords = body_coords[name][:n]
            body_lines[name].set_data(coords[:, 0], coords[:, 1])
            body_lines[name].set_3d_properties(coords[:, 2])
            current = body_coords[name][idx]
            body_markers[name].set_data([current[0]], [current[1]])
            body_markers[name].set_3d_properties([current[2]])

        ast_ephem_line.set_data(asteroid_ephem[:n, 0], asteroid_ephem[:n, 1])
        ast_ephem_line.set_3d_properties(asteroid_ephem[:n, 2])
        ast_ephem_marker.set_data([asteroid_ephem[idx, 0]], [asteroid_ephem[idx, 1]])
        ast_ephem_marker.set_3d_properties([asteroid_ephem[idx, 2]])

        ast_sim_line.set_data(asteroid_sim[:n, 0], asteroid_sim[:n, 1])
        ast_sim_line.set_3d_properties(asteroid_sim[:n, 2])
        ast_sim_marker.set_data([asteroid_sim[idx, 0]], [asteroid_sim[idx, 1]])
        ast_sim_marker.set_3d_properties([asteroid_sim[idx, 2]])

        if idx < len(date_strings):
            date_text.set_text(f"Date: {date_strings[idx]}")
        else:
            date_text.set_text(f"Frame: {n}")

        return [*body_lines.values(), *body_markers.values(),
                ast_sim_line, ast_sim_marker, ast_ephem_line, ast_ephem_marker, date_text]

    anim = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=range(1, frames + 1),
        interval=interval_ms,
        blit=False,
        repeat=False,
    )
    fig._anim = anim
    plt.show(block=True)
    return anim


def static_plot(ast_point_lists, asteroid, L_bodies, L_body_selection, center='Sun'):
    AU = 1.495978707e11  # meters
    if not ast_point_lists:
        raise ValueError("ast_point_lists must contain at least one entry.")
    missing = [name for name in L_body_selection if name not in L_bodies]
    if missing:
        raise KeyError(f"Missing bodies in L_bodies: {missing}")

    if len(ast_point_lists) == 1:
        names = ['Simulation']
        ast_sim_colors = ["#009149"]
    elif len(ast_point_lists) <= 3:
        names = ['Forward Euler', 'Symplectic Euler', 'Leapfrog']
        ast_sim_colors = ["#E84CF7", "#FF9900", "#00851F"]
    ast_ephem_color = "#622F24"
    body_colors = {
        "Sun": "#FDB813",
        "Mercury": "#B5B0A7",
        "Venus": "#C48F65",
        "Earth": "#2355F7", # or #2355F7 ; ##00B3FF43
        "Moon": "#909090",
        "Mars": "#AD6648",
        "Jupiter": "#D2B48C",
        "Saturn": "#E3C07D",
        "Uranus": "#7AC7C4",
        "Neptune": "#5875E6",
    }
    marker_sizes = {
        "Sun": 20,
        "Mercury": 6,
        "Venus": 6,
        "Earth": 7,
        "Moon": 4,
        "Mars": 6,
        "Jupiter": 10,
        "Saturn": 10,
        "Uranus": 8,
        "Neptune": 8,
    }

    body_linewidth = 3.5
    ast_linewidth = 1
    window_size = (12, 7.5) # (width, height) in inches

    if center == 'Sun':
        body_coords = {name: np.asarray(L_bodies[name]["r"]) for name in L_body_selection}
        asteroid_sims = [np.asarray(points) for points in ast_point_lists]
        asteroid_ephem = np.asarray(asteroid["r"])
    elif center == 'Earth':
        body_coords = {name: np.asarray(L_bodies[name]["r_geo"]) for name in L_body_selection}
        asteroid_ephem = np.asarray(asteroid["r_geo"])
        asteroid_sims = [np.asarray(points) - L_bodies['Earth']['r'] for points in ast_point_lists]
    else:
        raise ValueError("center must be 'Sun' or 'Earth'.")

    date_strings = []
    for jd_val in asteroid["jd"]:
        Y, M, D, h, m, s, ms = to_gregorian(jd_val)
        if ms > 500000:
            s += 1
        date_strings.append(f"{Y:04}/{M:02}/{D:02} {h:02}:{m:02}:{s:02}")

    combined_arrays = [asteroid_ephem] + list(body_coords.values()) + list(asteroid_sims)
    combined = np.vstack(combined_arrays)
    mins = combined.min(axis=0)
    maxs = combined.max(axis=0)
    center_vec = ((maxs + mins) / 2) / AU
    span = (max((maxs - mins).max(), 1.0)) / AU
    half = span / 2

    fig = plt.figure(figsize=window_size)
    ax = fig.add_subplot(111, projection="3d")

    manager = plt.get_current_fig_manager()
    if manager is not None and hasattr(manager, "window"):
        try:
            screen_w = manager.window.winfo_screenwidth()
            screen_h = manager.window.winfo_screenheight()
            margin = 40
            max_w = max(screen_w - margin, 400)
            max_h = max(screen_h - margin, 300)
            target_w = min(fig.get_figwidth() * fig.dpi, max_w)
            target_h = min(fig.get_figheight() * fig.dpi, max_h)
            fig.set_size_inches(target_w / fig.dpi, target_h / fig.dpi, forward=True)
            manager.window.wm_geometry(f"+{margin}+{margin}")
        except Exception:
            pass

    for idx, name in enumerate(L_body_selection):
        if name not in body_colors:
            body_colors[name] = 'red'

    body_markers = {}
    for name in L_body_selection:
        color = body_colors[name]
        coords = body_coords[name]
        ax.plot(coords[:, 0]/AU, coords[:, 1]/AU, coords[:, 2]/AU, "-", color=color, linewidth=body_linewidth, label="_nolegend_")#label=name)
        body_markers[name], = ax.plot([coords[-1, 0]/AU], [coords[-1, 1]/AU], [coords[-1, 2]/AU],
                                      linestyle="None", marker="o", color=color, markersize=marker_sizes[name], label={name if name != 'Sun' else "_nolegend_"})#label="_nolegend_")
        if name == 'Sun':
            body_markers[name], = ax.plot([coords[-1, 0]/AU], [coords[-1, 1]/AU], [coords[-1, 2]/AU],
                                      linestyle="None", marker="o", color=color, markersize=7, label=name)#label="_nolegend_")

    ax.plot(asteroid_ephem[:, 0]/AU, asteroid_ephem[:, 1]/AU, asteroid_ephem[:, 2]/AU,
            "-", color=ast_ephem_color, linewidth=ast_linewidth+0.5,
            label=f"{asteroid['attrs'].get('id', 'Asteroid')} (ephem)")
    ax.plot([asteroid_ephem[-1, 0]/AU], [asteroid_ephem[-1, 1]/AU], [asteroid_ephem[-1, 2]/AU],
            linestyle="None", marker="D", color=ast_ephem_color, markersize=5, label="_nolegend_")

    ax.plot([asteroid_ephem[0, 0]/AU], [asteroid_ephem[0, 1]/AU], [asteroid_ephem[0, 2]/AU],
            linestyle="None", marker="D", color="#ff4242", markersize=5, label="Asteroid start position")

    names = ['Forward Euler', 'Symplectic Euler', 'Leapfrog']
    for idx, asteroid_sim in enumerate(asteroid_sims):
        ast_sim_color = ast_sim_colors[idx % len(ast_sim_colors)]
        ax.plot(asteroid_sim[:, 0]/AU, asteroid_sim[:, 1]/AU, asteroid_sim[:, 2]/AU,
                "-", color=ast_sim_color, linewidth=ast_linewidth,
                label=f"{asteroid['attrs'].get('id', 'Asteroid')} ({names[idx]})")
        ax.plot([asteroid_sim[-1, 0]/AU], [asteroid_sim[-1, 1]/AU], [asteroid_sim[-1, 2]/AU],
                linestyle="None", marker="o", color=ast_sim_color, markersize=4, label="_nolegend_")

    ax.set_xlim(center_vec[0] - half, center_vec[0] + half)
    ax.set_ylim(center_vec[1] - half, center_vec[1] + half)
    ax.set_zlim(center_vec[2] - half/2, center_vec[2] + half/2)
    ax.set_xlabel("X (AU)")
    ax.set_ylabel("Y (AU)")
    ax.set_zlabel("Z (AU)")
    ax.set_title("3D Orbital Trajectories",loc='left')
    #ax.legend()
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    plt.show(block=True)


def table_distance_comparison(asteroid, ast_points, LBodies, LBody_name):
    AU = 1.495978707e11
    for name, Body in LBodies.items():
        if name == LBody_name:
            break
    print("\nDistance comparison between asteroid ephemerides and simulation:")
    d_e_ephim_list = []
    d_e_sim_list = []
    if len(ast_points) > 100:
        printtable = str(input(f"The table will be {len(ast_points)} lines long. Do you want to print it? (y/n): "))
        print(f" i    d ephimeres-simulation\td ephimeres-earth\td simulation-earth")
    for i in range(len(Body['r'])):
        d_earth_ephim = np.linalg.norm(Body['r'][i] - asteroid['r'][i])
        d_earth_sim = np.linalg.norm(Body['r'][i] - ast_points[i])
        d_ephim_sim = np.linalg.norm(asteroid['r'][i] - ast_points[i])
        d_e_ephim_list.append(d_earth_ephim)
        d_e_sim_list.append(d_earth_sim)
        if printtable == 'y':
            print(f"{i:>3}:   {d_ephim_sim:>14,.0f} m\t\t{d_earth_ephim:>15,.0f} m\t\t{d_earth_sim:>15,.0f} m".replace(",", "'"))
        elif i == len(Body['r'])-1:
            print(f"Last value:\n{i:>3}:   {d_ephim_sim:>14,.0f} m\t\t{d_earth_ephim:>15,.0f} m\t\t{d_earth_sim:>15,.0f} m".replace(",", "'"))
            print(f"In AU:\n{i:>3}:   {d_ephim_sim/AU:>11,.6f} AU\t\t{d_earth_ephim/AU:>14,.8f} AU\t\t{d_earth_sim/AU:>14,.8f} AU".replace(",", "'"))
    print(f"\nMinimum distances: (from center, from {LBody_name}'s surface)")
    print("Calculation\t\t\tEphimeris\tDifference\tError")
    min_earth2sim = min(d_e_sim_list)
    min_earth2ephim = min(d_e_ephim_list)
    difference2earth = abs(min_earth2sim - min_earth2ephim)
    error2earth = difference2earth / min_earth2ephim * 100 if min_earth2ephim != 0 else float('inf')
    
    min_surface2sim = min(d_e_sim_list)-Body['attrs']['radius']
    min_surface2ephim = min(d_e_ephim_list)-Body['attrs']['radius']
    difference2surface = abs(min_surface2sim - min_surface2ephim)
    error2surface = difference2surface / min_surface2ephim * 100 if min_surface2ephim != 0 else float('inf')

    print(f"{min_earth2sim:>15,.0f} m\t{min_earth2ephim:>15,.0f} m\t{difference2earth:>10,.0f} m\t {error2earth:>6.2f}%".replace(",", "'"))
    print(f"{min_surface2sim:>15,.0f} m\t{min_surface2ephim:>15,.0f} m\t{difference2surface:>10,.0f} m\t {error2surface:>6.2f}%".replace(",", "'"))
    idx, datetuple =np.where(d_e_sim_list == min(d_e_sim_list))[0][0],to_gregorian(asteroid['jd'][np.where(d_e_sim_list == min(d_e_sim_list))[0][0]])
    print("Closest approach day:")
    print(f"Calculated: {idx}: {datetuple[0]:04}-{datetuple[1]:02}-{datetuple[2]:02} {datetuple[3]:02}:{datetuple[4]:02}:{datetuple[5]:02} UTC")
    idx, datetuple =np.where(d_e_ephim_list == min(d_e_ephim_list))[0][0],to_gregorian(asteroid['jd'][np.where(d_e_ephim_list == min(d_e_ephim_list))[0][0]])
    print(f"Ephimeris: {idx}: {datetuple[0]:04}-{datetuple[1]:02}-{datetuple[2]:02} {datetuple[3]:02}:{datetuple[4]:02}:{datetuple[5]:02} UTC")


# VERIFICATION function. It makes sure all datasets have the same length, i.e. they all correspond to the same time points. no math going on here
def verify_frame(L_bodies=None, s_bodies=None, ast_points=None, frames=[]):
    if L_bodies:
        for body_name, body in L_bodies.items():
            for element in ['t','r','jd','r_AU','r_geo']:
                if element not in body:
                    raise Exception(f"ERROR: {body_name} is missing dataset '{element}'")
                frames.append(len(body[element]))
    if s_bodies:
        for body_name, body in s_bodies.items():
            for element in ['t','r','jd','r_AU','v','v_AU','r_geo']:
                if element not in body:
                    raise Exception(f"ERROR: {body_name} is missing dataset '{element}'")
                frames.append(len(body[element]))
    if ast_points:
        frames.append(len(ast_points))
    if min(frames) != max(frames):
        raise Exception(f"ERROR: Not all L_bodies have the same number of data points! Lengths: \n{frames}")


# this function explains itself...
def main():
    # Below, indicate which bodies to fetch from JPL Horizons. These lists can be overwritten in specific simulation setups (if clauses below)
    # Note: In order to calculate geocentric coords, Earth MUST be first in the 'jpl_input_L_bodies' list
    # 1. All planets + Sun + Moon:
    jpl_input_L_bodies = {'Earth': 399, 'Sun': 10, 'Moon': 301, 'Mercury': 199, 'Venus': 299, 'Mars': 499, 'Jupiter': 599, 'Saturn': 699, 'Uranus': 799, 'Neptune': 899}
    # 2. just Earth, Sun, Moon, Jupiter, and Saturn:
    #jpl_input_L_bodies = {'Earth': 399, 'Sun': 10, 'Moon': 301, 'Jupiter': 599, 'Saturn': 699}
    jpl_input_s_bodies = {'Apophis': 99942} # can support multiple bodies, just remember to call the 'calculate_points' function in main()


    #simulation_name = "days in 2029"
    #simulation_name = "hours in april 2029"
    #simulation_name = "minutes near april 13 2029"
    #simulation_name = "hours in 2029"
    #simulation_name = "half hours in 2029"
    simulation_name = 'half days in 2029'

    if simulation_name == "days in 2029":
        #            Year,MM,DD,hh,mm,ss
        startdate = (2029, 1, 1, 0, 0, 0) 
        stopdate  = (2030, 1, 1, 0, 0, 0)
        step      = 60*60*24                #unit: seconds  
    elif simulation_name == "hours in april 2029":
        #            Year,MM,DD,hh,mm,ss
        startdate = (2029, 4, 1, 0, 0, 0) 
        stopdate  = (2029, 5, 1, 0, 0, 0)
        step      = 60*60                   #unit: seconds  
    elif simulation_name == "minutes near april 13 2029":
        #            Year,MM,DD,hh,mm,ss
        startdate = (2029, 4,13, 0, 0, 0) 
        stopdate  = (2029, 4,15, 0, 0, 0)
        step      = 60                      #unit: seconds  
    elif simulation_name == "hours in 2029":
        #            Year,MM,DD,hh,mm,ss
        startdate = (2029, 1, 1, 0, 0, 0) 
        stopdate  = (2030, 1, 1, 0, 0, 0)
        step      = 60*60                   #unit: seconds  
    elif simulation_name == "half days in 2029":
        #            Year,MM,DD,hh,mm,ss
        startdate = (2029, 1, 1, 0, 0, 0) 
        stopdate  = (2030, 1, 1, 0, 0, 0)
        step      = 60*60*12
    
    fetch     = True    #fetch new ephemerides from JPL Horizons?  

    # END OF USER INPUT
    # start of data fetching and loading
    filename  = f'ephemerides/datapoints-{simulation_name.replace(' ','_')}.h5'         #file to save/load ephemerides
    # 'epochs' will be used in calculation. dates are converted to julian days, and the step is already in seconds
    epochs = {'start':from_gregorian(*startdate), 'stop':from_gregorian(*stopdate), 'step':step}

    if fetch: # set above. Must be set to True for new simulation parameters
        # both variables below are querys for the JPL Horizons API
        # example formats for step string: '1d' '1h' '10m' '15m' '30s'
        #stepstr = f'{int(step/86400)}d' if step % 86400 == 0 else (f'{int(step/3600)}h' if step % 3600 == 0 else (f'{int(step/60)}m' if step % 60 == 0 else f'{int(step)}s'))
        stepstr = f'{int(step/86400)}d' if step % 86400 == 0 else (f'{int(step/3600)}h' if step % 3600 == 0 else (f'{int(step/60)}m'))# if step % 60 == 0 else f'{int(step)}s'))
        print(f"Step size for JPL query: {stepstr}")
        epochstr = {'start':f'{startdate[0]}-{startdate[1]}-{startdate[2]}', 'stop':f'{stopdate[0]}-{stopdate[1]}-{stopdate[2]}', 'step':stepstr}
        save_ephemerides_h5(filename,jpl_input_L_bodies,jpl_input_s_bodies, epochstr)
    # load data from file
    L_bodies, s_bodies = load_ephemerides_h5(filename)
    # end of data fetching and loading
    # START OF SIMULATION SPACE (CUSTOMIZABLE)

    # these 2 lines: just to check that all datasets have the same length (if not, then a value is missing somewhere)
    frames = []
    verify_frame(L_bodies=L_bodies, s_bodies=s_bodies, frames=frames)
    
    asteroid = s_bodies['Apophis']
    

    if False: # integrator comparison simulation (Set to True to run)
        asteroid_points1 = list(calculate_points(L_bodies, asteroid, epochs, integrator='integrate_forward_euler'))
        asteroid_points2 = list(calculate_points(L_bodies, asteroid, epochs, integrator='integrate_symplectic_euler'))
        asteroid_points3 = list(calculate_points(L_bodies, asteroid, epochs, integrator='integrate_leapfrog'))
        print(f"distances to ephimeris (forward-/symplectic Euler and leapfrog)\n{get_distances(asteroid, ast_points=asteroid_points1)[-1]:,}\t{get_distances(asteroid, ast_points=asteroid_points2)[-1]:,}\t{get_distances(asteroid, ast_points=asteroid_points3)[-1]:,}\n{get_distances(asteroid, ast_points=asteroid_points1)[-1] / get_distances(asteroid, ast_points=asteroid_points3)[-1]:,.3f} x Leapfrog\t{get_distances(asteroid, ast_points=asteroid_points2)[-1] / get_distances(asteroid, ast_points=asteroid_points3)[-1]:,.3f} x Leapfrog".replace(",", "'"))
        static_plot([asteroid_points1,asteroid_points2,asteroid_points3], asteroid, L_bodies, ['Sun','Earth'], center='Sun')
    
    asteroid_points = calculate_points(L_bodies, asteroid, epochs, integrator='integrate_leapfrog')

    #verify_frame(ast_points=asteroid_points, frames=frames) # once again just a check function

    #   PRINTED TABLES
    #table_distance_comparison(asteroid, asteroid_points, L_bodies, 'Earth')
    #table_distance_comparison(asteroid, asteroid_points, L_bodies, 'Moon')

    #   ANIMATED PLOTS
    #   - the list with body names determines which non-asteroid bodies to include/display in the animation
    #   - 'center' variable determines the reference/origin body 'Sun' for heliocentric, 'Earth' for geocentric
    _anim = animated_plot(asteroid_points, asteroid, L_bodies, ['Earth', 'Moon'], interval_ms=0.1, center='Earth')
    #_anim = animated_plot(asteroid_points, asteroid, L_bodies, ['Earth', 'Moon','Sun'], interval_ms=5, center='Sun')
    

    #   STATIC PLOTS
    #   - similar input as animated plot, BUT:
    #   - the first argument is a LIST of asteroid point lists, to allow comparison of multiple integrators. 
    #   - Even if you only use one asteroid point list, make sure to put it in a list.
    #static_plot([asteroid_points], asteroid, L_bodies, ['Earth', 'Sun'], center='Sun')
    #static_plot([asteroid_points], asteroid, L_bodies, ['Earth', 'Moon', 'Sun'], center='Sun')
    #static_plot([asteroid_points1,asteroid_points2,asteroid_points3], asteroid, L_bodies, ['Sun','Earth'], center='Sun')

main()
#explore_hdf5_file('datapoints.h5') #debug