"""
METHOD 3
With method 3, we will calculate the trajectory of the asteroid based on an n-Body simulation.

v2: the aim of this version is to find impact probabilities and impact trajectories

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
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import matplotlib
#from datetime import datetime, timezone, timedelta
matplotlib.use("TkAgg")
import sys


# CONSTANTS
AU = 1.495978707e11   # meters
DAY = 3600*24         # seconds


# DATA FETCHING & STORAGE functions
def fetch_constants(name):
    #print(f"\nFetching constants for {name} ...")
    planetary_constants = {
    "Sun": {"GM": 1.32712440018e20, "mass": 1.98847e30, "radius": 6.957e8},
    "Mercury": {"GM": 2.2032e13, "mass": 3.3011e23, "radius": 2.4397e6},
    "Venus": {"GM": 3.24859e14, "mass": 4.8675e24, "radius": 6.0518e6},
    "Earth": {"GM": 3.986004418e14, "mass": 5.97237e24, "radius": 6.371e6, "t_p": 2460680.061303796*86400, "T": 365.256*86400, "a_axis": 149.598e9, "e": 0.01671022, "theta_0": np.deg2rad(357.5737), "omega": np.deg2rad(102.937), "I": np.deg2rad(0), "Omega": np.deg2rad(0)},
    "Moon": {"GM": 4.902801e12, "mass": 7.3477e22, "radius": 1.7371e6},
    "Mars": {"GM": 4.282837e13, "mass": 6.4171e23, "radius": 3.3895e6},
    "Jupiter": {"GM": 1.26686534e17, "mass": 1.898187e27,  "radius": 6.9911e7},
    "Saturn": {"GM": 3.7931187e16,"mass": 5.6834e26,"radius": 5.8232e7},
    "Uranus": {"GM": 5.793939e15,"mass": 8.6810e25,"radius": 2.5362e7},
    "Neptune": {"GM": 6.836529e15,"mass": 1.02413e26,"radius": 2.4622e7}
    }
    small_body_constants = {
        "99942": {"t_p": (from_gregorian(2020, 9, 8, 12, 0, 0, 0) + 0.5394224627) * 86400, "T": 323.6*86400, "a_axis": 137986417117, "e": 0.191131, "theta_0": np.deg2rad(150.2399), "omega": np.deg2rad(126.6520518368553), "I": np.deg2rad(3.336751320066756), "Omega": np.deg2rad(204.0389272089208)},
        "Apophis": {"t_p": (from_gregorian(2020, 9, 8, 12, 0, 0, 0) + 0.5394224627) * 86400, "T": 323.6*86400, "a_axis": 137986417117, "e": 0.191131, "theta_0": np.deg2rad(150.2399), "omega": np.deg2rad(126.6520518368553), "I": np.deg2rad(3.336751320066756), "Omega": np.deg2rad(204.0389272089208)},
        "2024YR4": {"t_p": (from_gregorian(2020, 9, 8, 12, 0, 0, 0) + 0.5394224627) * 86400, "T": 323.6*86400, "a_axis": 137986417117, "e": 0.191131, "theta_0": np.deg2rad(150.2399), "omega": np.deg2rad(126.6520518368553), "I": np.deg2rad(3.336751320066756), "Omega": np.deg2rad(204.0389272089208)}
    }
    if name in planetary_constants:
        return planetary_constants[name]
    elif name in small_body_constants:
        return small_body_constants[name]
    else:
        raise ValueError(f"Constants for {name} not found in hardcoded list.")
        #pass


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


def _split_epoch_range_by_limit(epoch_range, estimated_points, *, limit=90024):
    """
    Split an epoch_range dict {'start': 'YYYY-M-D', 'stop': 'YYYY-M-D', 'step': '1d|1h|10m'}
    into multiple dicts so that each chunk has <= limit rows.
    We split on whole-day boundaries (safe because save_ephemerides_h5 disallows 's').
    """
    # Parse start/stop
    Y1, M1, D1 = (int(x) for x in epoch_range['start'].split('-'))
    Y2, M2, D2 = (int(x) for x in epoch_range['stop'].split('-'))
    jd_start = from_gregorian(Y1, M1, D1)
    jd_stop  = from_gregorian(Y2, M2, D2)

    # Step parsing
    step_str = epoch_range["step"].strip().lower()
    val = float(''.join(c for c in step_str if (c.isdigit() or c == '.')))
    unit = ''.join(c for c in step_str if c.isalpha())
    if unit == 's':
        raise ValueError("Second-level step not supported in save_ephemerides_h5; use minutes/hours/days.")
    step_seconds = val * (86400 if unit == 'd' else 3600 if unit == 'h' else 60)
    points_per_day = 86400.0 / step_seconds  # e.g., 24 for 1h, 1440 for 1m, 1 for 1d

    # Determine chunking by days to honor date-only boundaries in Horizons dict API
    if estimated_points <= limit:
        return [dict(epoch_range)]  # single chunk

    days_per_chunk = max(1, int(limit // max(1, int(points_per_day))))
    chunks = []
    jd = jd_start
    while jd < jd_stop:
        jd_chunk_start = jd
        jd_chunk_stop = min(jd + days_per_chunk, jd_stop)
        # Convert back to 'YYYY-M-D' strings
        YS, MS, DS, *_ = to_gregorian(jd_chunk_start)
        YE, ME, DE, *_ = to_gregorian(jd_chunk_stop)
        chunks.append({
            'start': f"{YS}-{MS}-{DS}",
            'stop':  f"{YE}-{ME}-{DE}",
            'step':  epoch_range['step']
        })
        if jd_chunk_stop == jd:
            # Safety to prevent infinite loop on tiny ranges
            break
        jd = jd_chunk_stop
    return chunks


def save_ephemerides_h5_chunked(filename, Lbodies, asteroids, epoch_range, estimated_points, frame='ECLIPJ2000', *, limit=90024):
    """
    Like save_ephemerides_h5, but splits the date range into multiple requests
    to stay under the Horizons line limit (default 90,024).
    Concatenates all chunks and writes a single HDF5 identical in structure to the original.
    """
    # Build chunk epoch dicts
    chunks = _split_epoch_range_by_limit(epoch_range, estimated_points, limit=limit)

    # Accumulators for large bodies and small bodies
    L_accum = {
        name: {'t': [], 'jd': [], 'r': [], 'r_AU': [], 'r_geo': [], 'attrs': None}
        for name in Lbodies
    }
    s_accum = {
        name: {'t': [], 'jd': [], 'r': [], 'v': [], 'r_AU': [], 'v_AU': [], 'r_geo': [], 'attrs': None}
        for name in asteroids
    }

    # Fetch and concatenate per chunk
    last_jd_tail = None  # used to drop duplicate boundary rows (if any)
    for chunk_idx, chunk_epochs in enumerate(chunks, start=1):
        print(f"Chunk {chunk_idx}/{len(chunks)}: {chunk_epochs['start']} → {chunk_epochs['stop']} (step {chunk_epochs['step']})")
        total_progress = 1 + len(Lbodies) + len(asteroids)
        progress_bar(0, total_progress, bar_width=total_progress, label="  ", suffix=f"Fetching Earth for geocentric vectors")
        # Earth for geocentric vectors
        objE = Horizons(id=399, location='@sun', epochs=chunk_epochs)
        vecE = objE.vectors()
        jdE = np.array(vecE['datetime_jd'])  # OK to leave if not masked
        # Helper to coerce masked columns to plain ndarray
        def as_nd(col):
            try:
                # MaskedColumn supports filled(); Column will ignore mask path
                return np.asarray(np.ma.filled(col, np.nan), dtype=float)
            except Exception:
                return np.asarray(col, dtype=float)

        rE  = np.column_stack([as_nd(vecE['x']), as_nd(vecE['y']), as_nd(vecE['z'])]) * AU

        progress = 1
        # For each large body
        for name, id_ in Lbodies.items():
            progress_bar(progress, total_progress, bar_width=total_progress, label="  ", suffix=f"Fetching {name}")
            progress += 1
            
            obj = Horizons(id=id_, location='@sun', epochs=chunk_epochs)
            vec = obj.vectors()

            jd = as_nd(vec['datetime_jd'])
            t  = jd * DAY
            x  = as_nd(vec['x']);  y = as_nd(vec['y']);  z = as_nd(vec['z'])
            vx = as_nd(vec['vx']); vy = as_nd(vec['vy']); vz = as_nd(vec['vz'])
            r  = np.column_stack([x, y, z]) * AU
            v  = np.column_stack([vx, vy, vz]) * AU / DAY
            r_AU = np.column_stack([x, y, z])
            v_AU = np.column_stack([vx, vy, vz])
            r_geo = r - rE

            # Drop the first row if it duplicates the previous chunk's tail JD
            if L_accum[name]['jd'] and jd.size and jd[0] == L_accum[name]['jd'][-1]:
                jd   = jd[1:]
                t    = t[1:]
                r    = r[1:]
                r_AU = r_AU[1:]
                r_geo= r_geo[1:]

            L_accum[name]['jd'].extend(jd.tolist())
            L_accum[name]['t'].extend(t.tolist())
            if r.size:    L_accum[name]['r'].append(r)
            if r_AU.size: L_accum[name]['r_AU'].append(r_AU)
            if r_geo.size:L_accum[name]['r_geo'].append(r_geo)
            if L_accum[name]['attrs'] is None:
                L_accum[name]['attrs'] = fetch_constants(name)

        # For each asteroid (small body)
        for name, id_ in asteroids.items():
            progress_bar(progress, total_progress, bar_width=total_progress, label="  ", suffix=f"Fetching {name}")
            progress += 1
            obj = Horizons(id=id_, location='@sun', epochs=chunk_epochs)
            vec = obj.vectors()

            jd = as_nd(vec['datetime_jd'])
            t  = jd * DAY
            x  = as_nd(vec['x']);  y = as_nd(vec['y']);  z = as_nd(vec['z'])
            vx = as_nd(vec['vx']); vy = as_nd(vec['vy']); vz = as_nd(vec['vz'])
            r  = np.column_stack([x, y, z]) * AU
            v  = np.column_stack([vx, vy, vz]) * AU / DAY
            r_AU = np.column_stack([x, y, z])
            v_AU = np.column_stack([vx, vy, vz])
            r_geo = r - rE

            if s_accum[name]['jd'] and jd.size and jd[0] == s_accum[name]['jd'][-1]:
                jd, t, r, v, r_AU, v_AU, r_geo = jd[1:], t[1:], r[1:], v[1:], r_AU[1:], v_AU[1:], r_geo[1:]

            s_accum[name]['jd'].extend(jd.tolist())
            s_accum[name]['t'].extend(t.tolist())
            if r.size:    s_accum[name]['r'].append(r)
            if v.size:    s_accum[name]['v'].append(v)
            if r_AU.size: s_accum[name]['r_AU'].append(r_AU)
            if v_AU.size: s_accum[name]['v_AU'].append(v_AU)
            if r_geo.size:s_accum[name]['r_geo'].append(r_geo)
            if s_accum[name]['attrs'] is None:
                attrs = dict(fetch_constants(name))
                attrs["id"] = str(id_)
                s_accum[name]['attrs'] = attrs
                #print(f"{name}  {attrs}")
        
        progress_bar(progress, total_progress, bar_width=total_progress, label="  ", suffix="Done")

    # Concatenate lists into arrays
    def _finalize(acc):
        out = {}
        for name, d in acc.items():
            out[name] = {
                "t":    np.asarray(d["t"], dtype=float),
                "jd":   np.asarray(d["jd"], dtype=float),
                "r":    (np.vstack(d["r"]) if d["r"] else np.empty((0,3))),
                "r_AU": (np.vstack(d["r_AU"]) if d["r_AU"] else np.empty((0,3))),
                "r_geo":(np.vstack(d["r_geo"]) if d["r_geo"] else np.empty((0,3))),
                "attrs": d["attrs"] or {},
            }
            if "v" in d:
                out[name]["v"]    = (np.vstack(d["v"]) if d["v"] else np.empty((0,3)))
            if "v_AU" in d:
                out[name]["v_AU"] = (np.vstack(d["v_AU"]) if d["v_AU"] else np.empty((0,3)))
        return out

    L_cat = _finalize(L_accum)
    s_cat = _finalize(s_accum)

    # Write HDF5 identical structure to save_ephemerides_h5
    with h5py.File(filename, "w") as f:
        meta = f.create_group("metadata")
        meta.attrs["frame"] = frame
        meta.attrs["source"] = "NASA JPL Horizons via astroquery"
        meta.attrs["units"] = "{r: m, v: m/s, t: d}"
        meta.attrs["epoch_range"] = str(epoch_range)
        meta.attrs["chunked"] = True
        meta.attrs["limit"] = limit

        L_grp = f.create_group("L_bodies")
        s_grp = f.create_group("s_bodies")

        for name, dat in L_cat.items():
            g = L_grp.create_group(name)
            g.create_dataset("t", data=dat["t"])
            g.create_dataset("jd", data=dat["jd"])
            g.create_dataset("r", data=dat["r"])
            g.create_dataset("r_AU", data=dat["r_AU"])
            g.create_dataset("r_geo", data=dat["r_geo"])
            # attributes
            for k, v in fetch_constants(name).items():
                g.attrs[k] = v
            g.attrs["id"] = str(Lbodies[name])
            g.attrs["n_points"] = len(dat["t"])
            g.attrs["origin"] = "@sun"
            g.attrs["frame"] = frame
            g.attrs["units"] = "{r: m, r_AU: AU, t: s, jd: d, r_geo: m}"

        for name, dat in s_cat.items():
            g = s_grp.create_group(name)
            g.create_dataset("t", data=dat["t"])
            g.create_dataset("jd", data=dat["jd"])
            g.create_dataset("r", data=dat["r"])
            g.create_dataset("v", data=dat.get("v", np.empty((0,3))))
            g.create_dataset("r_AU", data=dat["r_AU"])
            g.create_dataset("v_AU", data=dat.get("v_AU", np.empty((0,3))))
            g.create_dataset("r_geo", data=dat["r_geo"])
            # attributes
            g.attrs["id"] = str(asteroids[name])
            g.attrs["n_points"] = len(dat["t"])
            g.attrs["origin"] = "@sun"
            g.attrs["frame"] = frame
            g.attrs["units"] = "{r: m, v: m/s, r_AU: AU, v_AU: AU/day, t: s, jd: d}"

    print(f"\nSaved (chunked) ephemerides for {len(Lbodies)} bodies & {len(asteroids)} asteroid(s) to {filename}")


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
            #v = np.column_stack([vec['vx'], vec['vy'], vec['vz']]) * AU / DAY  # m/s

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

            const_data = fetch_constants(name)
            for key, val in const_data.items():
                #print(f"  {key}: {val}")
                g.attrs[key] = val
            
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
def progress_bar(current: int, total: int, *, bar_width: int = 40, label: str = "", n: int = None, suffix: str = "") -> None: # '*': force following values as keyword arguments; '-> None': indicates this function does not return a value
    """Render a single-line progress bar that updates in place."""
    if current > total:
        raise Exception("step in progress_bar cannot be greater than total")
    fraction = current / total #if total else 1.0
    filled = int(bar_width * fraction)
    bar = "#" * filled + "-" * (bar_width - filled)
    percent = fraction * 100
    message = f"\r{label} Progress: |{bar}| {percent:6.1f}% {f'(n:{n})' if n else ''} ; ({current}/{total}) {f'; {suffix}' if suffix else ''}"
    print(message, end="", file=sys.stdout, flush=True)
    if current == total:
        print()  # Move to the next line on completion


# MATH FUNCTIONS
def get_distances(body1, body2=None, ast_points=None): 
    distances = []
    distance_vectors = []
    if not body2 and not ast_points:
        raise ValueError("Either body2 or ast_points must be provided.")
    elif body2 and ast_points:
        raise ValueError("Only one of body2 or ast_points should be provided.")
    elif body2:
        for i in range(len(body1['r'])):
            d = np.linalg.norm(body1['r'][i] - body2['r'][i])
            dv = body2['r'][i] - body1['r'][i]
            #print(f"Distance between body1 and body2 at index {i} is {d} m")
            distances.append(d)
            distance_vectors.append(dv)
    elif ast_points:
        for i in range(len(body1['r'])):
            d = np.linalg.norm(body1['r'][i] - ast_points[i])
            dv = ast_points[i] - body1['r'][i]
            #print(f"Distance between body1 and asteroid at index {i} is {d} m")
            distances.append(d)
            distance_vectors.append(dv)
    else:
        raise Exception("This should never happen.")
    return distances, distance_vectors # vectors are from body1 to body2/asteroid


def detect_collision(L_bodies, distances, r_0, v_0, brute_force_sim_data, sim_n=0):  
    brute_force_sim_data['r_0'].append(r_0)
    brute_force_sim_data['v_0'].append(v_0)
    brute_force_sim_data['sim_n'].append(sim_n)
    for body_name, body in L_bodies.items():
        idx, _ = min(enumerate(distances[body_name]['scalar']), key=lambda x: x[1])
        d_vec = distances[body_name]['vector'][idx]
        d_scalar =distances[body_name]['scalar'][idx]
        radius = body['attrs']['radius']
        d_2surface = d_scalar - radius
        collision = d_scalar <= radius

        
        brute_force_sim_data[body_name]['index'].append(idx)
        brute_force_sim_data[body_name]['d_scalar'].append(d_scalar)
        brute_force_sim_data[body_name]['d_vector'].append(d_vec)
        brute_force_sim_data[body_name]['d_2surface'].append(d_2surface)
        brute_force_sim_data[body_name]['collision'].append(collision)
        
        if collision:
            print(f"\nCollision detected between asteroid and {body_name} at index {idx}!")
            #print(distances)
            #print(brute_force_sim_data)
    return brute_force_sim_data


def a_func(mu_body, pos_body, pos_ast): #Mu in m^3/s^2, pos in m
    body2ast = pos_ast - pos_body
    d = np.linalg.norm(body2ast)     #m
    a = -(mu_body / d**3) * body2ast #m/s^2
    return a, d, body2ast


def tot_a_func(L_bodies, pos_ast, n,*, distances=None, t=None, dt=None):   #tot_a_func(t,earth, L_bodies, asteroid):
    
    a_tot = np.zeros(3)

    for body_name, body in L_bodies.items():
        if t and dt:
            if round(body['t'][n], dt) != round(t, dt):
                raise Exception(f"ERROR: t={t} does not match {body_name}['t'][n]={body['t'][n]} at n={n}")
        
        mu_body = body['attrs']['GM']
        pos_body = body['r'][n]  #unit: m
        a, d_scalar, d_vector = a_func(mu_body, pos_body, pos_ast)

        #if d_scalar <= body['attrs']['radius']:
        #    print(f"Collision detected between asteroid and {body_name} at t={t} (n={n})!")
        #    print(f"Distance: {d_scalar} m\t, as a vector: {d_vector},\tBody radius: {body['attrs']['radius']} m")

        if distances:
            distances[body_name]['scalar'].append(d_scalar)
            distances[body_name]['vector'].append(d_vector.copy())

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


def calculate_points_n_body(L_bodies, r_0, v_0, epochs, *,integrator='integrate_forward_euler', suppress_progress_bar=False):
    #print(f"\n {epochs}")
    #print(f"Calculating points from {start} to {stop}")# in steps of {dt}")
    start_jd = epochs['start']         #unit: julian days
    stop_jd = epochs['stop']           #unit: julian days
    dt_jd = epochs['step'] / 86400     #unit: days
    start = epochs['start'] * 86400    #unit: seconds
    stop = epochs['stop'] * 86400      #unit: seconds
    dt = epochs['step']                #unit: seconds
    #print(f"Calculating points from {start_jd} to {stop_jd} in steps of {dt/3600} h")

    current_jd = start_jd #unit: (julian) days
    t = start_jd * 86400 #unit: seconds
    n = 0
    #r_n = asteroid['r'][0] #initial position
    #v_n = asteroid['v'][0] #initial velocity
    r_n = r_0               #initial position
    v_n = v_0               #initial velocity
    point_list = []
    
    coords_key = 'r'  
    distances = {name: {'scalar': [], 'vector': []} for name in L_bodies}

    #velocity_list = [v_n]
    while current_jd <= stop_jd:
        if not suppress_progress_bar:
            progress_bar(t-start, stop-start, n=n)
        # time n:
        point_list.append(r_n)
        a_n = tot_a_func(L_bodies, r_n, n, distances=distances, t=t)
        if integrator == 'integrate_forward_euler':
            r_next, v_next = integrate_forward_euler(r_n,v_n,a_n,dt) # ...where r_next = r_{n+1}   (and same for v)
        elif integrator == 'integrate_symplectic_euler':
            r_next, v_next = integrate_symplectic_euler(r_n,v_n,a_n,dt) # ...where r_next = r_{n+1}   (and same for v)
        elif integrator == 'integrate_leapfrog':
            r_next, v_next = integrate_leapfrog(r_n,v_n,a_n,dt,n) # ...where r_next = r_{n+1}   (and same for v)
            # -> where v_next is secretly v_{n+0.5}
        
        # time n+1:
        n += 1
        t += dt
        current_jd += dt_jd
        r_n = r_next
        v_n = v_next
        #print("\nend of while loop, n =", n, "jd =", jd, "t =", t)
    return point_list, distances


def calculate_points_n_body_backwards(L_bodies, r_0, v_0, epochs, integrator='integrate_forward_euler'):
    #print(f"Calculating points from {start} to {stop}")# in steps of {dt}")
    start_jd = epochs['start']         #unit: julian days
    stop_jd = epochs['stop']           #unit: julian days
    dt_jd = epochs['step'] / 86400
    start = epochs['start'] * 86400    #unit: seconds
    stop = epochs['stop'] * 86400      #unit: seconds
    dt = epochs['step']                #unit: seconds
    #print(f"Calculating points from {start_jd} to {stop_jd} in steps of {dt/3600} h")

    t = stop #unit: seconds
    n = -1
    #r_n = asteroid['r'][-1] #initial (end) position
    #v_n = asteroid['v'][-1] #initial (end) velocity
    r_n = r_0                #initial (end) position
    v_n = v_0                #initial (end) velocity
    point_list = []
    coords_key = 'r'  # or 'r_geo' if working geocentrically
    distances = {name: {'scalar': [], 'vector': []} for name in L_bodies}
    #velocity_list = [v_n]
    while t >= start:
        progress_bar(stop-t, stop-start, n=n)
        # time n:
        point_list.append(r_n)
        a_n = tot_a_func(L_bodies, r_n, n, distances=distances, t=t)
        if integrator == 'integrate_forward_euler':
            raise NotImplementedError("Forward Euler not implemented for backwards integration.")
            #r_next, v_next = integrate_forward_euler(r_n,v_n,a_n,dt) # ...where r_next = r_{n+1}   (and same for v)
        elif integrator == 'integrate_symplectic_euler':
            raise NotImplementedError("Symplectic Euler not implemented for backwards integration.")
            #r_next, v_next = integrate_symplectic_euler(r_n,v_n,a_n,dt) # ...where r_next = r_{n+1}   (and same for v)
        elif integrator == 'integrate_leapfrog':
            #r_next, v_next = integrate_leapfrog(r_n,v_n,a_n,dt,n) # ...where r_next = r_{n+1}   (and same for v)
            if n == 0: # if it's the first step, we don't know v_{n-0.5}, so we calculate v_{0.5} from v_0, or v_n, instead.
                v_n_half = v_n - a_n * dt/2 # In Math: v_{0.5} = v_0 + a_0 * dt/2
            else:
                v_n_half = v_n - a_n * dt #   In math: v_{n+0.5} = v_{n-0.5} + a_n * dt
            r_next = r_n - v_n_half * dt
            
        #time n+1:
        n -= 1
        t -= dt
        r_n = r_next
        v_n = v_n_half
        #print("\nend of while loop, n =", n, "jd =", jd, "t =", t)
    return point_list, distances


def brute_force_impact_search(L_bodies, asteroid, epochs):
    return # function not operational
    #distances = {name: [] for name in L_bodies.keys()}
    #brute_force_sim_data = {'sim_n': [], 'body': [], 'r_0': [], 'v_0': [], 'index': [], 'd_scalar': [], 'd_vector': [], 'd_2surface': [], 'collision': []}
    body_brute_force_sim_datas = {name: {'index': [], 'd_scalar': [], 'd_vector': [], 'd_2surface': [], 'collision': []} for name in L_bodies}
    #distances = {name: {'scalar': [], 'vector': []} for name in L_bodies}
    brute_force_sim_data = {'sim_n': [], 'r_0': [], 'v_0': [], 'r_mod_idx': [], 'v_mod_idx': [], **body_brute_force_sim_datas}
    R_0 = asteroid['r'][0]
    V_0 = asteroid['v'][0]
    sim_n = 0
    #mod_step = 1e3 # m or m/s
    
    while True:
        if True:
    #for v_mod_idx in range():
        #for r_mod_idx in range():
            max_r_modifier = 100 # m
            r_0 = R_0 + np.random.uniform(-max_r_modifier, max_r_modifier, size=3)  # Adjust position by up to ±100 m
           
            v_0 = np.linalg.norm(V_0) * (V_0 / np.linalg.norm(V_0))  # ensure direction is same as original v_0

            points, distances = calculate_points_n_body(L_bodies, r_0, v_0, epochs, integrator='integrate_leapfrog', suppress_progress_bar=True)
            detect_collision(L_bodies, distances, r_0, v_0, brute_force_sim_data, sim_n)

            message = f"\r{sim_n:>3} ran. Closest approach so far: {min(brute_force_sim_data['Earth']['d_2surface']):.2f} m"
            print(message, end="", file=sys.stdout, flush=True)

            sim_n += 1
                
            if brute_force_sim_data['Earth']['collision'][-1] or brute_force_sim_data['Moon']['collision'][-1]:
                #print(f"\nCollision detected between asteroid and {body_name} at index {i}!")
                #print(distances)
                #print(brute_force_sim_data)
                return points, brute_force_sim_data
            
            #r_0 += np.random.uniform(-1e3, 1e3, size=3)  # Adjust position by up to ±1 km
            #v_0 += np.random.uniform(-1e-3, 1e-3, size=3)  # Adjust velocity by up to ±1 mm/s

            #print("No collision detected, adjusting initial conditions and retrying...")
    sorted_list = sorted(pairs, key=lambda x: x[0])
    
    print("\nNo collision found in brute-force search.")
    return points, brute_force_sim_data

def backwards_impact_search(L_bodies, asteroid, epochs, integrator='integrate_leapfrog'):
    points1, distances1 = calculate_points_n_body(L_bodies, asteroid['r'][0], asteroid['v'][0], epochs, integrator='integrate_leapfrog')
    idx, _ = min(enumerate(distances1['Earth']['scalar']), key=lambda x: x[1])
    r_impact = L_bodies['Earth']['r'][idx] + np.array([0, -L_bodies['Earth']['attrs']['radius']-1000, 0]) # 1km above surface of earth at last epoch
    v_impact = asteroid['v'][idx]
    points, distances = calculate_points_n_body_backwards(L_bodies, r_impact, v_impact, epochs, integrator='integrate_leapfrog')
    brute_force_sim_data = detect_collision(L_bodies, distances, 0, 0)
    return points, distances, brute_force_sim_data


def pingpong_impact_search(L_bodies, asteroid, epochs, integrator='integrate_leapfrog'):
    max_iterations = 100
    tolerance = 1e3  # meters
    iteration = 0
    converged = False

    r_0 = asteroid['r'][0]
    v_0 = asteroid['v'][0]
    point_lists = []

    while iteration < max_iterations and not converged:
        print(f"\nIteration {iteration + 1}: Forward integration")
        
        points_forward, distances_forward = calculate_points_n_body(L_bodies, r_0, v_0, epochs, integrator=integrator)
        point_lists.append(points_forward)
        idx_forward, min_dist_forward = min(enumerate(distances_forward['Earth']['scalar']), key=lambda x: x[1])
        print(f"  Closest approach to Earth at index {idx_forward} with distance {min_dist_forward:.2f} m")

        if min_dist_forward <= L_bodies['Earth']['attrs']['radius']:
            print("Collision detected during forward integration.")
            converged = True
            break

        r_impact = L_bodies['Earth']['r'][idx_forward] + np.array([0, -L_bodies['Earth']['attrs']['radius'] - 1000, 0])  # 1km above surface
        v_impact = asteroid['v'][idx_forward]

        print(f"Iteration {iteration + 1}: Backward integration")

        points_backward, distances_backward = calculate_points_n_body_backwards(L_bodies, r_impact, v_impact, epochs, integrator=integrator)
        point_lists.append(points_backward)
        idx_backward, min_dist_backward = min(enumerate(distances_backward['Earth']['scalar']), key=lambda x: x[1])
        print(f"  Closest approach to Earth at index {idx_backward} with distance {min_dist_backward:.2f} m")

        r_0_new = points_backward[-1]
        v_0_new = v_impact

        delta_r = np.linalg.norm(r_0_new - r_0)
        print(f"  Change in initial position: {delta_r:.2f} m")

        if delta_r < tolerance:
            print("Convergence achieved.")
            converged = True
            r_0, v_0 = r_0_new, v_0_new
            break

        r_0, v_0 = r_0_new, v_0_new
        iteration += 1
        
    if converged:
        return points_forward, distances_forward, point_lists, {'r_0': r_0, 'v_0': v_0, 'iterations': iteration + 1}
    else:
        print("Maximum iterations reached without convergence.")
        return None



def brute_force_2_impact_search(L_bodies, asteroid, epochs, *, LB_n, UB_n, LB, UB, step_size_v=1000):
    #return # function not operational
    #distances = {name: [] for name in L_bodies.keys()}
    #brute_force_sim_data = {'sim_n': [], 'body': [], 'r_0': [], 'v_0': [], 'index': [], 'd_scalar': [], 'd_vector': [], 'd_2surface': [], 'collision': []}
    body_brute_force_sim_data = {name: {'index': [], 'd_scalar': [], 'd_vector': [], 'd_2surface': [], 'collision': []} for name in L_bodies}
    #distances = {name: {'scalar': [], 'vector': []} for name in L_bodies}
    brute_force_sim_data = {'sim_n': [], 'r_0': [], 'v_0': [], 'v_mod_percent': [], **body_brute_force_sim_data}
    r_0 = R_0 = asteroid['r'][0]
    V_0 = asteroid['v'][0] / np.linalg.norm(asteroid['v'][0]) #* 27429  # ensure direction is same as original v_0
    sim_n = 0
    #step_size_v = 1000
    #total_modification_v = 0
    #mod_step = 1e3 # m or m/s
    point_lists = []
    closest_approach = None
    step_size_v = 10000
    #LB = LB_n * step_size_v
    #UB = UB_n * step_size_v

    #for n in range(LB, UB + 1, step_size_v):
    n = -5#LB_n
    while n <= 5:#UB_n:
        #print(n)
        #progress_bar(sim_n, UB_n - LB_n, label=n, suffix=("" if not closest_approach else f"closest approach so far: {closest_approach:,.0f} m".replace(",","'")))

        v_0 = (V_0 / np.linalg.norm(V_0)) * (np.linalg.norm(V_0) + n * step_size_v)
        #percent_modified = np.linalg.norm(v_0 - V_0) / np.linalg.norm(V_0) * 100
        percent_modified = n * step_size_v / np.linalg.norm(V_0) * 100

        points, distances = calculate_points_n_body(L_bodies, r_0, v_0, epochs, integrator='integrate_leapfrog', suppress_progress_bar=True)
        point_lists.append(points)
        
        detect_collision(L_bodies, distances, r_0, v_0, brute_force_sim_data, sim_n)
        brute_force_sim_data['v_mod_percent'].append(percent_modified)

        #message = f"\r{sim_n:>3} ran. Closest approach so far: {min(brute_force_sim_data['Earth']['d_2surface']):.2f} m"
        #print(message, end="", file=sys.stdout, flush=True)
        closest_approach = min(brute_force_sim_data['Earth']['d_2surface'][-1], closest_approach) if closest_approach else brute_force_sim_data['Earth']['d_2surface'][-1]
        sim_n += 1
            
        if brute_force_sim_data['Earth']['collision'][-1] or brute_force_sim_data['Moon']['collision'][-1]:
            print()
            return point_lists, brute_force_sim_data
        
        n += 1
        #r_0 += np.random.uniform(-1e3, 1e3, size=3)  # Adjust position by up to ±1 km
        #v_0 += np.random.uniform(-1e-3, 1e-3, size=3)  # Adjust velocity by up to ±1 mm/s

        #print("No collision detected, adjusting initial conditions and retrying...")
    #sorted_list = sorted(pairs, key=lambda x: x[0])
    
    print("\nNo collision found in brute-force search.")
    return point_lists, brute_force_sim_data


def brute_force_3(L_bodies, asteroid, epochs):
    body_brute_force_sim_data = {name: {'index': [], 'd_scalar': [], 'd_vector': [], 'd_2surface': [], 'collision': []} for name in L_bodies}
    brute_force_sim_data = {'sim_n': [], 'r_0': [], 'v_0': [], 'v_mod_percent': [], **body_brute_force_sim_data}
    R = asteroid['r'][0]
    V = asteroid['v'][0]# / np.linalg.norm(asteroid['v'][0]) #* 27429
    point_lists = []
    sim_n = 0
    for i in range(-5,6):
        sim_n += 1
        interval = i * 1000
        v = V / np.linalg.norm(V) * (np.linalg.norm(V) + interval)
        percent_modified = 0
        points, distances = calculate_points_n_body(L_bodies, R, v, epochs, integrator='integrate_leapfrog', suppress_progress_bar=True)
        point_lists.append(points)
        detect_collision(L_bodies, distances, R, v, brute_force_sim_data, sim_n)
        brute_force_sim_data['v_mod_percent'].append(percent_modified)
    return point_lists, brute_force_sim_data


# OUTPUT, VISUALISATION, and PLOTTING functions
def animated_plot(ast_points, asteroid, L_bodies, L_body_selection, interval_ms=5, center='Sun', max_frames=None, calc2sim_ratio=1, *, axis_unit=1):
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
    
    # Build raw coordinates in meters
    if center == 'Sun':
        body_coords_raw = {name: np.asarray(L_bodies[name]["r"]) for name in L_body_selection}
        asteroid_sim_raw = np.asarray(ast_points)
        asteroid_ephem_raw = np.asarray(asteroid["r"]) 
    elif center == 'Earth':
        body_coords_raw = {name: np.asarray(L_bodies[name]["r_geo"]) for name in L_body_selection}
        asteroid_ephem_raw = np.asarray(asteroid["r_geo"]) 
        # Geocentric simulation: subtract Earth's heliocentric position timewise
        asteroid_sim_raw = np.asarray(ast_points) - np.asarray(L_bodies["Earth"]["r"]) 

    # Scale everything into the same display unit (meters or AU)
    unit_factor = AU if axis_unit == AU else (axis_unit if isinstance(axis_unit, (int, float)) else 1)
    body_coords = {name: coords / unit_factor for name, coords in body_coords_raw.items()}
    asteroid_sim = asteroid_sim_raw / unit_factor
    asteroid_ephem = asteroid_ephem_raw / unit_factor

    date_strings = []
    for jd_val in asteroid["jd"]:
        Y, M, D, h, m, s, ms = to_gregorian(jd_val)
        if ms > 500000:
            s += 1
        date_strings.append(f"{Y:04}/{M:02}/{D:02} {h:02}:{m:02}:{s:02}")

    ratio = max(1, int(np.ceil(calc2sim_ratio)))
    if max_frames is not None:
        if max_frames < 1:
            raise ValueError("max_frames must be a positive integer.")
        raw_lengths = [len(asteroid_sim), len(asteroid_ephem)] + [len(coords) for coords in body_coords.values()]
        required_ratio = max(1, int(np.ceil(max(raw_lengths) / max_frames)))
        ratio = max(ratio, required_ratio)
    if ratio > 1:
        asteroid_sim = asteroid_sim[::ratio]
        asteroid_ephem = asteroid_ephem[::ratio]
        date_strings = date_strings[::ratio]
        body_coords = {name: coords[::ratio] for name, coords in body_coords.items()}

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
    axis_unit_str = "AU" if unit_factor == AU else "meters"
    ax.set_xlabel(f"X ({axis_unit_str})")
    ax.set_ylabel(f"Y ({axis_unit_str})")
    ax.set_zlabel(f"Z ({axis_unit_str})")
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


def static_plot(ast_point_lists, asteroid, L_bodies, L_body_selection, center='Sun',*, ast_labels=None, ast_colors=None):
    # I have tried to put all the customization / config options at the top of this function for easy access.

    ast_ephem_color = "#622F24"
    body_colors = {
        "Sun": "#FDB813",
        "Mercury": "#B5B0A7",
        "Venus": "#C48F65",
        "Earth": "#00B3FF43", # or #2355F7 ; ##00B3FF43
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

    axis_unit = 1#AU # set this to 1 for meters, or AU for astronomical units.

    if not ast_point_lists: # make sure there's at least one asteroid point list
        raise ValueError("ast_point_lists must contain at least one entry.")
    missing = [name for name in L_body_selection if name not in L_bodies]
    if missing: # make sure all bodies specified in the selection are loaded
        raise KeyError(f"Missing bodies in L_bodies: {missing}")

    # set labels for asteroid simulations
    if ast_labels: # manually specified labels in function input
        if len(ast_labels) == len(ast_point_lists): 
            ast_sim_labels = ast_labels
        else:
            raise ValueError("ast_labels length must match ast_point_lists length.")
    else:
        ast_sim_labels = [f"Simulation {i+1}" for i in range(len(ast_point_lists))]
    
    # set colors for asteroid simulations
    if ast_colors: # manually specified colors in function input
        if len(ast_colors) == len(ast_point_lists):
            ast_sim_colors = ast_colors
        else:
            raise ValueError("ast_colors length must match ast_point_lists length.")
    else:
        if len(ast_point_lists) <= 3:
            ast_sim_colors = ["#E84CF7", "#FF9900", "#00851F"]
        else: 
            ast_sim_colors = []
            for i in range(len(ast_point_lists)):
                hue = i / len(ast_point_lists)
                #print(hue)
                ast_sim_colors.append((hue,hue,hue,1))
            

    # Build raw coordinates in meters for consistent scaling
    if center == 'Sun':
        body_coords_raw = {name: np.asarray(L_bodies[name]["r"]) for name in L_body_selection}
        asteroid_ephem_raw = np.asarray(asteroid["r"]) 
        asteroid_sims_raw = [np.asarray(points) for points in ast_point_lists]
    elif center == 'Earth':
        body_coords_raw = {name: np.asarray(L_bodies[name]["r_geo"]) for name in L_body_selection}
        asteroid_ephem_raw = np.asarray(asteroid["r_geo"]) 
        asteroid_sims_raw = [np.asarray(points) - np.asarray(L_bodies['Earth']['r']) for points in ast_point_lists]
    else:
        raise ValueError("center must be 'Sun' or 'Earth'.")

    # Convert to display unit uniformly
    unit_factor = AU if axis_unit == AU else (axis_unit if isinstance(axis_unit, (int, float)) else 1)
    body_coords = {name: coords / unit_factor for name, coords in body_coords_raw.items()}
    asteroid_ephem = asteroid_ephem_raw / unit_factor
    asteroid_sims = [pts / unit_factor for pts in asteroid_sims_raw]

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
    center_vec = ((maxs + mins) / 2)
    span = (max((maxs - mins).max(), 1.0))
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
        ax.plot(coords[:, 0], coords[:, 1], coords[:, 2], "-", color=color, linewidth=body_linewidth, label="_nolegend_")#label=name)
        body_markers[name], = ax.plot([coords[-1, 0]], [coords[-1, 1]], [coords[-1, 2]],
                                      linestyle="None", marker="o", color=color, markersize=marker_sizes[name], label={name if name != 'Sun' else "_nolegend_"})#label="_nolegend_")
        if name == 'Sun':
            body_markers[name], = ax.plot([coords[-1, 0]], [coords[-1, 1]], [coords[-1, 2]],
                                      linestyle="None", marker="o", color=color, markersize=7, label=name)#label="_nolegend_")

    ax.plot(asteroid_ephem[:, 0], asteroid_ephem[:, 1], asteroid_ephem[:, 2],
            "-", color=ast_ephem_color, linewidth=ast_linewidth+0.5,
            label=f"{asteroid['attrs'].get('id', 'Asteroid')} (ephem)")
    ax.plot([asteroid_ephem[-1, 0]], [asteroid_ephem[-1, 1]], [asteroid_ephem[-1, 2]],
            linestyle="None", marker="D", color=ast_ephem_color, markersize=5, label="_nolegend_")

    ax.plot([asteroid_ephem[0, 0]], [asteroid_ephem[0, 1]], [asteroid_ephem[0, 2]],
            linestyle="None", marker="D", color="#ff4242", markersize=5, label="Asteroid start position")


    for idx, asteroid_sim in enumerate(asteroid_sims):
        ast_sim_color = ast_sim_colors[idx]
        #ast_sim_label = ast_sim_labels[idx]
    ax.plot(asteroid_sim[:, 0], asteroid_sim[:, 1], asteroid_sim[:, 2],
                "-", color=ast_sim_color, linewidth=ast_linewidth,
                label=f"{asteroid['attrs'].get('id', 'Asteroid')} ({ast_sim_labels[idx]})")
    ax.plot([asteroid_sim[-1, 0]], [asteroid_sim[-1, 1]], [asteroid_sim[-1, 2]],
                linestyle="None", marker="o", color=ast_sim_color, markersize=4, label="_nolegend_")

    ax.plot([asteroid_ephem[0, 0]], [asteroid_ephem[0, 1]], [asteroid_ephem[0, 2]],
            linestyle="None", marker="D", color="#ff4242", markersize=5, label="Asteroid start position")


    ax.set_xlim(center_vec[0] - half, center_vec[0] + half)
    ax.set_ylim(center_vec[1] - half, center_vec[1] + half)
    ax.set_zlim(center_vec[2] - half/2, center_vec[2] + half/2)
    axis_unit_str = "AU" if axis_unit == AU else "meters"
    ax.set_xlabel(f"X ({axis_unit_str})")
    ax.set_ylabel(f"Y ({axis_unit_str})")
    ax.set_zlabel(f"Z ({axis_unit_str})")
    ax.set_title("3D Orbital Trajectories",loc='left')
    #ax.legend()
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    plt.show(block=True)


def static_plot_faded_minimal(
    ast_point_lists,
    asteroid,
    L_bodies,
    L_body_selection,
    center='Sun',
    *,
    axis_unit=1,
    ast_colors=None,
    body_colors_override=None,
    alpha_min=0.05,
    alpha_max=0.9,
    linewidth=1.2,
    stride=1,
):
    """
    Minimal 3D static plot without axes/grid/planes; shows only trajectories.
    Trails fade: earlier segments are more transparent, newest segments most opaque.

    Parameters
    - ast_point_lists: list of arrays (N_i x 3) asteroid simulation trajectories (meters)
    - asteroid: ephemeris dict as returned by load_s_body_group
    - L_bodies: large bodies dict as returned by load_L_body_group
    - L_body_selection: list of body names to include
    - center: 'Sun' (heliocentric) or 'Earth' (geocentric)
    - axis_unit: 1 (meters) or AU to display in AU
    - ast_colors: optional list of colors for asteroid sims
    - body_colors_override: optional dict name->color to override defaults
    - alpha_min/max: fade range for segment alphas
    - linewidth: segment width
    - stride: subsampling factor for performance (>=1)
    """
    if not ast_point_lists:
        #pass
        raise ValueError("ast_point_lists must contain at least one entry.")
    missing = [name for name in L_body_selection if name not in L_bodies]
    if missing:
        raise KeyError(f"Missing bodies in L_bodies: {missing}")

    # Colors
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
    if body_colors_override:
        body_colors.update(body_colors_override)

    # Asteroid sim colors
    if ast_colors:
        if len(ast_colors) != len(ast_point_lists):
            raise ValueError("ast_colors length must match ast_point_lists length.")
        ast_sim_colors = ast_colors
    else:
        if len(ast_point_lists) <= 3:
            ast_sim_colors = ["#E84CF7", "#FF9900", "#00851F"][: len(ast_point_lists)]
        else:
            ast_sim_colors = []
            for i in range(len(ast_point_lists)):
                hue = i / max(1, len(ast_point_lists))
                ast_sim_colors.append((hue, 0.6 * (1 - hue), 0.9 * hue, 1))

    # Build raw coordinates in meters
    if center == 'Sun':
        body_coords_raw = {name: np.asarray(L_bodies[name]["r"]) for name in L_body_selection}
        asteroid_ephem_raw = np.asarray(asteroid["r"]) 
        asteroid_sims_raw = [np.asarray(points) for points in ast_point_lists]
    elif center == 'Earth':
        body_coords_raw = {name: np.asarray(L_bodies[name]["r_geo"]) for name in L_body_selection}
        asteroid_ephem_raw = np.asarray(asteroid["r_geo"]) 
        asteroid_sims_raw = [np.asarray(points) - np.asarray(L_bodies['Earth']['r']) for points in ast_point_lists]
    else:
        raise ValueError("center must be 'Sun' or 'Earth'.")

    # Convert to display unit uniformly
    unit_factor = AU if axis_unit == AU else (axis_unit if isinstance(axis_unit, (int, float)) else 1)
    body_coords = {name: coords / unit_factor for name, coords in body_coords_raw.items()}
    asteroid_ephem = asteroid_ephem_raw / unit_factor
    asteroid_sims = [pts / unit_factor for pts in asteroid_sims_raw]

    # Compute bounds from all curves
    combined_arrays = [asteroid_ephem] + list(body_coords.values()) + list(asteroid_sims)
    combined = np.vstack([arr for arr in combined_arrays if len(arr) > 0])
    mins = combined.min(axis=0)
    maxs = combined.max(axis=0)
    center_vec = ((maxs + mins) / 2)
    span = max((maxs - mins).max(), 1.0)
    half = span / 2

    # Figure/axes
    fig = plt.figure(figsize=(12, 7.5))
    ax = fig.add_subplot(111, projection="3d")

    # Hide axes/grid/planes
    try:
        ax.set_axis_off()
    except Exception:
        pass
    ax.grid(False)
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        try:
            axis.set_pane_color((1, 1, 1, 0))
        except Exception:
            pass

    # Helper to add faded segments
    from matplotlib.colors import to_rgba

    def add_faded_curve(coords, color, lw=1.0, s=1):
        if coords is None or len(coords) < 2:
            return
        if s > 1:
            coords = coords[::s]
            if len(coords) < 2:
                return
        segs = np.stack([coords[:-1], coords[1:]], axis=1)
        nseg = segs.shape[0]
        a = np.linspace(alpha_min, alpha_max, nseg)
        base = np.array(to_rgba(color))
        cols = np.tile(base, (nseg, 1))
        cols[:, 3] = a
        coll = Line3DCollection(segs, colors=cols, linewidths=lw)
        ax.add_collection3d(coll)

    # Draw bodies
    for name in L_body_selection:
        color = body_colors.get(name, 'red')
        add_faded_curve(body_coords[name], color, lw=linewidth, s=max(1, int(stride)))

    # Draw asteroid ephemeris
    add_faded_curve(asteroid_ephem, "#622F24", lw=linewidth, s=max(1, int(stride)))

    # Draw asteroid sims
    for idx, asteroid_sim in enumerate(asteroid_sims):
        add_faded_curve(asteroid_sim, ast_sim_colors[idx], lw=linewidth, s=max(1, int(stride)))

    # Set equal-ish limits
    ax.set_xlim(center_vec[0] - half, center_vec[0] + half)
    ax.set_ylim(center_vec[1] - half, center_vec[1] + half)
    ax.set_zlim(center_vec[2] - half, center_vec[2] + half)

    # No legend, no labels, just trajectories
    plt.show(block=True)


def table_distance_comparison(asteroid, ast_points, LBodies, LBody_name, supress_print = False):
    AU = 1.495978707e11
    for name, Body in LBodies.items():
        if name == LBody_name:
            break
    print("\nDistance comparison between asteroid ephemerides and simulation:")
    print(f"{len(asteroid['r'])} ephem. ast. ; {len(ast_points)} ast. sim. points ; {len(Body['r'])} {LBody_name} points")
    d_e_ephim_list = []
    d_e_sim_list = []
    if len(ast_points) > 100:
        if supress_print:
            printtable = 'n'
        else:
            printtable = str(input(f"The table will be {len(ast_points)} lines long. Do you want to print it? (y/n): "))
        #print(f" i    d ephimeres-simulation\td ephimeres-earth\td simulation-earth")
    else:
        printtable = 'y'
    print(f" i    d ephimeres-simulation\td ephimeres-earth\td simulation-earth")
    if True:#printtable == 'y':
        for i in range(min(len(Body['r']), len(asteroid['r']), len(ast_points))):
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

    print(f"{min_earth2sim:>15,.0f} m\t{min_earth2ephim:>15,.0f} m\t{difference2earth:>10,.0f} m\t {error2earth:>6.2f}%\t({(min_earth2sim/AU):>15,f} AU\t{(min_earth2ephim/AU):>15,f} AU\t{(difference2earth/AU):>10,f} AU)".replace(",", "'"))
    print(f"{min_surface2sim:>15,.0f} m\t{min_surface2ephim:>15,.0f} m\t{difference2surface:>10,.0f} m\t {error2surface:>6.2f}%\t({(min_surface2sim/AU):>15,f} AU\t{(min_surface2ephim/AU):>15,f} AU\t{(difference2surface/AU):>10,f} AU)".replace(",", "'"))
    idx, datetuple =np.where(d_e_sim_list == min(d_e_sim_list))[0][0],to_gregorian(asteroid['jd'][np.where(d_e_sim_list == min(d_e_sim_list))[0][0]])
    print("Closest approach day:")
    print(f"Calculated: {idx}: {datetuple[0]:04}-{datetuple[1]:02}-{datetuple[2]:02} {datetuple[3]:02}:{datetuple[4]:02}:{datetuple[5]:02} UTC")
    idx, datetuple =np.where(d_e_ephim_list == min(d_e_ephim_list))[0][0],to_gregorian(asteroid['jd'][np.where(d_e_ephim_list == min(d_e_ephim_list))[0][0]])
    print(f"Ephimeris: {idx}: {datetuple[0]:04}-{datetuple[1]:02}-{datetuple[2]:02} {datetuple[3]:02}:{datetuple[4]:02}:{datetuple[5]:02} UTC")


def diagnostics_compare_sim_vs_ephem(asteroid, ast_points, L_bodies, *, center='Sun'):
    """
    Quick diagnostics to check if asteroid simulation points are on the same scale as ephemerides and large bodies.
    - Checks vector norms of first point
    - Compares mean step length
    - Compares bounding boxes
    - For Earth-centered, verifies the geocentric transform used by plotting
    """
    sim = np.asarray(ast_points)
    eph = np.asarray(asteroid['r'] if center == 'Sun' else asteroid['r_geo'])
    bodies = {name: (np.asarray(L_bodies[name]['r'] if center == 'Sun' else L_bodies[name]['r_geo'])) for name in L_bodies}

    report = []
    report.append(f"Sim points: shape={sim.shape}, dtype={sim.dtype}")
    report.append(f"Ephem points: shape={eph.shape}, dtype={eph.dtype}")

    n = min(len(sim), len(eph))
    if n < 2:
        report.append("Not enough points to compare step lengths.")
        print("\n".join(report))
        return
    sim = sim[:n]
    eph = eph[:n]

    # First-point norms
    sim0, eph0 = np.linalg.norm(sim[0]), np.linalg.norm(eph[0])
    scale_ratio0 = (sim0 / eph0) if eph0 != 0 else np.nan
    report.append(f"Norm at index 0: sim={sim0:,.3e} m, eph={eph0:,.3e} m, ratio sim/eph={scale_ratio0:,.6f}")

    # Mean step lengths
    sim_steps = np.linalg.norm(np.diff(sim, axis=0), axis=1)
    eph_steps = np.linalg.norm(np.diff(eph, axis=0), axis=1)
    sim_step_mean = float(np.nanmean(sim_steps))
    eph_step_mean = float(np.nanmean(eph_steps))
    step_ratio = (sim_step_mean / eph_step_mean) if eph_step_mean != 0 else np.nan
    report.append(f"Mean step: sim={sim_step_mean:,.3e} m, eph={eph_step_mean:,.3e} m, ratio={step_ratio:,.6f}")

    # Bounding boxes
    def bbox(arr):
        mi = np.nanmin(arr, axis=0)
        ma = np.nanmax(arr, axis=0)
        span = ma - mi
        return mi, ma, span
    s_mi, s_ma, s_span = bbox(sim)
    e_mi, e_ma, e_span = bbox(eph)
    span_ratio = (np.nanmax(s_span) / np.nanmax(e_span)) if np.nanmax(e_span) != 0 else np.nan
    report.append(f"Span max-axis: sim={np.nanmax(s_span):,.3e} m, eph={np.nanmax(e_span):,.3e} m, ratio={span_ratio:,.6f}")

    # Earth transform check for geocentric
    if center == 'Earth':
        earth_r = np.asarray(L_bodies['Earth']['r'])
        if len(earth_r) >= n:
            sim_geo = (np.asarray(ast_points)[:n] - earth_r[:n])
            diff = np.nanmean(np.linalg.norm(sim_geo - eph, axis=1))
            report.append(f"Mean geocentric transform diff (sim-geo vs eph r_geo): {diff:,.3e} m")

    print("\nDIAGNOSTICS: sim vs ephem\n" + "\n".join(report))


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
    AU = 1.495978707e11  # meters
    NR_error = 1e-13 # error to reach in Newton-Raphson
    # Below, indicate which bodies to fetch from JPL Horizons. These lists can be overwritten in specific simulation setups (if clauses below)
    # Note: In order to calculate geocentric coords, Earth MUST be first in the 'jpl_input_L_bodies' list
    # 1. All planets + Sun + Moon:
    jpl_input_L_bodies = {'Earth': 399, 'Sun': 10, 'Moon': 301, 'Mercury': 199, 'Venus': 299, 'Mars': 499, 'Jupiter': 599, 'Saturn': 699, 'Uranus': 799, 'Neptune': 899}
    # 2. just Earth, Sun, Moon, Jupiter, and Saturn:
    #jpl_input_L_bodies = {'Earth': 399, 'Sun': 10, 'Moon': 301, 'Jupiter': 599, 'Saturn': 699}
    jpl_input_L_bodies = {'Earth': 399, 'Sun': 10, 'Moon': 301, 'Mercury': 199, 'Venus': 299, 'Mars': 499, 'Jupiter': 599, 'Saturn': 699}
    #jpl_input_s_bodies = {'Apophis': 99942} # can support multiple bodies, just remember to call the 'calculate_points_n_body' function in main()


    #simulation_name = "days in 2029"
    #simulation_name = "hours in april 2029"
    #simulation_name = "minutes near april 13 2029"
    #simulation_name = "minutes very near april 13 2029"
    #simulation_name = "hours in 2029 all bodies" #hours in 2029"
    #simulation_name = "now to close approach apophis in h"
    #simulation_name = "now to close approach apophis in 5m"
    #simulation_name = "2028 to oct 2029 in 1m"
    #simulation_name = "Jan to mid 2029 in h"
    #simulation_name = "now to 2040 in 10d"
    simulation_name = "YR4 one year"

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
    elif simulation_name == "hours in 2029 all bodies":#hours in 2029"
        #            Year,MM,DD,hh,mm,ss
        startdate = (2029, 1, 1, 0, 0, 0) 
        stopdate  = (2030, 1, 1, 0, 0, 0)
        step      = 60*60                   #unit: seconds  
    elif simulation_name == "now to close approach apophis in h":
        #            Year,MM,DD,hh,mm,ss
        startdate = (2025, 10, 13, 0, 0, 0) 
        stopdate  = (2029, 4, 15, 0, 0, 0)
        step      = 60 * 60
    elif simulation_name == "now to close approach apophis in 5m":
        #            Year,MM,DD,hh,mm,ss
        startdate = (2025, 10, 13, 0, 0, 0) 
        stopdate  = (2029, 4, 15, 0, 0, 0)
        step      = 60 * 5
    elif simulation_name == "2028 to oct 2029 in 1m":
        #            Year,MM,DD,hh,mm,ss
        startdate = (2028, 1, 1, 0, 0, 0) 
        stopdate  = (2029, 10, 13, 0, 0, 0)
        step      = 60 * 1
    elif simulation_name == "now to 2030 in 5m":
        #            Year,MM,DD,hh,mm,ss
        startdate = (2025, 10, 13, 0, 0, 0) 
        stopdate  = (2030, 1, 1, 0, 0, 0)
        step      = 60 * 5
    elif simulation_name == "Jan to mid 2029 in h":# originally ending on 1. Nov 2029
        #            Year,MM,DD,hh,mm,ss
        startdate = (2029, 1, 1, 0, 0, 0) 
        stopdate  = (2029, 7, 1, 0, 0, 0)
        step      = 60 * 60
    elif simulation_name == "YR4 one year":
        startdate = (2032, 7, 1, 0, 0, 0) 
        stopdate  = (2033, 7, 1, 0, 0, 0)
        step      = 60 * 60
        jpl_input_s_bodies = {'2024YR4': 99942}
    elif simulation_name == "minutes very near april 13 2029":
        #            Year,MM,DD,hh,mm,ss
        startdate = (2029, 4,13, 20, 0, 0) 
        stopdate  = (2029, 4,14, 0, 0, 0)
        step      = 60                      #unit: seconds
    elif simulation_name == "now to 2040 in 10d":
        #            Year,MM,DD,hh,mm,ss
        startdate = (2025, 10, 13, 0, 0, 0) 
        stopdate  = (2040, 1, 1, 0, 0, 0)
        step      = 60 * 60 * 12
    fetch     = True    #fetch new ephemerides from JPL Horizons?  
    
    # END OF USER INPUT
    # start of data fetching and loading
    filename  = f'datapoints-{simulation_name.replace(' ','_')}.h5'         #file to save/load ephemerides
    # 'epochs' will be used in calculation. dates are converted to julian days, and the step is already in seconds
    epochs = {'start':from_gregorian(*startdate), 'stop':from_gregorian(*stopdate), 'step':step}

    estimated_points = int((from_gregorian(*stopdate) - from_gregorian(*startdate)) * 86400 / step)
    print(f"Estimated number of data points to be fetched (per trajectory, total): {estimated_points:,}".replace(",", "'"))
    #90024 line max

    if fetch: # set above. Must be set to True for new simulation parameters
        # both variables below are querys for the JPL Horizons API
        # example formats for step string: '1d' '1h' '10m' '15m' '30s'
        #stepstr = f'{int(step/86400)}d' if step % 86400 == 0 else (f'{int(step/3600)}h' if step % 3600 == 0 else (f'{int(step/60)}m' if step % 60 == 0 else f'{int(step)}s'))
        stepstr = f'{int(step/86400)}d' if step % 86400 == 0 else (f'{int(step/3600)}h' if step % 3600 == 0 else (f'{int(step/60)}m'))# if step % 60 == 0 else f'{int(step)}s'))
        print(f"Step size for JPL query: {stepstr}")
        epochstr = {'start':f'{startdate[0]}-{startdate[1]}-{startdate[2]}', 'stop':f'{stopdate[0]}-{stopdate[1]}-{stopdate[2]}', 'step':stepstr}
        print(f"Epochs for JPL query: {epochstr}")
        #if estimated_points > 90024:
        save_ephemerides_h5       (filename, jpl_input_L_bodies, jpl_input_s_bodies, epochstr)
        #save_ephemerides_h5_chunked(filename, jpl_input_L_bodies, jpl_input_s_bodies, epochstr, estimated_points)
    # load data from file
    L_bodies, s_bodies = load_ephemerides_h5(filename)
    # end of data fetching and loading
    # START OF SIMULATION SPACE (CUSTOMIZABLE)

    # these 2 lines: just to check that all datasets have the same length (if not, then a value is missing somewhere)
    frames = []
    verify_frame(L_bodies=L_bodies, s_bodies=s_bodies, frames=frames)
    
    asteroid = s_bodies['2024YR4']
    

    n_body_points, d = calculate_points_n_body(L_bodies, asteroid['r'][0], asteroid['v'][0], epochs, integrator='integrate_leapfrog')
    static_plot_faded_minimal([n_body_points], asteroid, L_bodies, [name for name in L_bodies], center='Sun', axis_unit=AU, stride=10)
    #print(f"{(min(d['Earth']['scalar'])):,.0f} m from center; {(min(d['Earth']['scalar'])-L_bodies['Earth']['attrs']['radius']):,.0f} m to surface".replace(",", "'"))


    if False: # numerical integrator comparison simulation (Set to True to run)
        asteroid_points1 = list(calculate_points_n_body(L_bodies, asteroid, epochs, integrator='integrate_forward_euler'))
        asteroid_points2 = list(calculate_points_n_body(L_bodies, asteroid, epochs, integrator='integrate_symplectic_euler'))
        asteroid_points3 = list(calculate_points_n_body(L_bodies, asteroid, epochs, integrator='integrate_leapfrog'))
        print(f"distances to ephimeris (forward-/symplectic Euler and leapfrog)\n{get_distances(asteroid, ast_points=asteroid_points1)[-1]:,}\t{get_distances(asteroid, ast_points=asteroid_points2)[-1]:,}\t{get_distances(asteroid, ast_points=asteroid_points3)[-1]:,}\n{get_distances(asteroid, ast_points=asteroid_points1)[-1] / get_distances(asteroid, ast_points=asteroid_points3)[-1]:,.3f} x Leapfrog\t{get_distances(asteroid, ast_points=asteroid_points2)[-1] / get_distances(asteroid, ast_points=asteroid_points3)[-1]:,.3f} x Leapfrog".replace(",", "'"))
        static_plot([asteroid_points1,asteroid_points2,asteroid_points3], asteroid, L_bodies, ['Sun','Earth'], center='Sun')

    if False: # forward and backward simulation to compare
        asteroid_points, d = calculate_points_n_body          (L_bodies, asteroid['r'][0], asteroid['v'][0], epochs, integrator='integrate_leapfrog')
        backward_points, d = calculate_points_n_body_backwards(L_bodies, asteroid['r'][-1], asteroid['v'][-1], epochs, integrator='integrate_leapfrog')

    if False: # backwards impact search
        # the aim here is(was) to run simulation normally to find closest approach date, then run simulation backwards from near earth's position on that date to obtain new starting values
        # result: the new starting values are far off, and the value to set the velocity to is ambiguous.
        # -> operational, but inaccurate/irrelevant function
        asteroid_points, distances, brute_force_sim_data = backwards_impact_search(L_bodies, asteroid, epochs, integrator='integrate_leapfrog')
        print("\nClose approach list:")
        for key, values in brute_force_sim_data.items():
            print(f"{key}: {values}")
    
    if False: # search for impact trajectories by brute force
        # self explanatory; the function keeps running simulations until a collision
        # result: I wasn't able to figure out a method or algorithm to set the starting values, since the 'inputs' sum up to 6 degrees of freedom
        # -> unoperational as is, lacking a sensible method to set starting values
        impactpoints, closeapproachlist = brute_force_impact_search(L_bodies, asteroid, epochs)
        print("\nClose approach list:")
        for key, values in closeapproachlist.items():
            print(f"{key}: {values}")

    if False: # bounce iteratively between forward and backward trajectory calculation
        # idea was to use the forward simulations to determine the distances at close approaches, and backward simulations to redefine the starting values
        # result is confusing...
        points_forward, distances_forward, point_lists, _ = pingpong_impact_search(L_bodies, asteroid, epochs, integrator='integrate_leapfrog')
        static_plot(point_lists, asteroid, L_bodies, ['Sun','Earth'], center='Sun')

    if False:
        pointlists = []
        r_0_new = asteroid['r'][0]
        v_0_new = asteroid['v'][0]
        n = 0
        while True:
            n += 1
            print(f"\nIteration {n}:")
            print(f"Starting position: {r_0_new}, starting velocity: {v_0_new}")
            print(f"Difference from initial starting position: {np.linalg.norm(r_0_new - asteroid['r'][0])}, starting velocity: {np.linalg.norm(v_0_new - asteroid['v'][0])}")
            r_0 = r_0_new
            v_0 = v_0_new
            asteroid_points, distances = calculate_points_n_body(L_bodies, r_0, v_0, epochs, integrator='integrate_leapfrog', suppress_progress_bar=True)
            pointlists.append(asteroid_points)
            idx, _ = min(enumerate(distances['Earth']['scalar']), key=lambda x: x[1])
            vector2earth = distances['Earth']['vector'][idx]
            scalar2earth = distances['Earth']['scalar'][idx]
            radius = L_bodies['Earth']['attrs']['radius']
            print(f"Earth distance vector at closest approach: {vector2earth}")
            print(f"Closest approach to Earth at index {idx}, date {to_gregorian(asteroid['jd'][idx])}, distance {scalar2earth:,.0f} m or {scalar2earth - radius:,.0f} m from surface".replace(",", "'"))
            if scalar2earth < radius:
                print("WARNING: Impact with Earth predicted!")
                break
            if scalar2earth > 2 * AU:
                print("Missed Earth by a wide margin, stopping iterations.")
                break

            r_0_new = r_0 - vector2earth * 0.5
            #v_0_new = v_0

    if False: # brute force 2.0
        #control_points = 
        #LB_n = 800
        #UB_n = 1000
        if True:
            step_size_v = 1
            LB = 40
            UB = 50
        if False:
            step_size_v = 10000
            LB = -50000
            UB = 50000
        LB_n = int(LB / step_size_v)
        UB_n = int(UB / step_size_v)
        #point_lists, sim_results = brute_force_2_impact_search(L_bodies, asteroid, epochs, LB_n=LB_n, UB_n=(UB_n+1), step_size_v=step_size_v)
        #point_lists, sim_results = brute_force_2_impact_search(L_bodies, asteroid, epochs, LB=LB, UB=UB, LB_n=LB_n, UB_n=UB_n, step_size_v=step_size_v)
        point_lists, sim_results = brute_force_3(L_bodies, asteroid, epochs)
        
        
        n_body_points, d = calculate_points_n_body(L_bodies, asteroid['r'][0], asteroid['v'][0], epochs, integrator='integrate_leapfrog')
        
        order = np.argsort(sim_results['Earth']['d_2surface'])

        def apply_order(value):
            if isinstance(value, list):
                return [value[i] for i in order]
            if isinstance(value, dict):
                return {k: apply_order(v) for k, v in value.items()}
            return value

        sim_results_sorted = {k: apply_order(v) for k, v in sim_results.items()}
        d2surface = sim_results_sorted['Earth']['d_2surface']
        vmods = sim_results_sorted['v_mod_percent']
        collisions = sim_results_sorted['Earth']['collision']
        v_0_values = sim_results_sorted['v_0']
        num_results = min(10, len(d2surface), len(vmods), len(collisions))
        print(f"\nReference simulation minimum distance to Earth (surface): {(min(d['Earth']['scalar'])-L_bodies['Earth']['attrs']['radius']):,.0f} m \tv0 = {(np.linalg.norm(asteroid['v'][0])):,.1f}")#.replace(",", "'"))
        #print(np.linalg.norm(asteroid['r'][0]))
        if num_results == 0:
            print("Closest approaches: no results available.")
        else:
            print("Closest approaches:\nOrder by distance, Index(original, with respect to R0, n*stepsize), Distance to surface, percent change in velocity, Collision")
            for i in range(num_results):
                original_idx = order[i]
                print(f"{i+1:>2}. ({original_idx:>2} ; {(original_idx+LB):>2} ; {((original_idx+LB)*step_size_v):>7.3f}):\t{d2surface[i]:,.0f} m, \t{vmods[i]:>8,.4f} % v0, \t{collisions[i]}\t v0 = {(np.linalg.norm(v_0_values[i])):,.1f}".replace(",", "'"))
            #{to_gregorian(sim_results_sorted[i]['Earth']['min_index'])}".replace(",", "'"))

        #static_plot([n_body_points, point_lists[0]], asteroid, L_bodies, ['Earth'], center='Earth', ast_labels=[f"Trial {i+1}" for i in range(len(point_lists))])#, ast_colors=["#E84CF7", "#FF9900", "#00851F", "#36B110", "#000000"])
        static_plot([n_body_points, *point_lists], asteroid, L_bodies, ['Earth'], center='Sun', ast_labels=["Original parameters",*(f"Trial {i+1}" for i in range(len(point_lists)))])#, ast_colors=["#E84CF7", "#FF9900", "#00851F", "#36B110", "#000000"])


    if False: # kepler vs n-body comparison
        n_body_points, d = calculate_points_n_body(L_bodies, asteroid['r'][0], asteroid['v'][0], epochs, integrator='integrate_leapfrog')
        #print(f"   {asteroid['attrs']['id']}   \n")
        #print(asteroid['attrs'])
        orbital_elements = fetch_constants(asteroid['attrs']['id'])
        #kepler_points, theta_L, r_list = calculate_points_kepler(t_0=epochs['start']*86400, t_max=epochs['stop']*86400, t_delta=epochs['step']*86400, t_p=asteroid['attrs']['t_p'], T=asteroid['attrs']['T'], a=asteroid['attrs']['a_axis'], e=asteroid['attrs']['e'], theta_0=asteroid['attrs']['theta_0'], omega=asteroid['attrs']['omega'], i=asteroid['attrs']['I'], Omega=asteroid['attrs']['Omega'])
        # 250.1024
        if epochs['start'] == from_gregorian(2029,1,1,0,0,0):
            kepler_points, theta_L, r_list = calculate_points_kepler(t_0=epochs['start']*86400, t_max=epochs['stop']*86400, t_delta=epochs['step'], t_p=orbital_elements['t_p'], T=orbital_elements['T'], a=orbital_elements['a_axis'], e=orbital_elements['e'], theta_0=orbital_elements['theta_0'], omega=orbital_elements['omega'], i=orbital_elements['I'], Omega=orbital_elements['Omega'])
        elif epochs['start'] == from_gregorian(2025,10,13,0,0,0):
            kepler_points, theta_L, r_list = calculate_points_kepler(t_0=epochs['start']*86400, t_max=epochs['stop']*86400, t_delta=epochs['step'], t_p=orbital_elements['t_p'], T=orbital_elements['T'], a=orbital_elements['a_axis'], e=orbital_elements['e'], theta_0=np.deg2rad(248.0594), omega=orbital_elements['omega'], i=orbital_elements['I'], Omega=orbital_elements['Omega'])
        
        print(len(kepler_points))
        print(len(n_body_points))
        #print(kepler_points)
        #print(n_body_points)
        print(np.asarray(kepler_points).shape)        # (N, 3) -> 2D
        print(np.asarray([kepler_points, n_body_points]).shape)  # (2, N, 3) -> 3D
        table_distance_comparison(asteroid, kepler_points, L_bodies, 'Earth', supress_print=True)
        table_distance_comparison(asteroid, n_body_points, L_bodies, 'Earth', supress_print=True)
        static_plot([n_body_points,kepler_points], asteroid, L_bodies, ['Sun','Earth'], center='Sun', ast_labels=['n-body','kepler'], ast_colors=["#00FF0D","#FF9900"])
        #_anim = animated_plot([kepler_points, n_body_points], asteroid, L_bodies, ['Earth', 'Moon','Sun'], interval_ms=1, center='Sun',calc2sim_ratio=1)

    
    #backward_points, d = calculate_points_n_body_backwards(L_bodies, asteroid['r'][-1], asteroid['v'][-1], epochs, integrator='integrate_leapfrog')


    #verify_frame(ast_points=asteroid_points, frames=frames) # once again just a check function

    #   PRINTED TABLES
    #table_distance_comparison(asteroid, n_body_points, L_bodies, 'Earth', supress_print=True)
    #table_distance_comparison(asteroid, n_body_points, L_bodies, 'Moon', supress_print=True)

    #   ANIMATED PLOTS
    #   - the list with body names determines which non-asteroid bodies to include/display in the animation
    #   - 'center' variable determines the reference/origin body 'Sun' for heliocentric, 'Earth' for geocentric
    #_anim = animated_plot(asteroid_points, asteroid, L_bodies, ['Earth', 'Moon','Sun'], interval_ms=5, center='Earth')
    #_anim = animated_plot(n_body_points, asteroid, L_bodies, ['Earth', 'Moon','Sun'], interval_ms=1, center='Sun',calc2sim_ratio=100)

    #   STATIC PLOTS
    #   - similar input as animated plot, BUT:
    #   - the first argument is a LIST of asteroid point lists, to allow comparison of multiple integrators. 
    #   - Even if you only use one asteroid point list, make sure to put it in a list.
    #static_plot([asteroid_points], asteroid, L_bodies, ['Earth', 'Moon'], center='Earth')
    #static_plot([n_body_points], asteroid, L_bodies, ['Earth', 'Moon', 'Sun'], center='Sun')
    #static_plot([asteroid_points,backward_points], asteroid, L_bodies, ['Sun','Earth'], center='Sun', ast_labels=['Normal leapfrog','backward simulation'], ast_colors=["#36B110",'#FF9900'])

main()
#explore_hdf5_file('datapoints.h5') #debug