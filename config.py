from dataclasses import dataclass, field
from pathlib import Path
import os
import numpy as np


@dataclass(frozen=False)
class Config():

    '''
    This class holds all necessary hardcoded variables and paths needed in the various scripts of this repository
    frozen=True makes the dataclass immutable, so that the values cannot be changed after initialization.
    The User should input their own specified values below:
    '''

    # --- CAMERA PARAMETERS ---
    fps:float = 29.97 #frames per second

    # --- OPTICAL FLOW PARAMETERS ---
    spacing:int = 5 # number of frames to calculate optical flow over. Ex: a = frame0, b = frame4. spacing -> b-a = 5. This helps stabilize the optical flow computation given a high fps.

    # --- PLOTTING PARAMETERS ---
    speed_bin_width:float = 0.2 #speed bin width in m/s

    # --- PHYSICAL CONSTANTS
    g = 9.81 # gravitational acceleration in m/s**2
    rho = 1025 #density of seawater in kg/m**3
    b = 7e-5 # breaking parameter - unit conversion from statistical values to energy dissipation rate. Here we use the open ocean estimation from Gemmrich et al 2008
    alpha = 0.80 # ratio of breaking wave speed to the underlying phase speed: cbr / c. Lab/modeling studies have found that this value can be [0.7, 0.9]. Here we use 0.85 from Akawaase et al 2025.

    # --- CONTOUR FILTERING PARAMETERS ---
    area_thresh = 10 #minimum area in pixels that a contour must be
    #TODO: add the other thresholds here

    # --- DIRECTORIES ---
    root:Path = Path('/mnt/d/Wave_Breaking') #USER INPUT: working directory for data
    unfiltered_contour_directory:Path = field(init=False)
    filtered_contour_directory:Path = field(init=False)
    figure_directory:Path = field(init=False)
    optical_flow_directory:Path = field(init=False)
    image_product_directory:Path = field(init=False)
    raw_image_directory:Path = field(init=False)
    rectified_images_directory:Path = field(init=False)
    whitecap_flow_directory:Path = field(init=False)
    drone_product_directory:Path = field(init=False)

    def __post_init__(self):
        self.root = Path(self.root)
        self.unfiltered_contour_directory = self.root / 'unfiltered_contours'
        self.filtered_contour_directory = self.root / 'filtered_contours'
        self.figure_directory = self.root / 'figs'
        self.optical_flow_directory = self.root / 'optical_flow'
        self.image_product_directory = self.root / 'image_products'
        self.raw_image_directory = self.image_product_directory / 'raw_images'
        self.rectified_images_directory = self.image_product_directory / 'rectified_images'
        self.whitecap_flow_directory = self.image_product_directory / 'whitecap_flow'
        self.drone_product_directory = self.root / 'drone_products'

        # --- DRONE PARAMETERS ---
        self.drone_video_date_string = '20171791102' #USER INPUT: drone date string, used to organize the data under
        drone = np.load(self.drone_product_directory / f'{self.drone_video_date_string}_metadata.npy', allow_pickle=True).item() #load the drone video metadata
        self.gsd = drone['dx']['Value'].item()  #ground sampling distance - exists in these files under dx and dy, which are the same value - this needs to be determined if unavailable




