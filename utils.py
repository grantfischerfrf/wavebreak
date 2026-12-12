import numpy as np
import cv2
import glob
import os
import re
from tqdm import tqdm
import json
import pickle
from PIL import Image
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

from scipy.interpolate import RegularGridInterpolator as reg_interp
from config import Config


def numerical_sort(string):

    parts = re.split(r'(\d+)', string)
    return [int(part) if part.isdigit() else part for part in parts]


def clip_images(images, x_min, x_max, y_min, y_max):
    clipped = images[:, y_min:y_max, x_min:x_max]
    return clipped

def loadContours(path):
    with open(path, 'rb') as f:
        contour_list = pickle.load(f)
    return contour_list


def triangle_threshold_1d(hist):
    """
    Finds the optimal threshold split point of a 1D histogram using the Triangle Method.

    Parameters:
        hist (array-like): Pre-computed 1D histogram (counts/frequencies).
    Returns:
        int: The optimal index (bin number) to split the histogram.
    """
    hist = np.asarray(hist, dtype=np.float64).flatten()
    num_bins = len(hist)  #FIXME: add good comments to this code

    # 1. Find the peak of the histogram
    peak_idx = np.argmax(hist)
    peak_val = hist[peak_idx]

    # 2. Find the non-zero boundaries of the histogram to locate the furthest extreme
    non_zero_indices = np.where(hist > 0)[0]
    if len(non_zero_indices) == 0:
        return 0

    min_idx = non_zero_indices[0]
    max_idx = non_zero_indices[-1]

    # 3. Determine if the long tail is to the left or right of the peak
    # and set up the boundary anchor point (extreme_idx)
    if (peak_idx - min_idx) > (max_idx - peak_idx):
        # Long tail is on the left
        extreme_idx = min_idx
        search_range = range(extreme_idx, peak_idx)
    else:
        # Long tail is on the right
        extreme_idx = max_idx
        search_range = range(peak_idx + 1, extreme_idx + 1)

    # 4. Define the line equation parameters between the peak and the extreme end
    # Line vector from peak to extreme
    x1, y1 = peak_idx, peak_val
    x2, y2 = extreme_idx, hist[extreme_idx]

    # Standard line form coefficients: Ax + By + C = 0
    A = y1 - y2
    B = x2 - x1
    C = x1 * y2 - x2 * y1
    norm = np.sqrt(A ** 2 + B ** 2)

    # 5. Search for the bin index that maximizes the perpendicular distance to the line
    max_dist = -1
    best_split_idx = peak_idx

    for x in search_range:
        y = hist[x]
        # Perpendicular distance formula from point (x, y) to line Ax + By + C = 0
        dist = abs(A * x + B * y + C) / norm
        if dist > max_dist:
            max_dist = dist
            best_split_idx = x

    return best_split_idx


def get_mask(frame, erode_px=15):

    #mask the dark border around the rectified image so that it does not contaminate the contour detection
    h, w = frame.shape #get the frame dimensions

    # flood fill from all 4 corners to capture the connected black padding
    padding = np.zeros((h, w), dtype=np.uint8)  #holds the flood filled padding across all seed corners

    ff_img = frame.copy()  #copy the frame to flood fill on so the in place modification does not affect the original array
    seeds = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)] #corners of the image (row, col) format
    for seed in seeds:
        # skip corners that are already marked
        if padding[seed] == 0:  #if a corner has not been already captured by a previous flood fill, skip it
            temp_flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)  #output mask to flood fill, must be 2px larger on height and width by documentation
            cv2.floodFill(
                ff_img.copy(), temp_flood_mask, seedPoint=(seed[1], seed[0]),
                newVal=255, loDiff=0, upDiff=0,  # exact-match flood - fill only goes to exact matches of the seed (0 - black here)
                flags=8 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)  #count the diagonal neighbors - write result to the flood mask only - dont alter the original image
            )
            padding = cv2.bitwise_or(padding, temp_flood_mask[1:-1, 1:-1])
            # temp_flood_mask comes back as the padded (h+2, w+2) size with fill values of 1,
            # so [1:-1, 1:-1] crops back to the original (h, w) frame size
            # bitwise or allows the running total, so all 4 corners' padding
            # regions accumulate into one combined mask

    # valid footprint = everything not flood-filled padding
    valid_mask = cv2.bitwise_not(padding)
    # invert: padding pixels (255) become 0 (invalid), everything else becomes 255 (valid image content)

    # shrink inward to exclude the blurred rectification edge zone
    if erode_px > 0:
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
        valid_mask = cv2.erode(valid_mask, erode_kernel)
        # build a circular structuring element sized so erosion pulls the mask boundary
        # inward by erode_px pixels on each side

    return valid_mask


def warp_mask(mask, dx, dy):
    """Shift a binary mask forward by per-pixel displacement (dx, dy) in pixels."""
    h, w = mask.shape
    x_coords, y_coords = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (x_coords + dx).astype(np.float32)
    map_y = (y_coords + dy).astype(np.float32)
    return cv2.remap(mask, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def load_opticalFlow(optical_flow_dir, chunk_idx):
    #loads the vx, vy, shape optical flow memmap output for a given directory and chunk index and particular frame in the memmap
    vx_path = os.path.join(optical_flow_dir, f'vx_{chunk_idx:04d}.dat')  # path to optical flow x velocities
    vy_path = os.path.join(optical_flow_dir, f'vy_{chunk_idx:04d}.dat')  # path to y velocities
    shape = tuple(np.load(os.path.join(optical_flow_dir, f'flow_shape_{chunk_idx:04d}.npy')))  # path to the shape of the memory maps
    vx = np.memmap(vx_path, dtype='float32', mode='r', shape=shape) # in relative units of pixels/frame
    vy = np.memmap(vy_path, dtype='float32', mode='r', shape=shape)

    return vx, vy, shape


def relativeVel_2_metricVel(vx, vy, fps, spatial_res, spacing):
    '''convert relative optical flow output to metric units in m/s'''

    dt = spacing / fps

    cx = vx * spatial_res / dt
    cy = vy * spatial_res / dt

    cx = np.nan_to_num(cx, copy=True, nan=0.0, posinf=None, neginf=None)
    cy = np.nan_to_num(cy, copy=True, nan=0.0, posinf=None, neginf=None)

    return cx, cy


def find_knee(hist, sigma=5):
    # find where histogram drops off from the spike - sigma is the sliding window size that the variance is calculated over.
    threshold = 0.01 * hist.max()
    t_min = np.argmax(hist < threshold)

    t_values = range(t_min, len(hist) - sigma)
    ratios = []

    for t in t_values:
        left = hist[
               t - sigma:t]  # checks the variance from bins left and right from a point. At the knee point, the ratio in left and right variance spikes
        right = hist[t:t + sigma]

        if len(left) > 1 and len(right) > 1:
            var_left = np.var(left)
            var_right = np.var(right)

            if var_right > 0:
                ratios.append(var_left / var_right)
            else:
                ratios.append(0)  # guard against divide by 0
        else:
            ratios.append(0)

    T = t_values[np.argmax(ratios)]
    return T, ratios



def load_chunk(save_dir, chunk_index):
    meta_path = os.path.join(save_dir, f'rectified_chunk_{chunk_index:04d}_meta.json')
    with open(meta_path) as f:
        meta = json.load(f)

    memmap_path = os.path.join(save_dir, f'rectified_chunk_{chunk_index:04d}.dat')
    arr = np.memmap(memmap_path, dtype=meta['dtype'], mode='r',
                     shape=tuple(meta['memmap_shape']))
    return arr, meta


def uv2XYZ(intrinsics, extrinsics, uv_points, z_ground=0):
    """
    Back-projects UV pixel coordinates to world XYZ at a known ground elevation

    intrinsics  : 1x11 array [nx, ny, ccx, ccy, fcx, fcy, k1, k2, k3, p1, p2]
    extrinsics  : 1x6  array [x, y, z, azimuth, tilt, swing]
    uv_points   : Nx2  array of (U, V) pixel coordinates
    z_ground    : ground plane elevation (default 0 MSL)

    returns     : Nx2 array of (easting, northing) world coordinates
    """
    K, R, IC, P, C = intrinsicsExtrinsics2P(intrinsics, extrinsics)

    cam_pos = np.array([extrinsics[0], extrinsics[1], extrinsics[2]])  # camera XYZ in world

    world_points = []
    for (u, v) in uv_points:
        # Homogeneous pixel coordinate
        uv_h = np.array([u, v, 1.0])

        # Back-project: ray direction in world coords
        # P = K @ R @ IC, so K_inv @ R_inv un-rotates the pixel ray into world space
        K = np.array(K)
        ray_cam = np.linalg.inv(K) @ uv_h  # ray in camera frame (normalized)
        ray_world = R.T @ ray_cam  # rotate to world frame

        # Intersect ray with ground plane: cam_pos + t * ray_world, solve for z = z_ground
        # t = (z_ground - cam_z) / ray_world[2]
        t = (z_ground - cam_pos[2]) / ray_world[2]
        ground_pt = cam_pos + t * ray_world

        world_points.append(ground_pt[:2])  # easting, northing

    return np.array(world_points)


def xyz2DistUV(intrinsics, extrinsics, xyz):
    '''
    Converts XYZ world coordinates to UV image coordinates
    :param intrinsics: 1x11 array of camera intrinsics
    :param extrinsics: 1x6 array of camera extrinsics
    :param xyz: nx3 array of world coordinates

    :return:
        Ud: array of distorted U image coordinates
        Vd: array of distorted V image coordinates
    '''

    K, R, IC, P, C = intrinsicsExtrinsics2P(intrinsics, extrinsics)

    xyz_transpose = xyz.conj().transpose()
    ones = np.ones((1, xyz.shape[0]))
    xyz_aug = np.vstack((xyz_transpose, ones))
    UV = P @ xyz_aug

    UV = UV / np.tile(UV[2, :], (3, 1))

    U = UV[0, :]
    V = UV[1, :]

    Ud, Vd, flag = distortUV(U, V, intrinsics)

    #reshape ud and vd to a grid shape if you want them as a grid

    # flag negative z values
    xyzC = R @ (IC @ xyz_aug)
    bind = np.where(xyzC[2, :] <= 0)
    flag[bind] = 0

    #UVd = np.vstack((Ud, Vd))

    # return Ud * flag, Vd * flag
    return Ud, Vd


def intrinsicsExtrinsics2P(intrinsics, extrinsics):

    #create K matrix
    fx = intrinsics[4]
    fy = intrinsics[5]
    c0U = intrinsics[2]
    c0V = intrinsics[3]

    K = [[-fx, 0, c0U], [0, -fy, c0V], [0, 0, 1]]

    #create R matrix
    azimuth = extrinsics[3]
    tilt = extrinsics[4]
    swing = extrinsics[5]

    R = Angles2R(azimuth, tilt, swing)

    #create IC matrix
    x = extrinsics[0]
    y = extrinsics[1]
    z = extrinsics[2]

    I = np.identity(3)
    C = np.array([-x, -y, -z])
    C = C.conj().transpose()
    IC = np.column_stack((I,C))

    #create P matrix
    P = K @ R @ IC
    #normalize for homogenous coordinates
    P = P/P[-1][-1]

    return K, R, IC, P, C


def Angles2R(azimuth, tilt, swing):

    #initialize empty array to create R matrix
    R = np.empty((3,3))

    R[0][0] = -np.cos(azimuth) * np.cos(swing) - np.sin(azimuth) * np.cos(tilt) * np.sin(swing)
    R[0][1] = np.cos(swing) * np.sin(azimuth) - np.sin(swing) * np.cos(tilt) * np.cos(azimuth)
    R[0][2] = -np.sin(swing) * np.sin(tilt)
    R[1][0] = -np.sin(swing) * np.cos(azimuth) + np.cos(swing) * np.cos(tilt) * np.sin(azimuth)
    R[1][1] = np.sin(swing) * np.sin(azimuth) + np.cos(swing) * np.cos(tilt) * np.cos(azimuth)
    R[1][2] = np.cos(swing) * np.sin(tilt)
    R[2][0] = np.sin(tilt) * np.sin(azimuth)
    R[2][1] = np.sin(tilt) * np.cos(azimuth)
    R[2][2] = -np.cos(tilt)

    return R


def distortUV(U, V, intrinsics):

    # assign coefficients
    NU = intrinsics[0]
    NV = intrinsics[1]
    c0U = intrinsics[2]
    c0V = intrinsics[3]
    fx = intrinsics[4]
    fy = intrinsics[5]
    d1 = intrinsics[6]
    d2 = intrinsics[7]
    d3 = intrinsics[8]
    t1 = intrinsics[9]
    t2 = intrinsics[10]

    # calculate distorted coordinates
    # normalize distances
    x = (U - c0U) / fx
    y = (V - c0V) / fy

    # radial distortion
    r2 = x * x + y * y
    fr = 1.0 + d1 * r2 + d2 * (r2 * r2) + d3 * (r2 * (r2 * r2))

    #Tangential distortion
    dx = 2.0 * t1 * x * y + t2 * (r2 + 2.0 * x * x)
    dy = t1 * (r2 + 2.0 * y * y) + 2.0 * t2 * x * y

    #apply correction, answer in chip pixel units
    xd = x * fr + dx
    yd = y * fr + dy
    Ud = xd * fx + c0U
    Vd = yd * fy + c0V

    #determine if points are within image
    #initialize flag that all are acceptable (negative coordinates)
    mask = (Ud < 0) | (Ud > NU) | (Vd < 0) | (Vd > NV)
    Ud[mask] = 0
    Vd[mask] = 0

    #determine if tangential distortion is within range
    #find maximum possible tangential distortion at corners
    Um = np.array((0, 0, NU, NU))
    Vm = np.array((0, NV, NV, 0))

    #normalization
    xm = (Um - c0U) / fx
    ym = (Vm - c0V) / fy
    r2m = xm * xm + ym * ym

    #tangential distortion
    dxm = 2.0 * t1 * xm * ym + t2 * (r2m + 2.0 * xm * xm)
    dym = t1 * (r2m + 2.0 * ym * ym) + 2.0 * t2 * xm * ym

    #find values larger than x and y limits
    flag = np.ones_like(Ud)
    flag[np.where(np.abs(dy) > np.max(np.abs(dym)))] = 0.0
    flag[np.where(np.abs(dx) > np.max(np.abs(dxm)))] = 0.0

    return Ud, Vd, flag


def getPixels(image, Ud, Vd, s, method='nearest'):

    """
    Pulls rgb or gray pixel intensities from image at specified
    pixel locations corresponding to X,Y coordinates calculated in either
    xyz2DistUV or dlt2UV.

    Args:
        image (ndarray): image where pixels will be taken from
        Ud: Nx1 vector of distorted U coordinates for N points
        Vd: Nx1 vector of distorted V coordinates for N points
        s: shape of output image

    Returns:
        ir (ndarray): pixel intensities

    """

    # Use regular grid interpolator to grab points
    im_s = image.shape
    if len(im_s) > 2:
        ir = np.full((s[0], s[1], im_s[2]), np.nan)
        for i in range(im_s[2]):
            rgi = reg_interp(
                (np.arange(0, image.shape[0]), np.arange(0, image.shape[1])),
                image[:, :, i],
                method=method,  #TODO: this can potentially smear pixel intensities and make it hard to do image processing for breaking waves
                bounds_error=False,
                fill_value=np.nan,
            )
            ir[:, :, i] = rgi((Vd, Ud))
    else:
        ir = np.full((s[0], s[1], 1), np.nan)
        rgi = reg_interp(
            (np.arange(0, image.shape[0]), np.arange(0, image.shape[1])),
            image,
            method=method,
            bounds_error=False,
            fill_value=np.nan,
        )
        ir[:, :, 0] = rgi((Vd, Ud))

    # Mask out values out of range
    with np.errstate(invalid="ignore"):
        mask_u = np.logical_or(Ud <= 1, Ud >= image.shape[1])
        mask_v = np.logical_or(Vd <= 1, Vd >= image.shape[0])
    mask = np.logical_or(mask_u, mask_v)
    if len(im_s) > 2:
        ir[mask, :] = np.nan
    else:
        ir[mask] = np.nan

    return ir


def create_gif(plot_dir, temp_dir, name, image_files_prefix=None, fps=2, mp4=False):

    if not mp4:
        # gif_filename = f"{year}{month}{day}_{camera}_{name}.gif"
        gif_filename = f'{name}.gif'
        gif_path = os.path.join(plot_dir, gif_filename)

        # Collect and sort image files
        if image_files_prefix is not None:
            images = sorted(glob.glob(os.path.join(temp_dir, image_files_prefix + '*.png')), key=numerical_sort)
        else:
            images = sorted(glob.glob(os.path.join(temp_dir, '*.png')), key=numerical_sort)

        imgs = [Image.open(img_file) for img_file in images]

        # Save GIF
        imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
        print(f"GIF saved to {gif_path}")

        # Save the last frame as PNG
        # last_frame_filename = f"{year}{month}{day}_{camera}_{name}_last_frame.png"
        # last_frame_filename = f'{name}_last_frame.png'
        # last_frame_path = os.path.join(plot_dir, last_frame_filename)
        # imgs[-1].save(last_frame_path)
        # print(f"Last frame saved as PNG to {last_frame_path}")


    if mp4:
        print('Creating MP4...')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        mp4_filename = f'{name}.mp4'
        mp4_path = os.path.join(plot_dir, mp4_filename)

        # Collect and sort image files
        if image_files_prefix is not None:
            images = sorted(glob.glob(os.path.join(temp_dir, image_files_prefix + '*.png')), key=numerical_sort)
        else:
            images = sorted(glob.glob(os.path.join(temp_dir, '*.png')), key=numerical_sort)

        if len(images) == 0:
            raise ValueError("No images found to create MP4")  #check if images exist

        # Read first image to get size
        first_frame = cv2.imread(images[0])
        if first_frame is None:
            raise IOError(f"Failed to read image {images[0]}")

        height, width, _ = first_frame.shape

        video = cv2.VideoWriter(mp4_path, fourcc, fps, (width, height))

        for img_file in tqdm(images, colour='yellow', desc='Frame'):
            frame = cv2.imread(img_file)  #read image
            if frame is None:
                print(f"Warning: skipping unreadable image {img_file}")
                continue

            # Ensure consistent size
            if frame.shape[0] != height or frame.shape[1] != width:
                frame = cv2.resize(frame, (width, height))

            video.write(frame)

        video.release()
        print(f"MP4 saved to {mp4_path}")


def time_exposure(image_directory, save_directory, avg_time=20, config=None):

    '''
    Compute a time averaged mean over a series of frames
    avg_time: time in seconds to average the frames over
    '''

    #load images
    n_chunks = len(glob.glob(os.path.join(image_directory, '*.dat')))

    accumulator = None #accumulator to save total pixel values
    frames_to_average = int(avg_time * config.fps) #number of frames to average over
    count = 0 # count for number of frames

    for ch_idx in tqdm(range(n_chunks), colour='green', desc='Chunk'):

        chunk, meta = load_chunk(image_directory, ch_idx)

        if accumulator is None:
            chunk_shape = np.shape(chunk[0, :, :]) #eliminate the frame axis. shape (w, h)
            accumulator = np.zeros(chunk_shape, dtype=np.float64) #shape (w, h)

        for frame_idx in tqdm(range(chunk.shape[0] - config.spacing), colour='blue', desc='Frame', leave=False):
            accumulator += chunk[frame_idx, ...] #sum over the frame axis. shape (w, h)
            count += 1 #add the number of frames to the total count

            if count >= frames_to_average:

                time_avg_image = accumulator / count  # compute the time averaged image

                valid_mask = time_avg_image > 0

                background_mean = np.mean(time_avg_image[valid_mask])  # mean of valid pixels

                time_avg_anomaly = np.zeros_like(time_avg_image)  # initialize the anomaly image

                time_avg_anomaly[valid_mask] = (time_avg_image[valid_mask] - background_mean)  # compute the anomaly by subtracting the background mean from valid pixels

                # save the time averaged image
                save_path = os.path.join(save_directory, f'{config.drone_video_date_string}_time_avg_image.png')

                fig, axes = plt.subplots(figsize=(8, 8))
                im = axes.imshow(time_avg_image, cmap='coolwarm', vmin=119, vmax=120.3)
                axes.set_title(f'Time Averaged Image ({count} frames)')
                plt.colorbar(im, ax=axes)
                plt.tight_layout()
                plt.savefig(save_path)
                plt.show()
                plt.close('all')

                count = 0 #TODO add other edits of the number of frames left, etc... add an if statement is there is less than enough frames left, do it then move to the next chunk

                break


def time_standard_deviation_image(image_directory, save_directory, config):

    '''Compute a standard deviation image over a series of frame
    - the spread of each pixels intensity across frames, background intensity drops out
    moving edges, flickering features like breaking waves stand out
    '''

    #load images
    n_chunks = len(glob.glob(os.path.join(image_directory, '*.dat')))

    accumulator = None #accumulator to save total pixel values
    count = 0 # count for number of frames
    extent = None #real world extents of the images

    for ch_idx in tqdm(range(n_chunks), colour='green', desc='Chunk'):

        chunk, meta = load_chunk(image_directory, ch_idx)

        if accumulator is None:
            chunk_shape = np.shape(chunk[0, :, :]) #eliminate the frame axis. shape (w, h)
            accumulator = np.zeros(chunk_shape, dtype=np.float64) #shape (w, h)
            extent = (meta['x_grid_min'], meta['x_grid_max'], meta['y_grid_min'], meta['y_grid_max']) # get the real world extents of the images, assuming this should not change over chunks

        accumulator += np.sum(chunk, axis=0) #sum over the frame axis. shape (w, h)
        count += chunk.shape[0] - config.spacing #add the number of frames to the total count

    #compute the standard deviation at each pixel
    time_avg_image = accumulator / count  # compute the time averaged image

    diff_squared = np.zeros_like(accumulator) #initialize an array to hold the sum of squared differences

    for ch_idx in tqdm(range(n_chunks), colour='green', desc='Std Dev'):  #loop through each chunk

        chunk, meta = load_chunk(image_directory, ch_idx) #load the chunk

        for frame_idx in range(chunk.shape[0] - config.spacing):  #frame wise loop - saves RAM to go per frame instead of trying to process all data at once
            diff = chunk[frame_idx].astype(np.float64) - time_avg_image #compute the difference between the frame and the time averaged image (mean)
            diff_squared += diff ** 2  # accumulate the squared differences

    # Population standard deviation
    time_std_image = np.sqrt(diff_squared / count) #compute the standard deviation

    # Save standard deviation image
    save_path = os.path.join(
        save_directory,
        f'{config.drone_video_date_string}_time_stdev_image.png'
    )

    fig, axes = plt.subplots(figsize=(8, 8))
    im = axes.imshow(time_std_image, cmap='gray', extent=extent)
    axes.set_title(f'Time STDEV Image ({count} frames)')
    axes.set_xlabel('Easting UTM 18N (m)')
    axes.set_ylabel('Northing UTM 18N (m)')
    plt.colorbar(im, ax=axes, label='Standard Deviation (pixel intensity)')
    plt.tight_layout()
    plt.savefig(save_path)
    # plt.show()
    plt.close('all')

    return time_std_image


def breaking_statistics(image_directory, filtered_contour_directory, save_directory, min_gap_seconds=0.3, config=None):

    '''Create a spatial map of the breaking rate of waves over the entire video sequence
    --> Computing the spatial breaking rate as described in Phillips (1985) and Kleiss and Melville (2011)
    -"R is equal to the spatial fraction of the image that transitions from nonbreaking to breaking
    as determined by some brightness threshold over some time (dt)
    - In simple terms: number of breaking crests observed at each location / record length in seconds
    - Max gap is used to separate flickering from continuous breaking events. Wave crests are not 1/32 sec apart - they are unlikely to be closer than half a wave period.
    -   here we use a maximum gap in seconds to define breaking events, for a pixel to go from 0 - 1 and 'break' the 0-1 transition must happen at minimum min_gap_seconds apart from another
    -   0-1 transition. a rapid 0-1-0-1 transition is most likely a flickering feature, not a breaking wave.
    '''

    # load images
    n_chunks = len(glob.glob(os.path.join(image_directory, '*.dat'))) #number of chunks

    #contour paths
    contour_paths = sorted(glob.glob(os.path.join(filtered_contour_directory, '*.pkl')), key=numerical_sort) #list of contours paths

    accumulator = None  #accumulator to save the number of times a pixel goes from 0 -> 1 (hit by a breaking wave)
    frame_shape=None  #shape of the frames
    extent=None #real world extents of the images
    last_frame_mask = None  # initialize a mask for the current frame - carried across chunks
    count = 0  # count for number of frames
    gap_counter = 0 # counter for the number of frames since the last breaking event
    max_gap = int(round(min_gap_seconds * config.fps)) # maximum gap in frames to consider a breaking event continuous (seconds * fps)

    for ch_idx in tqdm(range(n_chunks), colour='green', desc='Chunk'):

        chunk, meta = load_chunk(image_directory, ch_idx) #load chunk image data and metadata
        count += chunk.shape[0] - config.spacing #add frames to the count

        chunk_contours = loadContours(contour_paths[ch_idx]) #load the filtered contours for the current chunk, nonhomogeneous shape: (n_frames, n_contours, n_points, 2)

        if accumulator is None:
            frame_shape = np.shape(chunk[0, :, :])  # eliminate the frame axis. shape (w, h)
            accumulator = np.zeros(frame_shape, dtype=np.float64)  # shape (w, h)
            extent = (meta['x_grid_min'], meta['x_grid_max'], meta['y_grid_min'], meta['y_grid_max'])  # get the real world extents of the images, assuming this should not change over chunks

        for frame_idx in tqdm(range(chunk.shape[0] - config.spacing), colour='blue', desc='Frame', leave=False): #loop through frames - create mask where pixels are hit by breaking waves - append ot the accumulator
            # get the contours for the current frame - reshape to make them compatible with cv2.drawContours
            frame_contours = [
                c.reshape(-1, 1, 2).astype(np.int32)
                for c in chunk_contours[frame_idx]
                ]

            contour_mask = np.zeros(frame_shape, dtype=np.uint8)  # initialize a mask for the current frame

            cv2.drawContours(contour_mask, frame_contours, -1, color=255, thickness=-1)  # draw the contours on the mask

            contour_mask = contour_mask / 255.0  #rescale mask to 0-1 range

            if last_frame_mask is None:
                last_frame_mask = contour_mask #save the first mask
                gap_counter = np.where(contour_mask == 1, 0, gap_counter + 1) #where pixels are hit by breaking waves, reset the gap counter to 0, otherwise increment it by 1

            else:
                # Identify pixels that transition from 0 to 1 (i.e., from being hit by a breaking wave)
                transition_mask = (contour_mask == 1) & (gap_counter > max_gap)#(last_frame_mask == 0)
                accumulator += transition_mask
                gap_counter = np.where(contour_mask == 1, 0, gap_counter + 1) #where pixels are hit by breaking waves, reset the gap counter to 0, otherwise increment it by 1
                last_frame_mask = contour_mask  # update the last frame mask for the next frame

    total_time = (count - 1) / config.fps  # total time in seconds - frames / frames per second

    R = accumulator / total_time  # compute the breaking rate

    Qb = R * 1.44 #FIXME: This is an estimation of wave period from the in situ east AWAC during the 20171791102 video
    # TODO:eventually get period from copter currents algorithm

    #plot the resultant heatmap
    save_path = os.path.join(save_directory, config.drone_video_date_string + f'_breaking_rate_map.png')

    fig, axes = plt.subplots(1, 2, figsize=(12, 10))
    r_plot = axes[0].imshow(R, cmap='hot', extent=extent)
    axes[0].set_title(f'Wave Breaking Rate (R) - {count} frames')
    axes[0].set_xlabel('Easting UTM 18N (m)')
    axes[0].set_ylabel('Northing UTM 18N (m)')

    qb_plot = axes[1].imshow(Qb, cmap='hot', extent=extent, vmin=0, vmax=1)
    axes[1].set_title(f'Fraction of Breaking Waves (Qb) - {count} frames')
    axes[1].set_xlabel('Easting UTM 18N (m)')
    # axes[1].set_ylabel('Northing UTM 18N (m)')

    divider1 = make_axes_locatable(axes[0])
    cax1 = divider1.append_axes("right", size="5%", pad=0.05)
    divider2 = make_axes_locatable(axes[1])
    cax2 = divider2.append_axes("right", size="5%", pad=0.05)

    fig.colorbar(r_plot, cax=cax1, label='R (1/s)')
    fig.colorbar(qb_plot, cax=cax2, label='Qb')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    plt.close('all')


def gap_statistics(image_directory, filtered_contour_directory, save_directory, config, pixel_locations, half_width=2):

    '''Histogram the durations of breaking events (runs of 1) and gaps between them (runs of 0) in the raw,
    unfiltered contour masks at a few chosen locations, to help choose max_gap
    --> pixel_locations: dict of name -> (row, col), e.g. {'left': (r, c), 'front': (r, c), 'right': (r, c), 'far': (r, c)}
    --> half_width: each location uses a (2*half_width+1) square window of pixels to get more events'''

    # load images
    n_chunks = len(glob.glob(os.path.join(image_directory, '*.dat'))) #number of chunks

    #contour paths
    contour_paths = sorted(glob.glob(os.path.join(filtered_contour_directory, '*.pkl')), key=numerical_sort) #list of contours paths

    series = {name: [] for name in pixel_locations}  # list of (n_pixels_in_window,) boolean rows per frame, for each location
    frame_shape = None  #shape of the frames

    for ch_idx in tqdm(range(n_chunks), colour='green', desc='Chunk'):

        chunk, meta = load_chunk(image_directory, ch_idx) #load chunk image data and metadata
        chunk_contours = loadContours(contour_paths[ch_idx]) #load the filtered contours for the current chunk

        if frame_shape is None:
            frame_shape = np.shape(chunk[0, :, :])  # eliminate the frame axis

        for frame_idx in tqdm(range(chunk.shape[0] - config.spacing), colour='blue', desc='Frame', leave=False):
            frame_contours = [
                c.reshape(-1, 1, 2).astype(np.int32)
                for c in chunk_contours[frame_idx]
                ]

            contour_mask = np.zeros(frame_shape, dtype=np.uint8)  # initialize a mask for the current frame
            cv2.drawContours(contour_mask, frame_contours, -1, color=255, thickness=-1)  # draw the contours on the mask
            contour_mask = contour_mask / 255.0  #rescale mask to 0-1 range

            for name, (row, col) in pixel_locations.items():
                window = contour_mask[row - half_width:row + half_width + 1, col - half_width:col + half_width + 1]
                series[name].append(window.ravel() == 1)  # store the raw mask values in the window for this frame

    def run_lengths(s):
        '''Return (breaking_run_lengths, gap_run_lengths) in frames for a 1D boolean time series.
        The first and last runs are dropped, since they are cut off by the start and end of the record'''
        change = np.flatnonzero(np.diff(s.astype(np.int8))) + 1  # indices where the value switches
        bounds = np.concatenate(([0], change, [len(s)]))  # run boundaries
        lengths = np.diff(bounds)  # run lengths in frames
        values = s[bounds[:-1]]  # value (0 or 1) of each run
        lengths, values = lengths[1:-1], values[1:-1]  # drop censored first and last runs
        return lengths[values], lengths[~values]

    event_durations = {}  # breaking event durations in seconds, per location
    gap_durations = {}  # gaps between events in seconds, per location

    for name in pixel_locations:
        arr = np.array(series[name])  # shape (n_frames, n_pixels_in_window)
        ev, gp = [], []
        for p in range(arr.shape[1]):
            e, g_ = run_lengths(arr[:, p])
            ev.append(e)
            gp.append(g_)
        event_durations[name] = np.concatenate(ev) / config.fps  # convert frames to seconds
        gap_durations[name] = np.concatenate(gp) / config.fps

    Tm = 1.44  # mean wave period (s) from the AWAC, plotted for reference
    max_gap_s = 0.3  # current max gap (s), plotted for reference

    #plot the histograms
    save_path = os.path.join(save_directory, config.drone_video_date_string + '_gap_statistics.png')

    names = list(pixel_locations.keys())
    fig, axes = plt.subplots(2, len(names), figsize=(4 * len(names), 7), squeeze=False)

    for j, name in enumerate(names):
        for i, (data, label) in enumerate([(event_durations[name], 'Breaking event duration (s)'),
                                           (gap_durations[name], 'Gap between events (s)')]):
            ax = axes[i, j]
            if len(data) > 0:
                bins = (np.arange(0, np.ceil(data.max() * config.fps) + 2) - 0.5) / config.fps  # one bin per frame
                ax.hist(data, bins=bins, color='k')
            ax.axvline(Tm, color='r', linestyle='--', label='Tm')
            ax.axvline(max_gap_s, color='b', linestyle=':', label='max_gap')
            ax.set_yscale('log')
            ax.set_xlabel(label)
            ax.set_ylabel('Count')
            ax.set_title(f'{name} (n = {len(data)})')
            if i == 0 and j == 0:
                ax.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    plt.close('all')

    return event_durations, gap_durations



if __name__ == "__main__":

    config = Config()

    rectified_images_dir = config.rectified_images_directory / config.drone_video_date_string
    filtered_contour_dir = config.filtered_contour_directory / config.drone_video_date_string
    save_dir = config.figure_directory / 'others'

    time_exposure(rectified_images_dir, save_dir, avg_time=20, config=config)

    # time_standard_deviation_image(rectified_images_dir, save_dir, config)
    #

    # breaking_statistics(rectified_images_dir, filtered_contour_dir, save_dir, min_gap_seconds=0.3, config=config)

    # pixel_locations = {'left': (2000, 500), 'left_front': (2939, 1072), 'front': (2500, 1127), 'right_front': (2738, 1369), 'right': (2240, 2141)}
    # event_durations, gap_durations = gap_statistics(rectified_images_dir, filtered_contour_dir, save_dir, config, pixel_locations)


    #FIXME: chunks can have gaps in time. This will need to be accounted for at some point - right now we assume there are no gaps in time.




