import numpy as np
import glob
import matplotlib.pyplot as plt
import cv2
from scipy.interpolate import RegularGridInterpolator
from tqdm import tqdm
import os
import pickle
from config import Config

import utils

def filter_Speeds(ipc_raw, jpc_raw, CXi_raw, CYi_raw, dl_raw, nCX_raw, nCY_raw, maxSpeed, slowspeeds=1.0):

    #slowspeeds is filter in m/s

    speeds = np.sqrt(CXi_raw ** 2 + CYi_raw ** 2)
    index_speeds = (speeds >= slowspeeds) & (speeds <= maxSpeed)  #filter out slow velocities based on threshold
    ipc, jpc, CXi, CYi, dl = ipc_raw[index_speeds], jpc_raw[index_speeds], CXi_raw[index_speeds], CYi_raw[index_speeds], dl_raw[index_speeds]
    nCX, nCY = nCX_raw[index_speeds], nCY_raw[index_speeds] # filter the velocities normal to the contours

    return ipc, jpc, CXi, CYi, dl, nCX, nCY


def whitecap_flow(filtered_contours_dir, optical_flow_dir, rectified_images_dir, save_dir, plot_dir, fps, gsd, spacing=5, plot=False, plot_every=50):


    #TODO: application of the correction of long wave velocity from melville and matusov 2002 should be applied here

    #loop through each data chunk and compute the velocities of each element in a detected whitecap
    n_chunks = len(sorted(glob.glob(os.path.join(filtered_contours_dir, '*.pkl')), key=utils.numerical_sort)) #number of chunks to process

    global_img_index = 0
    for n in tqdm(range(n_chunks), colour='yellow'):
        tqdm.write(f'Processing Chunk {n:04d}')

        #load filtered contour data
        filtered_contours = utils.loadContours(os.path.join(filtered_contours_dir, f'Filtered_contours_chunk_{n:04d}.pkl'))

        #pull images for the corresponding frame
        images, meta = utils.load_chunk(rectified_images_dir, n)

        # get mask for buffer zone around the rectified image
        valid_mask = utils.get_mask(images[0])
        valid_image = np.where(valid_mask > 0, True, False)

        h, w = images[0].shape[0], images[0].shape[1]  #height and width of the image
        J, I = np.meshgrid(np.arange(w), np.arange(h)) #meshgrid to interpolate the contours onto

        # Lists will have shape (N frames, N contours in a frame, N points in a contour, (x, y)) --- Ex: (277, x, x, 2) --- gives nonhomogeneous shape as x's vary with frames
        all_CXi = []  #x velocities along the contour
        all_CYi = []  # y velocities along the contour
        all_ipc = [] # x coordinates of the contours
        all_jpc = [] # y coordinates of the contours
        all_dl = []  #infinitessimal length of breaking crests -> Euclidean distance between two points along a contour
        all_nCX = [] #normal x velocities along the contour
        all_nCY = [] #normal y velocities along the contour

        # load optical flow output -> this is often too large of an array to load into RAM - easier to load incrementally
        vx, vy, shape = utils.load_opticalFlow(optical_flow_dir, chunk_idx=n)  # optical flow x and y component velocites for each rectified frame -> shape (h, w)

        n_frames = meta['core_frame_count']
        for f in tqdm(range(n_frames), colour='blue', desc='Frame', leave=False): #loop through the contours in a frame

            # remove background current (e.g. estuarine front) before converting to physical speeds
            # vx_detrend = vx - np.median(vx[valid_image]) #TODO: find a better way to remove background current. This is likely spatially varying around the front - median is a harsh choice.
            # vy_detrend = vy - np.median(vy[valid_image])
            cx, cy = utils.relativeVel_2_metricVel(vx[f, :, :], vy[f, :, :], fps, gsd, spacing) # metric velocities of optical flow -> shape (h, w) of rectified image

            # Initialize empty lists to store interpolated values
            CXi_list = []
            CYi_list = []
            ipc_list = []
            jpc_list = []
            dl_list = []
            nCX_list = []
            nCY_list = []

            # Use linear interpolation for both cx and cy fields
            interp_cx = RegularGridInterpolator((I[:, 0], J[0, :]), cx, method='linear')
            interp_cy = RegularGridInterpolator((I[:, 0], J[0, :]), cy, method='linear')

            frame_contours = filtered_contours[f] #get the particular contours for a certain frame
            for contour in frame_contours:  #loop through individual (N_points, 2) contour arrays
                x_contour, y_contour = contour[:, 0], contour[:, 1]  #pull the x and y points from the contour in pixel coordinates

                # Stack as (N, 2) array of (y, x) pairs
                points = np.column_stack((y_contour, x_contour))

                # compute the length dl that each element covers
                dx = np.diff(np.r_[x_contour, x_contour[0]]) # compute the difference between consecutive x coordinates, wrapping around to the first point
                dy = np.diff(np.r_[y_contour, y_contour[0]]) # compute the difference between consecutive y coordinates, wrapping around to the first point

                dl = np.sqrt(dx ** 2 + dy ** 2) * gsd  # length of breaking crest in meters

                CXi_list.append(interp_cx(points))
                CYi_list.append(interp_cy(points))
                ipc_list.append(x_contour)
                jpc_list.append(y_contour)
                dl_list.append(dl)
                #Pull the outward facing direction vectors
                #if the tangent vector is obtained by the differencing, then rotating it 90 degrees will give you the outward pointing vector
                nCX_list.append(-1 * dy) # normal x direction vector along the contour, tangent line dy rotated 90 degrees clockwise
                nCY_list.append(dx) # normal y direction vector along the contour

            if not ipc_list: #protect against frames with no wave breaking - no contours in the list
                all_ipc.append(np.array([]))  # keep list index aligned with frame index
                all_jpc.append(np.array([]))
                all_CXi.append(np.array([]))
                all_CYi.append(np.array([]))
                all_dl.append(np.array([]))
                all_nCX.append(np.array([]))
                all_nCY.append(np.array([]))
                continue

            ipc_plot = np.concatenate(ipc_list)
            jpc_plot = np.concatenate(jpc_list)
            CXi_plot = np.concatenate(CXi_list)
            CYi_plot = np.concatenate(CYi_list)
            dl_plot = np.concatenate(dl_list)
            nCX_plot = np.concatenate(nCX_list)
            nCY_plot = np.concatenate(nCY_list)


            if plot and f % plot_every == 0:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 4), sharex=True, sharey=True)

                ax1.imshow(images[f], cmap='gray')

                scatter1 = ax1.scatter(ipc_plot, jpc_plot, s=30, c=CYi_plot, cmap='RdBu_r', vmin=-4, vmax=4)
                cbar1 = plt.colorbar(scatter1, ax=ax1)
                cbar1.set_label("CY (m/s)")
                ax1.set_title("CY  along contours, frame: " + str(f), fontsize=20)
                ax1.set_aspect('equal')

                ax2.imshow(images[f], cmap='gray')
                scatter2 = ax2.scatter(ipc_plot, jpc_plot, s=30, c=CXi_plot, cmap='RdBu_r', vmin=-4, vmax=4)
                cbar2 = plt.colorbar(scatter2, ax=ax2)
                cbar2.set_label("CX (m/s)")
                ax2.set_title("CX along contours, frame:" + str(f), fontsize=20)
                ax2.set_aspect('equal')

                plt.tight_layout()
                plt.savefig(os.path.join(plot_dir, f'chunk_{n}_cx_and_cy_frame_{f}.png'))
                # plt.show()
                plt.close('all')

            # Append this frame's data
            all_ipc.append(ipc_plot)
            all_jpc.append(jpc_plot)
            all_CXi.append(CXi_plot)
            all_CYi.append(CYi_plot)
            all_dl.append(dl_plot)
            all_nCX.append(nCX_plot)
            all_nCY.append(nCY_plot)

        # Save — use pickle since frames have different numbers of points
        save_path = os.path.join(save_dir, f'whitecap_flow_{n:04d}.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump({'ipc': all_ipc, 'jpc': all_jpc, 'CXi': all_CXi, 'CYi': all_CYi, 'dl': all_dl, 'nCX': all_nCX, 'nCY': all_nCY}, f)

def compute_Lambda(whitecap_chunk_dir, rectified_images_dir, lambda_save_dir, gsd, phase_speed, speed_bins=0.2, plot=False, plot_every=100, config=None):

    n_chunks = sorted(glob.glob(os.path.join(whitecap_chunk_dir, '*.pkl')), key=utils.numerical_sort)

    dc = speed_bins #speed bin size for lambda computation
    c_bins = np.arange(0, 30 + dc, dc) #speed bins

    #initialize speed statistics for printing
    height = np.inf #height of the image in meters
    width = np.inf #width of the image in meters
    ROI_area = np.inf #area of the image in meters squared
    max_speed = -np.inf #maximum speed of an element in m/s (magnitude)
    min_speed = np.inf #minimum speed of an element in m/s (magnitude)
    num_frames = 0 #number of frames that are processed
    M2 = 0.0 #sum of squares of differences from the current mean for computing variance
    mean_speed = 0.0 # mean speed of elements in m/s (magnitude)
    n_elements = 0 #number of elemental speed vectors
    speed_counts = np.zeros(len(c_bins) - 1, dtype=np.int64) # counts of the number of elements in each speed bin - used for running median

    total_area = 0.0 #total cumulative area over all chunks
    Lambda = np.zeros(len(c_bins) - 1)  # set up empty array for the lambda distribution for each chunk
    for n in tqdm(range(len(n_chunks)), colour='yellow'):
        tqdm.write(f'Processing Chunk {n:04d}')

        #pull the whitecap flow data for the matching chunk
        flow_variables = np.load(os.path.join(whitecap_chunk_dir, f'whitecap_flow_{n:04d}.pkl'), allow_pickle=True)
        CXi_list = flow_variables['CXi']  # X velocities per frame per contour
        CYi_list = flow_variables['CYi']  # Y velocities per frame per contour
        ipc_list = flow_variables['ipc']  # X coordinates for each contour per frame per contour
        jpc_list = flow_variables['jpc']  # Y coordinates for each contour per frame per contour
        dl_list = flow_variables['dl']  # length of breaking crests
        nCX_list = flow_variables['nCX']  # X component of normal vectors per frame per contour
        nCY_list = flow_variables['nCY']  # Y component of normal vectors per frame per contour

        #pull the rectified imagery for the matching chunk
        images, meta = utils.load_chunk(rectified_images_dir, n)

        #get mask for buffer zone around the rectified image
        valid_mask = utils.get_mask(images[0])
        valid_image = np.where(valid_mask > 0, True, False)
        valid_pixels = np.sum(valid_image)  #This area will be smaller than the original area due to eroding the edges to mask them out

        n_frames = meta['core_frame_count']
        if n == 0: #only compute these statistics once since they are the same for all chunks
            ROI_area = valid_pixels * (gsd ** 2)  # area of the region of interest in meters squared
            extent = (meta['x_grid_min'], meta['x_grid_max'], meta['y_grid_min'], meta['y_grid_max'])  # extents of the rectified image in meters world coordinates
            width = np.sqrt((extent[1] - extent[0]) ** 2)  # width of the image in meters
            height = np.sqrt((extent[3] - extent[2]) ** 2)  # height of the image in meters

        A_tot_chunk = valid_pixels * (gsd ** 2) * n_frames # Atot is the cumulative area over all frames - correct when rectifying to a uniform spatial grid. Local jacobian is needed for nonuniform.
        total_area += A_tot_chunk #append the area from the chunk to the total area over all chunks
        num_frames += n_frames  # append the number of frames from the chunk to the total number of frames over all chunks

        amp = 5  # amplitude factor for quiver plot
        for f in range(len(CXi_list)):  # loop through frames - not using n_frames variable because not all frames have valid contours left on them

            ipc_raw, jpc_raw, CXi_raw, CYi_raw, dl_raw = ipc_list[f], jpc_list[f], CXi_list[f], CYi_list[f], dl_list[f]  # Unpack contour coordinate locations and velocity values for a frame "f"
            nCX_raw, nCY_raw = nCX_list[f], nCY_list[f]  # Unpack normal vector components for a frame "f"

            if len(ipc_raw) == 0:  # no breaking in this frame, nothing to add to Lambda
                continue

            # filter out slow velocities
            ipc, jpc, CXi, CYi, dl, nCX, nCY = filter_Speeds(ipc_raw, jpc_raw, CXi_raw, CYi_raw, dl_raw, nCX_raw, nCY_raw, maxSpeed=1.5*phase_speed, slowspeeds=0.0)  #TODO: find a good cutoff for this (maybe in literature) - 0.6 is ok for now

            # dXipc = list()  # create empty lists for data
            # dYjpc = list()
            #
            # # Check if jpc has elements
            # if len(jpc) > 0:
            #     # Difference the y contour points
            #     dYjpc = jpc[1:len(jpc)] - jpc[0:len(jpc) - 1]
            #     tmpy = jpc[0] - jpc[len(jpc) - 1]  # close loop by differencing the first and last point
            #     dYjpc = np.append(dYjpc, tmpy)  # appending looped values during differentiation
            #
            # # Check if ipc has elements
            # if len(ipc) > 0:
            #     # Difference the x contour points
            #     dXipc = ipc[1:len(ipc)] - ipc[0:len(ipc) - 1]
            #     tmpx = ipc[0] - ipc[len(ipc) - 1]  # close loop by differencing the first and last point
            #     dXipc = np.append(dXipc, tmpx)
            #
            # # print('Finding the outward vectors')
            # # normal outward vector to the contours
            # nCX = -1 * (dYjpc)  # if the tangent vector is obtained by the differencing, then rotating it 90 degrees will give you the outward pointing vector
            # nCY = dXipc  # this is the 2D perpendicular projection to normal

            # take the dot product of the flow velocity vector (CX or CY) against the normal vector (nCX, nCY). If they are in the same direction: +, if opposite direction: -
            nxp = nCX * CXi + nCY * CYi  # project our velocities (as evaluated on the contours) onto the normal vectors
            # The outward vector direction depends on the winding direction for contour retrieval. CW winding: nxp > 0, CCW winding: nxp < 0
            # find the projection that is less than zero == outward vector
            outward = nxp > 0
            CXo = CXi[outward] # x component of the outward velocity vectors
            CYo = CYi[outward] # y component of the outward velocity vectors
            # co_br = np.sqrt(CXo ** 2 + CYo ** 2) # compute the magnitude of the outward velocity vectors - USE IF FULL 2D TRANSLATIONAL VELOCITY IS DESIRED

            #compute the unit normal vector
            nC = np.hypot(nCX, nCY) # compute the magnitude of the normal vector
            nCX_unit = nCX / nC  # compute the unit normal vector in the x direction
            nCY_unit = nCY / nC # compute the unit normal vector in the y direction

            #compute the dot product of the outward velocity vectors with the unit normal vector
            co_br = CXo * nCX_unit[outward] + CYo * nCY_unit[outward] # compute the dot product of the outward velocity vectors with the unit normal vector
            #Kleiss and Melville 2011, argues that elemental method with velocities orthogonal to the breaking crest creates the most accurate determination of Lambda(c)

            #Convert breaking speed to phase speed. The breaking speed of a wave is slower than the underlying phase speed
            co = co_br / config.alpha

            #use Welford's algorithm to compute speed statistics without storing the dataset
            if len(co) > 0:

                #statistics for the current frame
                n_batch = len(co) # number of outward vectors in the current frame
                mean_batch = np.mean(co) # mean of the current batch
                M2_batch = np.sum((co - mean_batch) ** 2) # sum of squares of differences from the current batch mean

                #combine with the running statistics
                delta = mean_batch - mean_speed # difference between the current batch mean and the running mean
                n_new = n_batch + n_elements # new total number of elements

                M2 += M2_batch + delta ** 2 * n_elements * n_batch / n_new # update the running sum of squares of differences from the mean
                mean_speed += delta * n_batch / n_new # update the running mean
                speed_counts += np.histogram(co, bins=c_bins)[0] # update the histogram counts for the speed bins - running median

                n_elements = n_new # update the total number of elements

                #update maximum and minimum speeds
                max_speed = max(max_speed, np.max(co))
                min_speed = min(min_speed, np.min(co))


            dl_out = dl[outward]

            for k in range(len(c_bins) - 1):  # loop through speed bins
                mask = (co >= c_bins[k]) & (co < c_bins[k + 1])
                Lambda[k] += np.sum(dl_out[mask])

            # plot outward facing vectors
            if plot and f % plot_every ==0:
                ipo = ipc[outward]
                jpo = jpc[outward]
                fig, axes = plt.subplots(1, 1, figsize=(10, 5))
                axes.imshow(images[f], cmap='gray')  #extents cannot be used here until the quiver arrows are converted to world coordinates.
                axes.invert_yaxis()
                axes.set_xticks([])
                axes.set_yticks([])
                for x, y, cx, cy in zip(ipo, jpo, CXo, CYo):
                    axes.arrow(
                        x, y,
                        cx * amp,
                        cy * amp,
                        length_includes_head=True,
                        head_length=0.5,
                        head_width=1,
                        ec='red',
                        facecolor='red'
                    )

                plt.savefig(os.path.join(lambda_save_dir, f'quiver_chunk{n}_frame{f}.png'), dpi=300, bbox_inches='tight')
                # plt.show()
                plt.close('all')

    # Calculate sample standard deviation
    std_speed = np.sqrt(M2 / (n_elements - 1)) if n_elements > 1 else np.nan

    # Calculate approximate median from the accumulated histogram
    if n_elements > 0 and speed_counts.sum() > 0:

        cumulative_counts = np.cumsum(speed_counts)

        def histogram_percentile(percentile):
            target = percentile * n_elements

            bin_idx = np.searchsorted(cumulative_counts, target)

            count_before = cumulative_counts[bin_idx - 1] if bin_idx > 0 else 0
            count_in_bin = speed_counts[bin_idx]

            return c_bins[bin_idx] + (
                    (target - count_before) / count_in_bin
            ) * dc

        lower_quartile = histogram_percentile(0.25)
        median_speed = histogram_percentile(0.50)
        upper_quartile = histogram_percentile(0.75)

    else:
        lower_quartile = np.nan
        median_speed = np.nan
        upper_quartile = np.nan


    Lambda /= (total_area * dc)

    c = 0.5 * (c_bins[:-1] + c_bins[1:])

    b = 7e-5
    rho = 1025
    g = 9.81
    fifth_moment = c ** 5 * Lambda * dc
    epsilon = b * rho * (1 / g) * np.sum(fifth_moment)

    #compute energy dissipation per unit crest length
    zeroth_moment = np.sum(Lambda * dc)
    epsilon_L = epsilon / zeroth_moment # divide
    #TODO: nondimensionalizing the speed/forcing can make this number comparable across literature with different forcing conditions

    # c**-6 reference line
    c_ref = 2.0 #change where the line is anchored horizontally
    Lambda_ref = 1e-3 #Lambda[idx]
    Lambda_c6 = Lambda_ref * (c / c_ref) ** (-6)

    # plot lambda distribution - for the entire image and time period
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(121)
    ax.loglog(c, Lambda)
    ax.loglog(c, Lambda_c6, '--', label=r'$c^{-6}$')
    ax.set_xlabel('Breaking Wave Speed (m/s)')
    ax.set_ylabel(r'$\Lambda(c)$ (s * m$^{-2}$)')  # units of m^-2, time is absorbed in the calculate lambda function
    ax.set_title('\u039B(c) Distribution of Breaking Waves')
    ax.set_ylim(1e-8, 1e0)
    ax.legend()
    ax.grid(axis='y')

    ax1 = fig.add_subplot(122)
    ax1.loglog(c, fifth_moment, color='salmon')
    ax1.set_xlabel('Breaking Wave Speed (m/s)')
    ax1.set_ylabel(r'c$^5$ * $\Lambda(c)$ * dc (m$^4$ s$^{-5}$)')
    ax1.set_title('Fifth Moment of the \u039B(c) Distribution')
    ax1.set_ylim(1e-8, 1e0)
    ax1.grid(axis='y')

    fig.suptitle(f'Breaking Wave Statistics for {config.drone_video_date_string}, ε: {epsilon:.4e} W/m²', fontsize=16)
    plt.savefig(os.path.join(lambda_save_dir, 'elemental_Lambda(c).png'), dpi=300, bbox_inches='tight')
    plt.show()
    plt.close('all')

    # print(np.trapz(Lambda, c))  #should be around equal for and c bin size

    #---TERMINAL OUTPUTS---
    print('-' * 50)
    print('---PROCESSING SUMMARY---')
    print('.' * 50)
    print(f'Video Date: {config.drone_video_date_string}')
    print(f'Total Frames Processed: {num_frames}')
    print(f'Approximate Image Height: {height:.2f} m')
    print(f'Approximate Image Width: {width:.2f} m')
    print(f'Approximate Single Frame Analysis Area: {ROI_area:.2f} m²')
    print(f'Approximate Cumulative Area Across Frames: {total_area:.2f} m²')
    print('-' * 50)
    print('---BREAKING WAVE STATISTICS---')
    print('.' * 50)
    print(f'Total Breaking Wave Elements: {n_elements}')
    print(f'Max speed: {max_speed:.4f} m/s')
    print(f'Min speed: {min_speed:.4f} m/s')
    print(f'Mean speed: {mean_speed:.4f} m/s')
    print(f'Lower Quartile speed: {lower_quartile:.4f} m/s')
    print(f'Median speed: {median_speed:.4f} m/s')
    print(f'Upper Quartile speed: {upper_quartile:.4f} m/s')
    print(f'Std Of Elemental Speeds : {std_speed:.4f} m/s')
    print('.' * 50)
    print(f'Estimated Energy Dissipation Rate: {epsilon:.4e} W/m²')
    print(f'Estimated Energy Dissipation Rate per Unit Crest Length: {epsilon_L:.4e} W/m')
    print('-' * 50)

    return Lambda


if __name__ == "__main__":

    config = Config() #load configuration parameters

    rectified_images_dir = config.rectified_images_directory / f'{config.drone_video_date_string}' #directory for rectified imagery

    filtered_contours_dir = config.filtered_contour_directory / f'{config.drone_video_date_string}'     #directory for filtered contour chunks, #TODO: use the unfiltered contours here

    optical_flow_dir = config.optical_flow_directory / f'{config.drone_video_date_string}'  #directory for optical flow outputs

    #USER INPUT - MAXIMUM PHYSICALLY POSSIBLE SPEED OF A WAVE
    peak_period = 2.32 #seconds pulled from the awac datatable for the corresponding day of the data collection
    phase_speed = 9.81 * peak_period / (2 * np.pi) # phase speed in m/s based on the deep water dispersion relation

    '''WHITE CAP VELOCITY COMPUTATION'''
    whitecap_save_dir = config.whitecap_flow_directory / f'{config.drone_video_date_string}'
    os.makedirs(whitecap_save_dir, exist_ok=True)
    # whitecap_plot_dir = config.figure_directory / f'cx_cy/{config.drone_video_date_string}'
    # os.makedirs(whitecap_plot_dir, exist_ok=True)
    # whitecap_flow(filtered_contours_dir, optical_flow_dir, rectified_images_dir, whitecap_save_dir, whitecap_plot_dir, config.fps, config.gsd, config.spacing, plot=True, plot_every=25)

    '''LAMBDA DISTRIBUTION'''
    lambda_save_dir = config.figure_directory / f'quiver/{config.drone_video_date_string}'
    os.makedirs(lambda_save_dir, exist_ok=True)
    compute_Lambda(whitecap_save_dir, rectified_images_dir, lambda_save_dir, config.gsd, phase_speed, speed_bins=config.speed_bin_width, plot=False, plot_every=1, config=config)
    #its ok to not get every single contour in the calculation - if we say that any contour under 10 pixels is too small, that is ok - just need to be consistent and clear about our assumptions


#TODO: rewrite and add comments to the image processing.py and all other important scripts.

#TODO: akawaase 2025 excludes contours with less than 6 points, we are currently doing 5 and a minimum area of 10 pixels

#TODO: slow speed cutoff will heavily effect the e_L, discuss this at the lab meeting

#TODO: address the sensitivity of the result to the definition of breaking speed. And the descrepancy between kleiss and melville 2011, and akawaase 2025.

#TODO: many papers argue that for a wave to be actively breaking the contour area must be increasing, this is not necessarily true, especially if our waves are not leaving large amounts of
# residual foam, contrary to peach et al, kleiss and melville 2011, etc...


