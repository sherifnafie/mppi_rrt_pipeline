#!/usr/bin/env python3
"""
Record a simulation of the robot executing a sequence of goals to MP4.

Usage:
    python scripts/record_simulation.py --goals serving_position3 serving_position2 serving_position1
    python scripts/record_simulation.py --goals serving_position1 --timeout 30 --output my_recording.mp4
    python scripts/record_simulation.py --scene scenes/simple_scene.xml --goals serving_position

Requirements:
    pip install imageio imageio-ffmpeg
"""

import argparse
import sys
import os
import time

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np
from controller import BartenderController


def check_dependencies():
    """Check if required dependencies are installed."""
    try:
        import imageio
        return True
    except ImportError:
        print("ERROR: imageio is required for video recording.")
        print("Install with: pip install imageio imageio-ffmpeg")
        return False


def progress_bar(progress, width=20, fill='█', empty='░'):
    """Create an ASCII progress bar string."""
    filled = int(width * progress)
    bar = fill * filled + empty * (width - filled)
    return f"[{bar}]"


def print_progress(goal_current, goal_total, elapsed_wall, timeout_sec, sim_time, bar_width=20):
    """Print progress bars for goals and timeout on a single line."""
    # Goal progress
    goal_progress = goal_current / goal_total if goal_total > 0 else 0
    goal_bar = progress_bar(goal_progress, width=bar_width)

    # Timeout progress
    time_progress = min(elapsed_wall / timeout_sec, 1.0) if timeout_sec > 0 else 0
    time_bar = progress_bar(time_progress, width=bar_width)

    # Sim rate
    sim_rate = sim_time / elapsed_wall if elapsed_wall > 0 else 0

    # Build progress line
    line = (f"\rGoals: {goal_bar} {goal_current}/{goal_total}  |  "
            f"Time: {time_bar} {elapsed_wall:.0f}s/{timeout_sec:.0f}s  |  "
            f"Sim: {sim_time:.1f}s ({sim_rate:.2f}x)")

    # Print with carriage return to overwrite
    print(line, end='', flush=True)


def create_renderer(model, width, height):
    """Create an offscreen renderer, adjusting framebuffer size if needed."""
    # Ensure model's offscreen framebuffer is large enough
    if model.vis.global_.offwidth < width:
        model.vis.global_.offwidth = width
    if model.vis.global_.offheight < height:
        model.vis.global_.offheight = height

    renderer = mujoco.Renderer(model, height=height, width=width)
    return renderer


class GhostRenderer:
    """Renders transparent ghost robots at goal positions."""

    def __init__(self, model, goals):
        """
        Args:
            model: MuJoCo model
            goals: Dict of goal configs with 'qpos' keys
        """
        self.model = model
        self.ghost_data = mujoco.MjData(model)
        self.ghost_opt = mujoco.MjvOption()
        self.ghost_perturb = mujoco.MjvPerturb()
        self.ghost_rgba = np.array([0.7, 0.7, 0.7, 0.25], dtype=np.float32)

        # Extract valid qpos from goals
        self.ghost_qpos = {}
        for name, cfg in goals.items():
            if "qpos" not in cfg:
                continue
            qpos = cfg["qpos"]
            if len(qpos) != model.nq:
                print(f"[GhostRenderer] Goal '{name}' qpos length {len(qpos)} != model nq {model.nq}; skipping")
                continue
            self.ghost_qpos[name] = np.array(qpos, dtype=float)

        print(f"[GhostRenderer] Loaded {len(self.ghost_qpos)} goal ghosts")

    def render_ghosts(self, scene):
        """Add ghost robot geoms to the scene."""
        for qpos in self.ghost_qpos.values():
            if scene.ngeom >= scene.maxgeom:
                break

            # Set ghost data to goal qpos and run forward kinematics
            self.ghost_data.qpos[:] = qpos
            mujoco.mj_forward(self.model, self.ghost_data)

            # Add geoms to scene
            start = scene.ngeom
            mujoco.mjv_addGeoms(
                self.model,
                self.ghost_data,
                self.ghost_opt,
                self.ghost_perturb,
                int(mujoco.mjtCatBit.mjCAT_DYNAMIC),
                scene,
            )
            end = scene.ngeom

            # Make them transparent
            for gi in range(start, end):
                scene.geoms[gi].rgba[:] = self.ghost_rgba


def setup_camera(model, camera_name=None):
    """
    Configure the camera for rendering.

    Args:
        model: MuJoCo model
        camera_name: Name of camera defined in XML, or None for default view
    """
    if camera_name:
        try:
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
            if cam_id >= 0:
                return cam_id
        except:
            pass
        print(f"[Recorder] Camera '{camera_name}' not found, using default view")
    return -1  # Free camera


def create_free_camera(azimuth, elevation, distance, lookat):
    """Create a free camera with specified parameters."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance
    cam.lookat[:] = lookat
    return cam


def get_multi_cam_configs():
    """
    Get predefined multi-camera configurations.
    Returns list of (name, azimuth, elevation, distance, lookat) tuples.
    """
    # Center point to look at (approximate scene center)
    center = [0.0, 0.0, 0.5]
    # Shifted center for side/top/iso views (positive x)
    center_shifted = [1.6, 0.0, 1.6]
    center_shifted_side = [2.4, 0.0, 2.4]

    return [
        ("front", 180, -20, 10.0, center),            # Front view
        ("side", 90, -5, 7.5, center_shifted_side),       # Side view (right)
        ("top", 180, -89, 7.5, center_shifted),       # Top-down view
        ("iso", 135, -10, 7.0, center_shifted),       # Isometric view
    ]


class MultiCamRenderer:
    """Renders from multiple camera angles and stitches into a grid."""

    def __init__(self, model, width, height, ghost_renderer=None):
        """
        Args:
            model: MuJoCo model
            width: Width of each individual camera view
            height: Height of each individual camera view
            ghost_renderer: Optional GhostRenderer for goal visualization
        """
        self.model = model
        self.width = width
        self.height = height
        self.ghost_renderer = ghost_renderer

        # Create renderer for individual views
        self.renderer = create_renderer(model, width, height)

        # Setup cameras
        self.cam_configs = get_multi_cam_configs()
        self.cameras = []
        for name, az, el, dist, lookat in self.cam_configs:
            cam = create_free_camera(az, el, dist, lookat)
            self.cameras.append((name, cam))

        print(f"[MultiCam] Configured {len(self.cameras)} camera views: {[c[0] for c in self.cameras]}")

    def render_grid(self, data, scene_option=None):
        """Render all cameras and return a stitched grid image."""
        frames = []

        for name, cam in self.cameras:
            # Update scene with this camera
            self.renderer.update_scene(data, camera=cam, scene_option=scene_option)

            # Add ghosts
            if self.ghost_renderer is not None:
                self.ghost_renderer.render_ghosts(self.renderer._scene)

            # Render
            frame = self.renderer.render()
            frames.append(frame)

        # Stitch into 2x2 grid
        top_row = np.concatenate([frames[0], frames[1]], axis=1)
        bottom_row = np.concatenate([frames[2], frames[3]], axis=1)
        grid = np.concatenate([top_row, bottom_row], axis=0)

        return grid

    def close(self):
        self.renderer.close()


def render_frame(renderer, data, scene_option=None, camera_id=-1, ghost_renderer=None):
    """Render a single frame, optionally including ghost robots."""
    renderer.update_scene(data, camera=camera_id, scene_option=scene_option)

    # Add ghost geoms to the scene after update but before render
    if ghost_renderer is not None:
        ghost_renderer.render_ghosts(renderer._scene)

    return renderer.render()


def run_simulation(
    scene_path,
    goal_names,
    output_path,
    timeout_sec,
    fps,
    width,
    height,
    camera_name=None,
    multi_cam=False,
    verbose=True,
    control_every_n_steps=30,
):
    """
    Run simulation and record to MP4.

    Args:
        scene_path: Path to MuJoCo scene XML
        goal_names: List of goal names to execute in sequence
        output_path: Output MP4 file path
        timeout_sec: Maximum wall-clock time in seconds before stopping
        fps: Frames per second for output video
        width: Video width in pixels
        height: Video height in pixels
        camera_name: Optional camera name from scene XML
        multi_cam: If True, render 2x2 grid of multiple camera angles
        verbose: Print progress updates
        control_every_n_steps: Run MPPI every N simulation steps (default: 30)

    Returns:
        dict with statistics about the recording
    """
    import imageio

    # Load model and create controller
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)
    controller = BartenderController(model, data, scene_path,
                                     control_every_n_steps=control_every_n_steps)

    # Create ghost renderer to show goal positions
    ghost_renderer = GhostRenderer(model, controller.goals)

    # Create renderer(s) based on mode
    if multi_cam:
        # Multi-cam mode: each view is width x height, output is 2x2 grid
        multi_renderer = MultiCamRenderer(model, width, height, ghost_renderer)
        renderer = None
        camera_id = None
        output_width = width * 2
        output_height = height * 2
    else:
        # Single camera mode
        renderer = create_renderer(model, width, height)
        camera_id = setup_camera(model, camera_name)
        multi_renderer = None
        output_width = width
        output_height = height

    # Scene options for nicer rendering
    scene_option = mujoco.MjvOption()
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False

    # Start goal sequence
    controller.plan_to_goals(goal_names)

    # Recording state - stream frames directly to disk to avoid memory accumulation
    frame_interval = 1.0 / fps
    next_frame_time = 0.0
    goals_completed = 0
    frame_count = 0

    # Create video writer (streams frames to disk instead of buffering in memory)
    writer = imageio.get_writer(
        output_path,
        fps=fps,
        codec='libx264',
        quality=8,
        output_params=['-pix_fmt', 'yuv420p'],
    )

    # Timing
    start_wall_time = time.time()

    if verbose:
        print(f"[Recorder] Starting simulation")
        print(f"[Recorder]   Scene: {scene_path}")
        print(f"[Recorder]   Goals: {goal_names}")
        print(f"[Recorder]   Timeout: {timeout_sec}s (wall-clock)")
        print(f"[Recorder]   Control every: {control_every_n_steps} steps")
        if multi_cam:
            print(f"[Recorder]   Output: {output_path} ({output_width}x{output_height} @ {fps}fps) [2x2 multi-cam]")
        else:
            print(f"[Recorder]   Output: {output_path} ({output_width}x{output_height} @ {fps}fps)")
        print()

    # Main simulation loop
    step_count = 0
    control_step_counter = 0
    last_goal_index = 0
    last_progress_update = 0
    interrupted = False

    try:
        while True:
            sim_time = data.time
            elapsed_wall = time.time() - start_wall_time

            # Update progress bars (every 0.1s of wall time)
            if verbose and elapsed_wall - last_progress_update >= 0.1:
                print_progress(
                    goal_current=controller.current_goal_index,
                    goal_total=len(goal_names),
                    elapsed_wall=elapsed_wall,
                    timeout_sec=timeout_sec,
                    sim_time=sim_time,
                )
                last_progress_update = elapsed_wall

            # Check termination conditions
            if not controller.sequence_active:
                if verbose:
                    # Final progress update
                    print_progress(len(goal_names), len(goal_names), elapsed_wall, timeout_sec, sim_time)
                    print(f"\n[Recorder] All goals completed at sim_t={sim_time:.2f}s (wall={elapsed_wall:.1f}s)")
                break

            if elapsed_wall >= timeout_sec:
                if verbose:
                    print(f"\n[Recorder] Timeout reached: wall={elapsed_wall:.1f}s, sim_t={sim_time:.2f}s")
                break

            # Track goal progress (for logging goal completions)
            if controller.current_goal_index != last_goal_index:
                goals_completed = controller.current_goal_index
                last_goal_index = controller.current_goal_index

            # Execute control step (only compute MPPI every N steps)
            if control_step_counter % control_every_n_steps == 0:
                controller.execute_step()
            control_step_counter += 1

            mujoco.mj_step(model, data)
            step_count += 1

            # Record frame at appropriate intervals (based on sim time for realtime playback)
            if sim_time >= next_frame_time:
                if multi_cam:
                    frame = multi_renderer.render_grid(data, scene_option)
                else:
                    frame = render_frame(renderer, data, scene_option, camera_id, ghost_renderer)
                writer.append_data(frame)
                frame_count += 1
                next_frame_time += frame_interval

        # Capture final frame (only on normal completion)
        if frame_count > 0:
            if multi_cam:
                frame = multi_renderer.render_grid(data, scene_option)
            else:
                frame = render_frame(renderer, data, scene_option, camera_id, ghost_renderer)
            writer.append_data(frame)
            frame_count += 1

    except KeyboardInterrupt:
        interrupted = True
        if verbose:
            print(f"\n[Recorder] Interrupted! Saving partial video...")

    finally:
        # Always finalize video file to save recorded frames
        end_wall_time = time.time()
        final_sim_time = data.time
        writer.close()

    if verbose:
        print(f"[Recorder] Saved {frame_count} frames to {output_path}")

    # Statistics
    stats = {
        'frames': frame_count,
        'sim_time': final_sim_time,
        'wall_time': end_wall_time - start_wall_time,
        'steps': step_count,
        'goals_total': len(goal_names),
        'goals_completed': goals_completed if controller.sequence_active else len(goal_names),
        'completed': not controller.sequence_active and not interrupted,
        'interrupted': interrupted,
        'output_path': output_path,
        'video_duration': frame_count / fps,
    }

    if verbose:
        status = "Recording interrupted (partial video saved)" if interrupted else "Recording complete!"
        print(f"\n[Recorder] {status}")
        print(f"[Recorder]   Video duration: {stats['video_duration']:.1f}s")
        print(f"[Recorder]   Sim time: {stats['sim_time']:.2f}s")
        print(f"[Recorder]   Wall time: {stats['wall_time']:.1f}s")
        print(f"[Recorder]   Goals: {stats['goals_completed']}/{stats['goals_total']} completed")
        print(f"[Recorder]   Output: {output_path}")

    # Cleanup
    if multi_cam:
        multi_renderer.close()
    else:
        renderer.close()

    return stats


def main():
    parser = argparse.ArgumentParser(
        description='Record robot simulation to MP4',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --goals serving_position2 serving_position1 serving_position4 serving_position5 serving_position3 --timeout 120 --output my_simulation.mp4 --scene scenes/bartender_scene_v2.xml --multi-cam
  %(prog)s --goals serving_position1 --timeout 30 --output recording.mp4
  %(prog)s --scene scenes/simple_scene.xml --goals serving_position
        """
    )

    parser.add_argument(
        '--scene', '-s',
        default='scenes/bartender_scene_v2.xml',
        help='Path to MuJoCo scene XML (default: scenes/bartender_scene_v2.xml)'
    )
    parser.add_argument(
        '--goals', '-g',
        nargs='+',
        required=True,
        help='Goal names to execute in sequence'
    )
    parser.add_argument(
        '--output', '-o',
        default='simulation.mp4',
        help='Output MP4 file path (default: simulation.mp4)'
    )
    parser.add_argument(
        '--timeout', '-t',
        type=float,
        default=120.0,
        help='Maximum wall-clock time in seconds (default: 120)'
    )
    parser.add_argument(
        '--fps', '-f',
        type=int,
        default=30,
        help='Frames per second (default: 30)'
    )
    parser.add_argument(
        '--width', '-W',
        type=int,
        default=1280,
        help='Video width in pixels (default: 1280)'
    )
    parser.add_argument(
        '--height', '-H',
        type=int,
        default=720,
        help='Video height in pixels (default: 720)'
    )
    parser.add_argument(
        '--camera', '-c',
        default=None,
        help='Camera name from scene XML (default: free camera)'
    )
    parser.add_argument(
        '--multi-cam', '-m',
        action='store_true',
        help='Record from multiple camera angles in a 2x2 grid (front, side, top, isometric)'
    )
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress progress output'
    )
    parser.add_argument(
        '--control-every-n-steps', '-n',
        type=int,
        default=10,
        help='Run MPPI every N simulation steps (default: 30, matching main.py)'
    )

    args = parser.parse_args()

    # Check dependencies
    if not check_dependencies():
        sys.exit(1)

    # Run simulation and record
    try:
        stats = run_simulation(
            scene_path=args.scene,
            goal_names=args.goals,
            output_path=args.output,
            timeout_sec=args.timeout,
            fps=args.fps,
            width=args.width,
            height=args.height,
            camera_name=args.camera,
            multi_cam=args.multi_cam,
            verbose=not args.quiet,
            control_every_n_steps=args.control_every_n_steps,
        )

        # Exit with appropriate code
        if stats['completed']:
            sys.exit(0)
        elif stats['interrupted']:
            sys.exit(130)  # Interrupted by user (video saved)
        else:
            sys.exit(2)  # Timeout reached

    except KeyboardInterrupt:
        # This only triggers if interrupted before run_simulation starts
        print("\n[Recorder] Interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n[Recorder] Error: {e}")
        raise


if __name__ == '__main__':
    main()
