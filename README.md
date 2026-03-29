# Bartender Robot Motion Planning

Hierarchical motion planning for a mobile manipulator using the [Google Robot](https://github.com/google-deepmind/mujoco_menagerie/tree/main/google_robot) in MuJoCo.

- **Global Planner**: Bidirectional Informed RRT* for collision-free base paths
- **Local Planner**: MPPI with GPU-accelerated rollouts (12k samples/step via JAX + MJX)
- **Constraints**: Collision avoidance, spill prevention, tucked arm pose

## Structure

```
main.py                      # Entry point with MuJoCo viewer
controller.py                # Coordinates global/local planners
planners/
├── global_planner.py        # Bidirectional Informed RRT*
├── local_planner.py         # MPPI trajectory tracking
└── controllers/mppi/        # MPPI core, costs, config
scenes/                      # MuJoCo XMLs and mesh assets
config/goals.yaml            # Goal configurations
```

## Usage

```bash
pip install -r requirements.txt
python main.py
```

## Demo

<video src="https://github.com/sherifnafie/mppi_rrt_pipeline/releases/download/video/demo.mp4" controls width="100%"></video>

[Direct video link](https://github.com/sherifnafie/mppi_rrt_pipeline/releases/download/video/demo.mp4)

![demo](demo_screenshot.png)
