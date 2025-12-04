# Bartender Robot - MPPI + RRT* Motion Planning

Framework for bartender robot motion planning with modular global and local planners.

## Architecture

```
├── main.py                     # Entry point with MuJoCo simulation
├── controller.py               # Coordinates global and local planners
├── planners/
│   ├── global_planner.py       # RRT* path planning
│   ├── local_planner.py        # MPPI trajectory tracking
│   └── controllers/mppi/       # MPPI implementation (core, costs, config)
├── config/goals.yaml           # Goal configurations per scene
├── scenes/
│   ├── *.xml                   # MuJoCo scene and robot definitions
│   └── assets/                 # 3D models and textures
└── utils/visualizer.py         # Path visualization in viewer
```

**Flow**: Global planner (RRT*) computes waypoint path → Local planner (MPPI) tracks path with collision avoidance → Controller applies control to MuJoCo simulation

## Usage

Install dependencies:
```bash
pip install -r requirements.txt
```

Run the simulation:
```bash
python main.py
```
