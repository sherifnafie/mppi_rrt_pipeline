# Bartender Robot - MPPI + RRT* Motion Planning

Basic framework for bartender robot motion planning with modular global and local planners.

## Architecture

```
├── config/
│   └── waypoints.yaml          # Configurable waypoints for the robot
├── planners/
│   ├── global_planner.py       # Global planner (RRT* placeholder)
│   └── local_planner.py        # Local planner (MPPI placeholder)
├── controller.py               # Main controller coordinating planners
└── basic_test.py              # Demo script
```

## Components

### Waypoint Configuration (`config/waypoints.yaml`)
Define named waypoints with position and orientation. Easily add/modify waypoints for different tasks.

### Global Planner (`planners/global_planner.py`)
- Placeholder for RRT* algorithm
- Takes start and goal poses, returns collision-free path
- Currently uses simple linear interpolation

### Local Planner (`planners/local_planner.py`)
- Placeholder for MPPI algorithm
- Generates control commands to follow the global path
- Currently uses simple proportional control

### Controller (`controller.py`)
- Loads waypoints from configuration
- Coordinates global and local planners
- Manages execution flow

## Usage

Install dependencies:
```bash
pip install -r requirements.txt
```

Run the demo:
```bash
python basic_test.py
```

## Next Steps

- Implement RRT* in `global_planner.py`
- Implement MPPI in `local_planner.py`
- Add collision checking
- Connect to actual robot end effector state
- Implement control application to robot actuators
