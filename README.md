# Bartender Robot - MPPI + RRT* Motion Planning

Framework for bartender robot motion planning with modular global and local planners.

## Architecture

```
├── assets/
├── config/
│   └── goals.yaml              # Configurable goal configurations (qpos)
├── planners/
│   ├── global_planner.py       # Global planner (RRT*)
│   ├── local_planner.py        # Local planner (MPPI wrapper)
│   └── controllers/            # Control backends (e.g., MPPI)
├── utils/
│   └── visualizer.py           # Goal visualization (ghost robot) in MuJoCo viewer
├── scripts/                    
├── controller.py               # Main controller coordinating planners
└── main.py                     # Main script
```

## Usage

Install dependencies:
```bash
pip install -r requirements.txt
```

Run the simulation:
```bash
python main.py
```
