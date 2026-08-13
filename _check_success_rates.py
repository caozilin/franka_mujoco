import json
from collections import defaultdict

tasks = [
    {
        'name': 'ur5e geometry_region_cube',
        'path': r'g:\Code\franka_mujoco\datasets\v1\ur5e\geometry_region_cube\geometry_region_cube\counterfactual_trials.jsonl',
        'target_axes': [('y', -10, -1), ('y', 30, 1)],  # axis, angle_deg, direction
    },
    {
        'name': 'xarm7 geometry_region_cube',
        'path': r'g:\Code\franka_mujoco\datasets\v1\xarm7\geometry_region_cube\geometry_region_cube\counterfactual_trials.jsonl',
        'target_axes': [('y', -30, -1), ('y', 20, 1)],
    },
    {
        'name': 'xarm7 geometry_plate_ball',
        'path': r'g:\Code\franka_mujoco\datasets\v1\xarm7\geometry_plate_ball\geometry_plate_ball\counterfactual_trials.jsonl',
        'target_axes': [('x', -30, -1), ('x', 20, 1)],
    },
]

for task in tasks:
    print(f"=== {task['name']} ===")
    with open(task['path'], 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Group by (axis, direction, angle_deg)
    groups = defaultdict(list)
    for line in lines:
        try:
            entry = json.loads(line)
        except:
            continue
        spec = entry.get('spec', {})
        axis = spec.get('axis', '?')
        direction = spec.get('direction', 0)
        angle_deg = spec.get('angle_deg', 0)
        key = (axis, direction, angle_deg)
        groups[key].append(entry.get('task_success', False))

    # Show all unique keys
    print("  All (axis, dir, angle_deg) -> count, success_rate:")
    for key in sorted(groups.keys()):
        results = groups[key]
        total = len(results)
        passed = sum(1 for r in results if r)
        pct = (passed / total * 100) if total > 0 else 0
        print(f"    axis={key[0]}, dir={key[1]:+d}, angle={key[2]:+d} deg -> {passed}/{total} ({pct:.1f}%)")

    print()

    # Show target axes
    for axis_name, target_deg, target_dir in task['target_axes']:
        key = (axis_name, target_dir, target_deg)
        if key in groups:
            results = groups[key]
            total = len(results)
            passed = sum(1 for r in results if r)
            pct = (passed / total * 100) if total > 0 else 0
            print(f"  >>> {axis_name} {target_deg:+d} deg (dir={target_dir:+d}): {passed}/{total} ({pct:.1f}%)")
        else:
            print(f"  >>> {axis_name} {target_deg:+d} deg (dir={target_dir:+d}): NOT FOUND")
    print()