"""Stable scene/task identifiers shared across project subsystems."""

BLOCK_TO_PLATE_TASK = "Blue block -> plate"
CUBE_TO_PLATE_TASK = "Cube -> plate"
BALL_TO_PLATE_TASK = "Ball -> plate"
CYLINDER_TO_PLATE_TASK = "Cylinder -> plate"
ADJUST_BOTTLE_TASK = "Stand up the fallen bottle"
CLICK_BELL_TASK = "Click the bell"
PRESS_BUTTON_TASK = "Press the button"
PRESS_POWER_STRIP_TASK = "Press the power strip button"
INSERT_CHARGER_TASK = "Insert the charger plug"
INSERT_OBJECT_TASK = "Insert the object"
BANANA_TO_PLATE_TASK = "Banana -> plate"
BANANA_TO_BOWL_TASK = "Banana -> bowl"
STRAWBERRY_TO_PLATE_TASK = "Strawberry -> plate"
STRAWBERRY_TO_BOWL_TASK = "Strawberry -> bowl"
PEAR_TO_PLATE_TASK = "Pear -> plate"
PEAR_TO_BOWL_TASK = "Pear -> bowl"
FRUIT_RECEPTACLE_TASKS = (
    BANANA_TO_PLATE_TASK,
    BANANA_TO_BOWL_TASK,
    STRAWBERRY_TO_PLATE_TASK,
    STRAWBERRY_TO_BOWL_TASK,
    PEAR_TO_PLATE_TASK,
    PEAR_TO_BOWL_TASK,
)
PLACE_OBJECT_ON_PAPER_TASK = "Place the object on the paper region"
STACK_COLORED_BLOCKS_TASK = "Stack the red, green, and purple blocks"
ROTATE_KNOB_TASK = "Rotate the knob clockwise 90 degrees"

__all__ = (
    "ADJUST_BOTTLE_TASK",
    "BALL_TO_PLATE_TASK",
    "BANANA_TO_BOWL_TASK",
    "BANANA_TO_PLATE_TASK",
    "BLOCK_TO_PLATE_TASK",
    "CUBE_TO_PLATE_TASK",
    "CLICK_BELL_TASK",
    "CYLINDER_TO_PLATE_TASK",
    "INSERT_CHARGER_TASK",
    "INSERT_OBJECT_TASK",
    "FRUIT_RECEPTACLE_TASKS",
    "PEAR_TO_BOWL_TASK",
    "PEAR_TO_PLATE_TASK",
    "PLACE_OBJECT_ON_PAPER_TASK",
    "STACK_COLORED_BLOCKS_TASK",
    "ROTATE_KNOB_TASK",
    "PRESS_BUTTON_TASK",
    "PRESS_POWER_STRIP_TASK",
    "STRAWBERRY_TO_BOWL_TASK",
    "STRAWBERRY_TO_PLATE_TASK",
)
