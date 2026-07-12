"""Entry point for the layered MuJoCo Franka teleoperation application."""

from teleop.app import parse_args, run


if __name__ == "__main__":
    run(parse_args())
