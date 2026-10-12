"""Robot-agnostic cleaning planner (docs/CLEANING_PLAN.md).

Stages 1-4 (scene, traversable space, surfaces, cells) know nothing about the robot. Stages 5-8 load a robot from
clean/robots/<name>.json through clean.robot.Robot.
"""
