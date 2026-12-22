# %% I look for the red bowl next to the ramekin (the one further left), and the plate.
found = [robot.measure(m) for m in robot.find('agentview', 'red bowl')]
bowl = max(found, key=lambda b: b.center[1])
plate = robot.measure('plate')
print(bowl)
print(plate)
# %% The bowl is wider than the gripper, so I grasp it by the rim.
x, y, _ = bowl.center
rim = y - bowl.size[0] / 2
robot.goto((x, rim, 0.12), pitch=90, yaw=0, grip='open')
robot.goto((x, rim, 0.025))
print(robot.gripper('close'))
# %% I carry it over the plate, lower it and let go.
robot.goto(by=(0, 0, 0.10))
robot.goto((plate.center[0], plate.center[1] + rim - y, 0.12))
robot.goto(by=(0, 0, -0.07))
print(robot.gripper('open'))
robot.goto(by=(0, 0, 0.08))
