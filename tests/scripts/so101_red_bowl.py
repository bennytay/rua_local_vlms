# %% Where are they?
found = [robot.measure(m) for m in robot.find('agentview', 'red bowl')]
bowl = found[0]
plate = robot.measure('plate')
print(bowl)
print(plate)
print(robot.state())
# %% The bowl is wider than the gripper, so I grasp it by the rim.
x, y = bowl.center[0], bowl[1]
rim = y - bowl.size[0] / 2 + 0.004
print(robot.goto((x, rim, 0.12), pitch=90, yaw=0, grip='open'))
print(robot.goto((x, rim, 0.012)))
print(robot.gripper('close'))
# %% I carry it over the plate, lower it and let go.
print(robot.goto(by=(0, 0, 0.10)))
print(robot.goto((plate.center[0], plate.center[1] + rim - y, 0.12)))
plate = robot.measure(plate)
print(plate)
print(robot.goto((plate.center[0], plate.center[1] + rim - y, 0.04)))
print(robot.gripper('open'))
print(robot.goto(by=(0, 0, 0.08)))
robot.look()
