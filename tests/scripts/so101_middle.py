# %% Where are they?
bowl = robot.measure(robot.find('agentview', 'red bowl')[0])
plate = robot.measure('plate')
c, p = bowl.center, plate.center
print(bowl, plate)
# %% I grasp the bowl.
print(robot.goto((c[0], c[1], 0.13), pitch=90, yaw=0, grip='open'))
print(robot.goto((c[0], c[1], bowl.top - 0.014)))
print(robot.gripper('close'))
print(robot.goto(by=(0, 0, 0.11)))
# %% I put it on the plate.
print(robot.goto((p[0], p[1], 0.13)))
print(robot.goto((p[0], p[1], 0.04)))
print(robot.gripper('open'))
print(robot.goto(by=(0, 0, 0.08)))
robot.look()
