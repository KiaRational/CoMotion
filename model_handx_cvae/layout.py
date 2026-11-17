DEFAULT_LAYOUT = {"h_root": (0, 3),       # human wrist (root joint) position, metres
                  "h_rot": (3, 9),        # human wrist rotation, "6D" form (first 2 columns of a rotation matrix)
                  "h_pose": (9, 99),      # 15 finger joints x 6D rotation
                  "h_joints": (99, 162),  # 21 hand joint positions x 3
                  "r_pos": (162, 165),    # robot palm position
                  "r_rot": (165, 171),    # robot palm rotation, 6D
                  "r_joints": (171, 193), # 22 Shadow-hand joint angles (radians)
                  "o_pos": (193, 196),    # object position
                  "o_rot": (196, 202),    # object rotation, 6D
                  "h_sd": (202, 265),     # 21 vectors: each human joint -> nearest object-surface point
                  "r_kp": (265, 283),     # 6 robot keypoints (palm + 5 fingertips): positions
                  "r_sd": (283, 301),     # 6 vectors: each robot keypoint -> nearest object-surface point
                  "contact": (301, 303)}  # [human touches object, robot touches object], 0 or 1


def agent_columns(layout=DEFAULT_LAYOUT):
    """
    Split the 303 columns into the three agents.
    Returns [human columns (226), robot columns (68), object columns (9)]
    The distance vectors and the contact flag of a hand belong to that hand.
    """

    cols = lambda *keys: [i for k in keys for i in range(*layout[k])]
    c = layout["contact"][0]
    human = sorted(cols("h_root", "h_rot", "h_pose", "h_joints", "h_sd") + [c])
    robot = sorted(cols("r_pos", "r_rot", "r_joints", "r_kp", "r_sd") + [c + 1])
    obj = sorted(cols("o_pos", "o_rot"))
    return [human, robot, obj]