
class Drone:
    def __init__(self, start_pos_node=None, start_pos=None, pos_label=None, pos_obs=None):
        self.pos_id = start_pos_node
        self.pos_label = pos_label
        self.pos_obs = pos_obs
        self.pos = start_pos
        self.history_traj = [start_pos_node]

    def update_status(self, pos_node, pos, pos_label, pos_obs):
        self.pos_id = pos_node
        self.pos_label = pos_label
        self.pos_obs = pos_obs
        self.pos = pos
        self.history_traj.append(pos_node)

    def print_status(self):
        pass

