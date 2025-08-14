import networkx as nx
from drone_manager import Drone
from typing import List


class MapManager:
    def __init__(self, G: nx.Graph, agents: List[Drone] = None):
        self.agents = agents
        self.unexplored_searchable_space = []
        self.unexplored_entrance_space = []
        self.explored_space = []
        self.graph = G
        self.explored_graph = nx.Graph()

    def expand_explored_graph(self,node_idx):
        if node_idx not in self.explored_graph.nodes:
            self.explored_graph.add_node(node_idx, **self.graph.nodes[node_idx])

        for nbr in self.graph.neighbors(node_idx):
            if nbr not in self.explored_graph.nodes:
                self.explored_graph.add_node(nbr, **self.graph.nodes[nbr])

            if self.explored_graph.has_edge(node_idx, nbr) or self.explored_graph.has_edge(nbr, node_idx):
                continue

            edge_attr = self.graph.get_edge_data(node_idx, nbr)
            self.explored_graph.add_edge(node_idx, nbr, **edge_attr)

    def explore_space(self, node_id):
        unexplored_searchable_space = set(self.unexplored_searchable_space)
        unexplored_entrance_space = set(self.unexplored_entrance_space)
        explored_space = set(self.explored_space)

        # update explored node id
        if node_id in unexplored_searchable_space:
            unexplored_searchable_space.remove(node_id)
        elif node_id in unexplored_entrance_space:
            unexplored_entrance_space.remove(node_id)

        explored_space.add(node_id)

        # update explored graph
        self.expand_explored_graph(node_id)

        # add unexplored node id
        neighbor_ids = self.graph.neighbors(node_id)
        for nbr_id in neighbor_ids:
            nbr_info = self.graph.nodes[nbr_id]
            nbr_type = nbr_info['node_type']
            if nbr_id in explored_space:
                continue

            if nbr_type == 0:
                unexplored_entrance_space.add(nbr_id)
            elif nbr_type == 1:
                unexplored_searchable_space.add(nbr_id)

        self.explored_space = list(explored_space)
        self.unexplored_searchable_space = list(unexplored_searchable_space)
        self.unexplored_entrance_space = list(unexplored_entrance_space)

    def get_unexplored_space_id(self):
        return self.unexplored_searchable_space, self.unexplored_entrance_space

    def get_unexplored_spce_info(self):
        unexplored_searchable_space_info = {}
        unexplored_entrance_space_info = {}

        for id in self.unexplored_searchable_space:
            unexplored_searchable_space_info[id] = self.graph.nodes[id]

        for id in self.unexplored_entrance_space:
            unexplored_entrance_space_info[id] = self.graph.nodes[id]

        return unexplored_searchable_space_info, unexplored_entrance_space_info

    def get_explored_space_id(self):
        return self.explored_space

    def get_shortest_step_path_subgraph(self, n1, n2):
        if n1 in self.explored_graph.nodes and n2 in self.explored_graph.nodes:
            shortest_path = nx.shortest_path(self.explored_graph, n1, n2)
            shortest_path_len = nx.shortest_path_length(self.explored_graph, n1, n2)

            return shortest_path, shortest_path_len
        else:
            return None, None

    def get_unexplored_shortest_step_path(self, node_id):
        # 计算node id到所有unexplored node的距离
        shortest_dists = {}
        unexplored_searchable_nodes, unexplored_entrance_nodes = self.get_unexplored_space_id(node_id)
        for unid in unexplored_searchable_nodes:
            _, dist = self.get_shortest_step_path_subgraph(node_id, unid)
            shortest_dists[unid] = dist

        for unid in unexplored_entrance_nodes:
            _, dist = self.get_shortest_step_path_subgraph(node_id, unid)
            shortest_dists[unid] = dist

        return shortest_dists

    def get_node_observations(self, node_id):
        obs_list = self.graph.nodes[node_id]['obs']

        return obs_list

    def get_node_distance(self, source_node, target_node=None):
        distances = nx.shortest_path_length(self.graph, source_node, target_node)
        return distances

    def get_agents_status(self, agent_id=None):
        all_agent_status = []

        if agent_id is not None:
            status = {}
            agent = self.agents[agent_id]
            status['ego_distances'] = nx.shortest_path_length(agent.pos_id)
            status['cur_pos'] = agent.pos_id
            status['cur_obs'] = agent.pos_obs
            status['cur_label'] = agent.pos_label
            status['history_traj'] = agent.history_traj
            all_agent_status.append(status)
        else:
            for agent in self.agents:
                status = {}
                status['ego_distances'] = nx.shortest_path_length(agent.pos_id)
                status['cur_pos'] = agent.pos_id
                status['cur_obs'] = agent.pos_obs
                status['cur_label'] = agent.pos_label
                status['history_traj'] = agent.history_traj
                all_agent_status.append(status)

        return all_agent_status


class MapManagerV2:     # v2 is for swarm
    def __init__(self, G: nx.Graph, agents: List[Drone] = None):
        self.agents = agents
        self.unexplored_searchable_space = []
        self.unexplored_entrance_space = []
        self.explored_space = []
        self.graph = G
        self.explored_graph = nx.Graph()

        # self.init_map()

    def init_map(self):
        for agent in self.agents:
            curr_pos = agent.pos_id
            self.explore_space(curr_pos)

    def expand_explored_graph(self, node_idx):
        if node_idx not in self.explored_graph.nodes:
            self.explored_graph.add_node(node_idx, **self.graph.nodes[node_idx])

        for nbr in self.graph.neighbors(node_idx):
            if nbr not in self.explored_graph.nodes:
                self.explored_graph.add_node(nbr, **self.graph.nodes[nbr])

            if self.explored_graph.has_edge(node_idx, nbr) or self.explored_graph.has_edge(nbr, node_idx):
                continue

            edge_attr = self.graph.get_edge_data(node_idx, nbr)
            self.explored_graph.add_edge(node_idx, nbr, **edge_attr)

    def explore_space(self, node_id):
        unexplored_searchable_space = set(self.unexplored_searchable_space)
        unexplored_entrance_space = set(self.unexplored_entrance_space)
        explored_space = set(self.explored_space)

        # update explored node id
        if node_id in unexplored_searchable_space:
            unexplored_searchable_space.remove(node_id)
        elif node_id in unexplored_entrance_space:
            unexplored_entrance_space.remove(node_id)

        explored_space.add(node_id)

        # update explored graph
        self.expand_explored_graph(node_id)

        # add unexplored node id
        neighbor_ids = self.graph.neighbors(node_id)
        for nbr_id in neighbor_ids:
            nbr_info = self.graph.nodes[nbr_id]
            nbr_type = nbr_info['node_type']
            if nbr_id in explored_space:
                continue

            if nbr_type == 0:
                unexplored_entrance_space.add(nbr_id)
            elif nbr_type == 1:
                unexplored_searchable_space.add(nbr_id)

        self.explored_space = list(explored_space)
        self.unexplored_searchable_space = list(unexplored_searchable_space)
        self.unexplored_entrance_space = list(unexplored_entrance_space)

    def get_unexplored_space_id(self):
        return self.unexplored_searchable_space, self.unexplored_entrance_space

    def get_unexplored_spce_info(self):
        unexplored_searchable_space_info = {}
        unexplored_entrance_space_info = {}

        for id in self.unexplored_searchable_space:
            unexplored_searchable_space_info[id] = self.graph.nodes[id]

        for id in self.unexplored_entrance_space:
            unexplored_entrance_space_info[id] = self.graph.nodes[id]

        return unexplored_searchable_space_info, unexplored_entrance_space_info

    def get_explored_space_id(self):
        return self.explored_space

    def get_shortest_step_path_subgraph(self, n1, n2):
        if n1 in self.explored_graph.nodes and n2 in self.explored_graph.nodes:
            shortest_path = nx.shortest_path(self.explored_graph, n1, n2)
            shortest_path_len = nx.shortest_path_length(self.explored_graph, n1, n2)

            return shortest_path, shortest_path_len
        else:
            return None, None

    def get_unexplored_shortest_step_path(self, node_id):
        # 计算node id到所有unexplored node的距离
        shortest_dists = {}
        unexplored_searchable_nodes, unexplored_entrance_nodes = self.get_unexplored_space_id(node_id)
        for unid in unexplored_searchable_nodes:
            _, dist = self.get_shortest_step_path_subgraph(node_id, unid)
            shortest_dists[unid] = dist

        for unid in unexplored_entrance_nodes:
            _, dist = self.get_shortest_step_path_subgraph(node_id, unid)
            shortest_dists[unid] = dist

        return shortest_dists

    def get_node_observations(self, node_id):
        obs_list = self.graph.nodes[node_id]['obs']

        return obs_list

    def get_node_label(self, node_id):
        node_label = self.graph.nodes[node_id]['label']

        return node_label

    def get_node_position(self, node_id):
        node_position = self.graph.nodes[node_id]['pos']

        return node_position

    def get_agents_status(self, agent_id=None):
        all_agent_status = []

        if agent_id is not None:
            agent_id_list = [agent_id]
        else:
            agent_id_list = list(range(len(self.agents)))

        for agent_id in agent_id_list:
            agent = self.agents[agent_id]
            status = {
                'ego_distances': nx.shortest_path_length(self.graph, agent.pos_id),
                'cur_pos_id': agent.pos_id,
                'cur_obs': agent.pos_obs,
                'cur_label': agent.pos_label,
                'cur_pos': agent.pos,
                'history_traj': agent.history_traj
            }

            all_agent_status.append(status)

        return all_agent_status

    def roll_out(self, next_waypoints):
        for idx in range(len(next_waypoints)):
            next_node = next_waypoints[idx]
            next_label = self.get_node_label(next_node)
            next_obs = self.get_node_observations(next_node)
            next_pos = self.get_node_position(next_node)
            self.agents[idx].update_status(pos_node=next_node, pos=next_pos, pos_label=next_label, pos_obs=next_obs)
            self.explore_space(next_node)


