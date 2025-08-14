import json


def build_explore_prompt():
    prompt = (
        f"You are a navigation assistant searching the target in an unknown indoor space. The indoor space is classifed into searchable spaces and entrance spaces. "
        f"The target object is hidden in a searchable space and entrance spaces lead to different searchable spaces."
        f"At each time step, you have three options:\n"
        f"1. Search a searchable space for the target. 2. Explore a entrance space for finding more room space. 3. Stop if the target object is found."
        f"Your target object is {target_object}"
        f"Current location is: '{node_labels.get(current_node, 'No semantic information')}'.\n"
        f"Here are the searchable spaces:\n{neighbors_info}\n"
        f"Here are the explorable entrance spaces:\n{neighbor_explore_entrance}\n"
        f"Already visited nodes: {', '.join(map(str, visited))}.\n"
        f"Please choose the next node from the unvisited neighbors to reach the goal efficiently.\n"
        f"Provide your response in the following JSON format:\n"
        f"{{\n"
        f'  "reasoning": "Your reasoning here.",\n'
        f'  "chosen_node": <integer>\n'
        f"}}\n"
        f"Ensure that the 'chosen_node' is an integer representing the next node ID."
    )


def nav_prompt_builder(target_object, cur_node, cur_label, cur_obs_str,
                       unexplored_searchable_space_prompt,
                       unexplored_entrance_space_prompt,
                       visited):
    system_prompt = f"""
You are a navigation assistant searching the target in an unknown indoor space. The indoor space is classifed into searchable spaces and entrance spaces. The target object is hidden in a searchable space and entrance spaces lead to different searchable spaces.
At each time step, you have three options:
1. Search a searchable space for the target. 
2. Explore a entrance space for finding more room space. 
3. Stop if the target object is found.
"""

    response_prompt = """
Provide your response in the following JSON format:
{
    "reasoning": "Your reasoning here.",
    "action": "Search"|"Explore"|"Stop",
    "chosen_node": <integer>
}
Ensure that the 'chosen_node' is an integer representing the next node ID, if your action is 'Stop', your node ID is -1.
"""

    user_prompt = f"""
Here is your target and status information:
Your target object: 
    {target_object}.
Current location information: 
    Node_id: {cur_node}. 
    Label: {cur_label}.
    Current observation: {cur_obs_str}
The searchable spaces:
    {unexplored_searchable_space_prompt}
The explorable entrance spaces:
    {unexplored_entrance_space_prompt}
Already visited nodes: 
    {', '.join(map(str, visited))}
Please choose the next node id from the searchable or explorable spaces to find the target efficiently.
"""

    nav_prompt = f"""
{system_prompt}
{user_prompt}
{response_prompt}
"""
    return nav_prompt


def agent_status_prompt_builder(agents_status):
    status_dict = dict()
    for idx, status in enumerate(agents_status):
        status_dict.update({
            f"Agent {idx+1}": {
                "current position": f"{status['cur_pos_id']}",
                "current_label": f"{status['cur_label']}",
                "current observation": f"{status['cur_obs']}",
                "distance to unexplored spaces": f"{status['ego_distances']}"
            }
        })

    status_str = json.dumps(status_dict, indent=4, ensure_ascii=False)
    return status_str


def swarm_nav_prompt_builder(target_object,unexplored_searchable_space_prompt,unexplored_entrance_space_prompt, visited, agents_status):
    system_prompt = f"""
You are a navigation assistant controlling TWO drones searching the target in an unknown indoor space. The indoor space is classifed into searchable spaces and entrance spaces. The target object is hidden in one of the searchable space and entrance spaces lead to different searchable spaces.
You need to quickly find the target, meaning that you need to search the searchable space with high probability to find the target. 
If the existing searchable spaces are all less likely to find the target, you need to explore entrance space to find more searchable spaces.
For example, if the target is podium, you may no need to search the space like restroom or kitchen.
The information between drones is shared, and once one of the drones find the target, the task is considered successful.
For each drone, at each time step, you have three action options:
1. Search a searchable space for the target. 
2. Explore a entrance space for finding more room space. 
3. Stop if the target object is found.
Your task is to assign each drone a action option for the next action. 
"""
    task_planning_rule_prompt = f"""
The task assignment principles are:
1. The drone should prioritize exploring explorable/searchable spaces where the target is most likely to appear. If the space is less likely to have the target, its exploration priority is low.

2. Avoid assigning the same node's task to multiple drone simultaneously.
"""

    response_prompt = """
Provide your response in the following JSON format:
{
    "Drone <ID1>": 
    {
        "reasoning": "Your reasoning here.",
        "action": "Search"|"Explore"|"Stop",
        "chosen_node": <integer>
    },
    "Drone <ID2>":
    {
        "reasoning": "Your reasoning here.",
        "action": "Search"|"Explore"|"Stop",
        "chosen_node": <integer>
    },
    ...
}
Ensure that the 'chosen_node' is an integer representing the next node ID, if your action is 'Stop', your node ID is -1.
"""

    swarm_status = ""
    swarm_unexplored_searchable_space_prompt = ""
    swarm_unexplored_entrance_space_prompt = ""

    target_prompt = f"""
Here is your target and status information:
Your target object: 
    {target_object}.
The searchable spaces:
    {unexplored_searchable_space_prompt}
The explorable entrance spaces:
    {unexplored_entrance_space_prompt}
Already visited nodes: 
    {', '.join(map(str, visited))}
Please choose the next node id from the searchable or explorable spaces to find the target efficiently.
"""

    agents_status_prompt = f"""
The status of each agent is:
{agent_status_prompt_builder(agents_status)}
    """

    nav_prompt = f"""
{system_prompt}
{task_planning_rule_prompt}
{target_prompt}
{agents_status_prompt}
{response_prompt}
"""
    return nav_prompt

