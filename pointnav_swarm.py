import open3d as o3d
import numpy as np
import networkx as nx
import pickle
import json
import os
from openai import OpenAI
import sys

from explore_manager import MapManagerV2
from prompt_manager import nav_prompt_builder,swarm_nav_prompt_builder
from drone_manager import Drone


def load_semantic_info(json_path):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            semantic_data = json.load(f)
    except Exception as e:
        print(f"Error loading semantic info: {e}", file=sys.stderr)
        return {}

    if isinstance(semantic_data, list):
        semantic_dict = {}
        for item in semantic_data:
            node_id = item.get('node_id')
            label = item.get('label', 'No semantic information available.')
            if node_id is not None:
                semantic_dict[node_id] = label
            else:
                print(f"Warning: Node item missing 'node_id' field: {item}", file=sys.stderr)
        return semantic_dict
    elif isinstance(semantic_data, dict):
        return semantic_data
    else:
        raise ValueError(
            "JSON file structure is unexpected. It should be a dictionary or a list of dictionaries with 'node_id' and 'label' fields.")


def initialize_qwen_client(api_key):
    try:
        client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        return client
    except Exception as e:
        print(f"Error initializing Qwen client: {e}", file=sys.stderr)
        sys.exit(1)


def generate_swarm_path_step_by_step(client, target_object, graph, agents, json_output_path="path_steps.json"):
    # 初始化地图和智能体状态
    map_manager = MapManagerV2(graph, agents)
    map_manager.roll_out([23, 0])       # 初始化roll out

    # 超参数定义
    MAX_RETRIES = 3
    MAX_TOTAL_STEPS = len(graph.nodes) * 2

    steps_record = []
    stop_flag = False
    allow_revisit = False
    step_count = 0.0
    while step_count < MAX_TOTAL_STEPS and not stop_flag:
        # 获取环境状态
        visited = set(map_manager.explored_space)
        unexplored_searchable_space_info, unexplored_entrance_space_info = map_manager.get_unexplored_spce_info()
        eligible_neighbors = [-1] + list(unexplored_searchable_space_info.keys())+list(unexplored_entrance_space_info.keys())

        prompt = None
        if len(eligible_neighbors) > 0:
            # 获取agent状态
            agents_status = map_manager.get_agents_status()
            for agent_status in agents_status:
                ego_distances = {node: agent_status['ego_distances'][node] for node in eligible_neighbors[1:]}      # only keep unexplored node distance
                agent_status['ego_distances'] = ego_distances

            # 构建prompt
            unexplored_searchable_space_prompt = [f"Node {n}: {unexplored_searchable_space_info[n]['label']}." for n in unexplored_searchable_space_info]
            unexplored_entrance_space_prompt = [f"Node {n}: {unexplored_entrance_space_info[n]['label']}." for n in unexplored_entrance_space_info]

            unexplored_searchable_space_prompt = "\n    ".join(unexplored_searchable_space_prompt)
            unexplored_entrance_space_prompt = "\n    ".join(unexplored_entrance_space_prompt)

            prompt = swarm_nav_prompt_builder(target_object, unexplored_searchable_space_prompt, unexplored_entrance_space_prompt, visited, agents_status)

        # 打印当前状态
        # print(f"\nCurrent Node: {current_node}")
        print(f"""
################## Prompt ###############
Current prompt: {prompt}
""")

        retries = 0
        suggested_node = None
        while retries < MAX_RETRIES:
            try:
                print(f"Attempt {retries + 1}: Requesting next node from the model...")
                completion = client.chat.completions.create(
                    model="qwen-plus",
                    messages=[
                        {'role': 'system', 'content': 'You are a helpful navigation assistant.'},
                        {'role': 'user', 'content': prompt}
                    ],
                    # extra_body={"enable_thinking": True},
                )
                response = completion.model_dump_json()
                response_dict = json.loads(response)
                model_response = response_dict.get('choices', [{}])[0].get('message', {}).get('content', '').strip()

                print(f"Model response: '{model_response}'")

                # 尝试解析 JSON 响应
                agents_responses = []
                try:
                    response_json = json.loads(model_response)
                    for a_idx, agent_id in enumerate(response_json.keys()):
                        reasoning = response_json[agent_id].get('reasoning', '').strip()
                        next_node = response_json[agent_id].get('chosen_node', None)
                        action = response_json[agent_id].get('action', '').strip().lower()

                        if not isinstance(next_node, int):
                            raise ValueError("The 'chosen_node' is not an integer.")
                        if action not in ["stop", "search", "explore"]:
                            raise ValueError("The action is illegal!")

                        print(f"""
############ Parsed Response ###########
Parsed reasoning: {reasoning},
Parsed next node: {next_node},
Parsed action: {action}
""")

                        if next_node == -1:
                            stop_flag = True
                            step_info = {
                                "step": step_count,
                                "prompt": prompt,
                                "reasoning": reasoning,
                                "chosen_node": next_node,
                            }
                            steps_record.append(step_info)
                            print(f"Target {target_object} is found, stop searching.")
                            break

                        # parsing check
                        if next_node not in eligible_neighbors:
                            retries += 1
                            print(
                                f"Retry {retries}/{MAX_RETRIES}: Suggested node {next_node} is not a valid eligible neighbor of node {current_node}.",
                                file=sys.stderr)
                            continue

                        if next_node in visited and not allow_revisit:
                            retries += 1
                            print(
                                f"Retry {retries}/{MAX_RETRIES}: Suggested node {next_node} has already been visited and revisits are not allowed at this step.",
                                file=sys.stderr)
                            continue

                        step_info = {
                            "step": step_count,
                            "prompt": prompt,
                            "reasoning": reasoning,
                            "chosen_node": next_node,
                        }
                        steps_record.append(step_info)

                        # 添加到状态更新李彪
                        agents_responses.append(next_node)

                    # 更新状态
                    map_manager.roll_out(agents_responses)
                    step_count += 1

                    # 真机执行
                    agents_status = map_manager.get_agents_status()
                    print("############ Updated Agent Status ###########")
                    print(agents_status)

                    print(f"Moved to node {agents_responses}.")
                    break

                except json.JSONDecodeError:
                    retries += 1
                    print(
                        f"Retry {retries}/{MAX_RETRIES}: Could not parse JSON from the model's response: '{model_response}'",
                        file=sys.stderr)
                    continue
                except ValueError as ve:
                    retries += 1
                    print(
                        f"Retry {retries}/{MAX_RETRIES}: {ve}",
                        file=sys.stderr)
                    continue

            except Exception as e:
                retries += 1
                print(f"Retry {retries}/{MAX_RETRIES}: Error generating next node via Qwen API: {e}", file=sys.stderr)
                continue

        if retries >= MAX_RETRIES:
            print("Exceeded maximum retries. Attempting to fallback using graph algorithms.", file=sys.stderr)

    # 保存步骤记录到 JSON 文件
    try:
        with open(json_output_path, 'w', encoding='utf-8') as json_file:
            json.dump(steps_record, json_file, ensure_ascii=False, indent=4)
        print(f"Path steps successfully saved to {json_output_path}")
    except Exception as e:
        print(f"Error saving path steps to {json_output_path}: {e}", file=sys.stderr)

    return step_count  # 确保函数返回路径


def save_path(path, file_path):
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(path, f, ensure_ascii=False, indent=4)
        print(f"Path successfully saved to {file_path}")
    except Exception as e:
        print(f"Error saving path to {file_path}: {e}", file=sys.stderr)


def load_path(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            path = json.load(f)
        print(f"Path successfully loaded from {file_path}")
        return path
    except Exception as e:
        print(f"Error loading path from {file_path}: {e}", file=sys.stderr)
        return []


def navigation_swarm():
    graph_path = "maps\\lab_f11.pickle"
    target_object = "Podium"
    start_node_ids = [23, 0]

    # 加载场景图
    try:
        with open(graph_path, "rb") as f:
            G = pickle.load(f)
        print("Graph loaded successfully.")
    except Exception as e:
        print(f"Error loading graph file: {e}", file=sys.stderr)
        return

    qwen_api_key = os.getenv("QWEN_API_KEY")
    if not qwen_api_key:
        qwen_api_key = "sk-3ee4e46626b747ed8d818913a4d89ec0"
    client = initialize_qwen_client(qwen_api_key)
    print("Qwen client initialized successfully.")

    agents = []
    for s_id in start_node_ids:
        agents.append(Drone(s_id))

    generate_swarm_path_step_by_step(client, target_object, G, agents)


if __name__ == "__main__":
    navigation_swarm()
