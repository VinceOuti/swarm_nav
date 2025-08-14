import open3d as o3d
import numpy as np
import networkx as nx
import pickle
import json
import os
from openai import OpenAI
import sys
from PIL import Image, ImageDraw, ImageFont
import tempfile
import re
import time

from explore_manager import MapManager
from prompt_manager import nav_prompt_builder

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


def get_navigation_instruction(client, current_node_id, next_node_id, semantic_info, graph):
    current_semantic = semantic_info.get(current_node_id, "No semantic information available.")
    next_semantic = semantic_info.get(next_node_id, "No semantic information available.")

    prompt = (
        f"You are a navigation assistant. You are currently at a location described as: '{current_semantic}'.\n"
        f"You need to move to a location described as: '{next_semantic}'.\n"
        f"Provide clear and concise navigation instructions for this move."
    )

    try:
        completion = client.chat.completions.create(
            model="qwen-plus",
            messages=[
                {'role': 'system', 'content': 'You are a helpful navigation assistant.'},
                {'role': 'user', 'content': prompt}
            ],
        )
        response = completion.model_dump_json()
        response_dict = json.loads(response)
        navigation_instruction = response_dict.get('choices', [{}])[0].get('message', {}).get('content', 'No instruction provided.')
        return navigation_instruction
    except Exception as e:
        print(f"Error calling Qwen API: {e}", file=sys.stderr)
        return "Unable to generate navigation instructions at this time."


def print_nodes(semantic_info):
    print("\nList of Nodes:")
    print("ID\tLabel")
    print("--\t-----")
    for node_id, label in semantic_info.items():
        print(f"{node_id}\t{label}")
    print("\n")


def select_nodes(semantic_info):
    while True:
        try:
            start_node = int(input("Enter the ID of the start node: "))
            if start_node not in semantic_info:
                print("Invalid start node ID. Please choose from the listed nodes.")
                continue
            break
        except ValueError:
            print("Please enter a valid integer for the node ID.")

    while True:
        try:
            goal_node = int(input("Enter the ID of the goal node: "))
            if goal_node not in semantic_info:
                print("Invalid goal node ID. Please choose from the listed nodes.")
                continue
            if goal_node == start_node:
                print("Goal node must be different from the start node.")
                continue
            break
        except ValueError:
            print("Please enter a valid integer for the node ID.")

    return start_node, goal_node


def create_text_texture(text, font_size=20, color=(0, 0, 0), bg_color=(255, 255, 255)):
    img = Image.new('RGBA', (200, 40), bg_color + (0,))
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except IOError:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    position = ((img.width - text_width) // 2, (img.height - text_height) // 2)

    draw.text(position, text, font=font, fill=color + (255,))

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
    img.save(temp_file.name)
    return temp_file.name


def add_text_label(label_text, position, scale=1.0):
    plane = o3d.geometry.TriangleMesh.create_box(width=0.5 * scale, height=0.3 * scale, depth=0.01 * scale)
    plane.translate((position[0], position[1], position[2] + 0.3))  # 稍微高于节点

    img_path = create_text_texture(label_text, font_size=20, color=(0, 0, 0), bg_color=(255, 255, 255))

    texture = o3d.io.read_image(img_path)
    plane.textures = [texture]

    os.remove(img_path)

    plane.triangle_uvs = o3d.utility.Vector2dVector([
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1]
    ])
    plane.triangles = o3d.utility.Vector3iVector([
        [0, 1, 2],
        [2, 3, 0]
    ])

    return plane


def initialize_visualizer():
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name='Navigation Visualization', width=1200, height=800)
    vis.get_render_option().background_color = np.asarray([0.9, 0.9, 0.9])
    vis.get_render_option().point_size = 2.0
    return vis


def add_geometry_to_visualizer(vis, geometry):
    vis.add_geometry(geometry)
    vis.poll_events()
    vis.update_renderer()


def visualize_full_graph(graph, node_positions, semantic_info, vis):

    edges = list(graph.edges())
    nodes = list(graph.nodes())

    line_set = o3d.geometry.LineSet()

    points = [node_positions[node] for node in nodes]
    line_set.points = o3d.utility.Vector3dVector(points)
    # 定义边的连接关系（基于节点索引）
    lines = [[nodes.index(edge[0]), nodes.index(edge[1])] for edge in edges]
    line_set.lines = o3d.utility.Vector2iVector(lines)
    # 设置边的颜色为灰色
    line_set.colors = o3d.utility.Vector3dVector([[0.7, 0.7, 0.7] for _ in lines])
    add_geometry_to_visualizer(vis, line_set)

    # 绘制所有节点
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.paint_uniform_color([0.8, 0.8, 0.8])  # 浅灰色
    add_geometry_to_visualizer(vis, pcd)


def load_and_visualize_point_cloud(point_cloud_path, vis):

    if not os.path.exists(point_cloud_path):
        print(f"Point cloud file not found: {point_cloud_path}", file=sys.stderr)
        return

    try:
        pcd = o3d.io.read_point_cloud(point_cloud_path)
        print(f"Point cloud loaded successfully from {point_cloud_path}.")
    except Exception as e:
        print(f"Error loading point cloud: {e}", file=sys.stderr)
        return

    # 设置点云颜色为淡灰色
    pcd.paint_uniform_color([0.5, 0.5, 0.5])
    add_geometry_to_visualizer(vis, pcd)
    print("Point cloud visualized.")


def visualize_trajectory(trajectory, node_positions, vis):

    if not trajectory or len(trajectory) < 2:
        print("Trajectory is empty or too short to visualize.", file=sys.stderr)
        return

    trajectory_points = [node_positions[node] for node in trajectory]
    trajectory_lines = [[i, i + 1] for i in range(len(trajectory_points) - 1)]

    trajectory_line_set = o3d.geometry.LineSet()
    trajectory_line_set.points = o3d.utility.Vector3dVector(trajectory_points)
    trajectory_line_set.lines = o3d.utility.Vector2iVector(trajectory_lines)
    trajectory_line_set.colors = o3d.utility.Vector3dVector([[1, 0, 0] for _ in trajectory_lines])  # 红色表示轨迹边
    add_geometry_to_visualizer(vis, trajectory_line_set)
    print("Trajectory lines added to visualization.")

    for node_id, pos in zip(trajectory, trajectory_points):
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.25)
        sphere.translate(pos)
        sphere.paint_uniform_color([0, 0, 1])  # 蓝色表示轨迹节点
        add_geometry_to_visualizer(vis, sphere)

    for i in range(len(trajectory) - 1):
        current_node = trajectory[i]
        next_node = trajectory[i + 1]
        current_pos = trajectory_points[i]
        next_pos = trajectory_points[i + 1]
        edge_label = f"{current_node}-{next_node}"
        edge_midpoint = (np.array(current_pos) + np.array(next_pos)) / 2
        label = add_text_label(edge_label, edge_midpoint, scale=1.0)
        add_geometry_to_visualizer(vis, label)


def generate_path_step_by_step(client, start_node, goal_node, semantic_info, graph, vis, save_path=None, json_output_path="path_steps.json"):

    path = [start_node]
    current_node = start_node
    visited = set()
    visited.add(current_node)
    MAX_RETRIES = 3
    MAX_TOTAL_STEPS = len(graph.nodes) * 2

    node_positions = nx.get_node_attributes(graph, "pos")

    steps_record = []

    while current_node != goal_node and len(path) < MAX_TOTAL_STEPS:
        neighbors = list(graph.neighbors(current_node))
        if not neighbors:
            print(f"Node {current_node} has no neighbors. Cannot proceed further.", file=sys.stderr)
            return []

        # 分类邻居为未访问和已访问
        unvisited_neighbors = [nbr for nbr in neighbors if nbr not in visited]
        all_neighbors = neighbors

        # 构建提示
        if unvisited_neighbors:
            neighbors_info = "\n".join(
                [f"Neighbor ID: {nbr_id}, Label: {semantic_info.get(nbr_id, 'No semantic information')}" for nbr_id in
                 unvisited_neighbors])
            prompt = (
                f"You are a navigation assistant.\n"
                f"Current location is: '{semantic_info.get(current_node, 'No semantic information')}'.\n"
                f"Here are the neighboring locations (unvisited):\n{neighbors_info}\n"
                f"The goal location is: '{semantic_info.get(goal_node, 'No semantic information available.')}'.\n"
                f"Already visited nodes: {', '.join(map(str, visited))}.\n"
                f"Please choose the next node from the unvisited neighbors to reach the goal efficiently.\n"
                f"Provide your response in the following JSON format:\n"
                f"{{\n"
                f'  "reasoning": "Your reasoning here.",\n'
                f'  "chosen_node": <integer>\n'
                f"}}\n"
                f"Ensure that the 'chosen_node' is an integer representing the next node ID."
            )
            eligible_neighbors = unvisited_neighbors
            allow_revisit = False
        else:
            neighbors_info = "\n".join(
                [f"Neighbor ID: {nbr_id}, Label: {semantic_info.get(nbr_id, 'No semantic information')}" for nbr_id in
                 all_neighbors])
            prompt = (
                f"You are a navigation assistant.\n"
                f"Current location is: '{semantic_info.get(current_node, 'No semantic information')}'.\n"
                f"Here are the neighboring locations:\n{neighbors_info}\n"
                f"The goal location is: '{semantic_info.get(goal_node, 'No semantic information available.')}'.\n"
                f"Already visited nodes: {', '.join(map(str, visited))}.\n"
                f"You have encountered a dead end. You are allowed to revisit previously visited nodes if necessary.\n"
                f"Provide your response in the following JSON format:\n"
                f"{{\n"
                f'  "reasoning": "Your reasoning here.",\n'
                f'  "chosen_node": <integer>\n'
                f"}}\n"
                f"Ensure that the 'chosen_node' is an integer representing the next node ID."
            )
            eligible_neighbors = all_neighbors
            allow_revisit = True

        # 打印当前状态
        print(f"\nCurrent Node: {current_node}")
        print(f"Visited Nodes: {visited}")
        print(f"Eligible Neighbors: {eligible_neighbors}")
        print(f"Current prompt: {prompt}")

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
                )
                response = completion.model_dump_json()
                response_dict = json.loads(response)
                model_response = response_dict.get('choices', [{}])[0].get('message', {}).get('content', '').strip()

                print(f"Model response: '{model_response}'")

                # 尝试解析 JSON 响应
                try:
                    response_json = json.loads(model_response)
                    reasoning = response_json.get('reasoning', '').strip()
                    next_node = response_json.get('chosen_node', None)

                    if not isinstance(next_node, int):
                        raise ValueError("The 'chosen_node' is not an integer.")

                    print(f"Parsed reasoning: {reasoning}")
                    print(f"Parsed next node: {next_node}")

                    if next_node not in eligible_neighbors:
                        retries += 1
                        print(
                            f"Retry {retries}/{MAX_RETRIES}: Suggested node {next_node} is not a valid eligible neighbor of node {current_node}.",
                            file=sys.stderr)
                        continue

                    is_revisit = next_node in visited
                    if is_revisit and not allow_revisit:
                        retries += 1
                        print(
                            f"Retry {retries}/{MAX_RETRIES}: Suggested node {next_node} has already been visited and revisits are not allowed at this step.",
                            file=sys.stderr)
                        continue

                    step_info = {
                        "step": len(path),
                        "prompt": prompt,
                        "reasoning": reasoning,
                        "chosen_node": next_node,
                        "node_coords": list(node_positions.get(next_node, [0.0, 0.0, 0.0]))  # 转换为 list
                    }
                    steps_record.append(step_info)

                    # 继续前进到选择的节点
                    path.append(next_node)
                    current_node = next_node
                    visited.add(current_node)

                    print(f"Moved to node {next_node}. Current path: {path}")

                    # # 生成并打印导航指令
                    # instruction = get_navigation_instruction(client, path[-2], next_node, semantic_info, graph)
                    # print(f"\nNavigation Instruction for moving from Node {path[-2]} to Node {next_node}:")
                    # print(instruction)

                    # 可视化当前步骤
                    node_pos = node_positions.get(next_node, [0, 0, 0])
                    # 添加当前节点
                    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.2)
                    sphere.translate(node_pos)
                    if next_node == goal_node:
                        sphere.paint_uniform_color([1, 0, 0])  # 红色表示目标
                    else:
                        sphere.paint_uniform_color([1, 1, 0])  # 黄色表示路径节点
                    add_geometry_to_visualizer(vis, sphere)

                    # 添加边
                    start_pos = node_positions.get(path[-2], [0, 0, 0])
                    end_pos = node_positions.get(next_node, [0, 0, 0])
                    line = o3d.geometry.LineSet()
                    line.points = o3d.utility.Vector3dVector([start_pos, end_pos])
                    line.lines = o3d.utility.Vector2iVector([[0, 1]])
                    line.colors = o3d.utility.Vector3dVector([[0, 0, 1]])  # 蓝色表示路径边
                    add_geometry_to_visualizer(vis, line)

                    # 添加边标签
                    edge_label = f"{path[-2]}-{next_node}"
                    edge_midpoint = (np.array(start_pos) + np.array(end_pos)) / 2
                    label = add_text_label(edge_label, edge_midpoint, scale=1.0)
                    add_geometry_to_visualizer(vis, label)

                    # 暂停以便用户观察
                    time.sleep(1)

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
            # 使用 NetworkX 计算从 current_node 到 goal_node 的最短路径
            try:
                fallback_path = nx.shortest_path(graph, source=current_node, target=goal_node)
                print(f"Falling back to NetworkX shortest path: {fallback_path}", file=sys.stderr)
                fallback_path = [node for node in fallback_path if node not in visited or node == goal_node]
                print(f"Fallback path after filtering visited nodes: {fallback_path}")
                for node in fallback_path:
                    if node in visited and node != goal_node:
                        print(f"Node {node} in fallback path has already been visited. Skipping.", file=sys.stderr)
                        continue
                    path.append(node)
                    current_node = node
                    visited.add(node)

                    print(f"Fallback: Moved to node {node}. Current path: {path}")

                    instruction = get_navigation_instruction(client, path[-2], node, semantic_info, graph)
                    print(f"\nNavigation Instruction for moving from Node {path[-2]} to Node {node}:")
                    print(instruction)

                    node_pos = node_positions.get(node, [0, 0, 0])
                    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.2)
                    sphere.translate(node_pos)
                    if node == goal_node:
                        sphere.paint_uniform_color([1, 0, 0])  # 红色表示目标
                    else:
                        sphere.paint_uniform_color([1, 1, 0])  # 黄色表示路径节点
                    add_geometry_to_visualizer(vis, sphere)

                    start_pos = node_positions.get(path[-2], [0, 0, 0])
                    end_pos = node_positions.get(node, [0, 0, 0])
                    line = o3d.geometry.LineSet()
                    line.points = o3d.utility.Vector3dVector([start_pos, end_pos])
                    line.lines = o3d.utility.Vector2iVector([[0, 1]])
                    line.colors = o3d.utility.Vector3dVector([[0, 0, 1]])  # 蓝色表示路径边
                    add_geometry_to_visualizer(vis, line)

                    edge_label = f"{path[-2]}-{node}"
                    edge_midpoint = (np.array(start_pos) + np.array(end_pos)) / 2
                    label = add_text_label(edge_label, edge_midpoint, scale=1.0)
                    add_geometry_to_visualizer(vis, label)

                    time.sleep(1)

                    if current_node == goal_node:
                        break
                # 检查是否成功到达目标
                if current_node != goal_node:
                    print("Fallback path does not reach the goal node.", file=sys.stderr)
                    return []
                break  # 使用回退路径并到达目标，退出循环
            except Exception as e:
                print(f"Fallback path generation failed: {e}", file=sys.stderr)
                return []

    # 保存步骤记录到 JSON 文件
    try:
        with open(json_output_path, 'w', encoding='utf-8') as json_file:
            json.dump(steps_record, json_file, ensure_ascii=False, indent=4)
        print(f"Path steps successfully saved to {json_output_path}")
    except Exception as e:
        print(f"Error saving path steps to {json_output_path}: {e}", file=sys.stderr)

    return path  # 确保函数返回路径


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


def visualize_scene_graph_with_navigation():
    # 文件路径
    graph_path = r"E:\python filer\TBSI\Vedio_VLN\stor\point_clouds_v2\2025-01-12-22-08-43.pickle"
    semantic_json_path = r"E:\python filer\TBSI\Vedio_VLN\stor\point_clouds_v2\2025-01-12-22-08-43.json"
    point_cloud_path = r"E:\python filer\TBSI\Vedio_VLN\stor\point_clouds_v2\2025-01-12-22-08-43.npy"  # 请根据实际情况修改
    path_save_path = r"E:\python filer\TBSI\Vedio_VLN\stor\point_clouds_v2\generated_path.json"  # 路径保存的位置
    steps_json_path = r"E:\python filer\TBSI\Vedio_VLN\stor\point_clouds_v2\path_steps.json"  # Path to save the steps information

    # 检查文件是否存在
    if not os.path.exists(graph_path):
        print(f"Graph file not found: {graph_path}", file=sys.stderr)
        return
    if not os.path.exists(semantic_json_path):
        print(f"Semantic JSON file not found: {semantic_json_path}", file=sys.stderr)
        return
    if not os.path.exists(point_cloud_path):
        print(f"Point cloud file not found: {point_cloud_path}", file=sys.stderr)


    # 加载场景图
    try:
        with open(graph_path, "rb") as f:
            G = pickle.load(f)
        print("Graph loaded successfully.")
    except Exception as e:
        print(f"Error loading graph file: {e}", file=sys.stderr)
        return

    # 加载语义信息
    semantic_info = load_semantic_info(semantic_json_path)

    # 打印语义信息类型和样本内容以供验证
    print(f"semantic_info type: {type(semantic_info)}")
    print(f"semantic_info sample: {list(semantic_info.items())[:3]}")

    # 打印所有节点
    print_nodes(semantic_info)

    # 选择起点和终点
    start_node, goal_node = select_nodes(semantic_info)
    print(f"Selected Start Node: {start_node}")
    print(f"Selected Goal Node: {goal_node}")

    if not nx.has_path(G, start_node, goal_node):
        print("The graph is not connected. No path exists between the selected nodes.", file=sys.stderr)
        return

    qwen_api_key = os.getenv("QWEN_API_KEY")
    if not qwen_api_key:
        qwen_api_key = "sk-bcfc3d84bc77478280a328fb399ab935"
    client = initialize_qwen_client(qwen_api_key)
    print("Qwen client initialized successfully.")

    print(f"\nStart Node: {start_node}, Label: {semantic_info.get(start_node, 'No semantic information')}")
    print(f"Goal Node: {goal_node}, Label: {semantic_info.get(goal_node, 'No semantic information')}")

    # 初始化Visualizer
    vis = initialize_visualizer()

    # 获取节点位置
    node_positions = nx.get_node_attributes(G, "pos")

    # 打印所有节点的位置和标签
    print("\nAll Nodes Information:")
    for node_id in G.nodes:
        pos = node_positions.get(node_id, [0, 0, 0])
        label = semantic_info.get(node_id, 'No label')
        print(f"Node {node_id}: Position {pos}, Label: {label}")

    # 加载并可视化点云
    load_and_visualize_point_cloud(point_cloud_path, vis)

    # 绘制整个地图的所有节点和边
    visualize_full_graph(G, node_positions, semantic_info, vis)
    print("Full graph visualized.")

    # 突出显示起点和终点
    # 可视化起点
    start_pos = G.nodes[start_node].get("pos", [0, 0, 0])
    sphere_start = o3d.geometry.TriangleMesh.create_sphere(radius=0.3)
    sphere_start.translate(start_pos)
    sphere_start.paint_uniform_color([0, 1, 0])  # 绿色表示起点
    add_geometry_to_visualizer(vis, sphere_start)
    print("Start node visualized.")

    # 添加起点标签
    label_start = add_text_label(str(start_node), start_pos, scale=1.0)
    add_geometry_to_visualizer(vis, label_start)
    print("Start node label added to visualization.")

    # 可视化终点
    goal_pos = G.nodes[goal_node].get("pos", [0, 0, 0])
    sphere_goal = o3d.geometry.TriangleMesh.create_sphere(radius=0.3)
    sphere_goal.translate(goal_pos)
    sphere_goal.paint_uniform_color([1, 0, 0])  # 红色表示终点
    add_geometry_to_visualizer(vis, sphere_goal)
    print("Goal node visualized.")

    # 添加终点标签
    label_goal = add_text_label(str(goal_node), goal_pos, scale=1.0)
    add_geometry_to_visualizer(vis, label_goal)
    print("Goal node label added to visualization.")

    # 使用大模型逐步生成路径，并实时可视化
    print("\nGenerating path via Qwen model...")
    path = generate_path_step_by_step(
        client,
        start_node,
        goal_node,
        semantic_info,
        G,
        vis,
        save_path=path_save_path,
        json_output_path=steps_json_path  # Pass the steps JSON path
    )

    if not path:
        print("Path generation failed.", file=sys.stderr)
        return

    print("\nNavigation instructions generation completed.")

    # Save the path
    save_path(path, path_save_path)
    # 确认路径是否保存成功
    if os.path.exists(path_save_path):
        print(f"Saved path: {path_save_path}")
    else:
        print(f"Failed to save path to: {path_save_path}", file=sys.stderr)

    # 在可视化中标注完整轨迹
    print("\nVisualizing complete trajectory...")
    visualize_trajectory(path, node_positions, vis)
    print("Complete trajectory visualized.")

    # 保持可视化窗口打开
    vis.run()
    vis.destroy_window()


def generate_path_step_by_step_v2(client, start_node, target_object, graph, json_output_path="path_steps.json"):
    map_manager = MapManager(graph)
    map_manager.explore_space(start_node)

    path = [start_node]
    current_node = start_node

    MAX_RETRIES = 3
    MAX_TOTAL_STEPS = len(graph.nodes) * 2

    node_positions = nx.get_node_attributes(graph, "pos")
    node_labels = nx.get_node_attributes(graph, "label")
    nodel_types = nx.get_node_attributes(graph, "node_type")

    steps_record = []
    stop_flag = False
    while len(path) < MAX_TOTAL_STEPS and not stop_flag:
        visited = set(map_manager.explored_space)
        unexplored_searchable_space_info, unexplored_entrance_space_info = \
            map_manager.get_unexplored_spce_info()

        eligible_neighbors = [-1] + list(unexplored_searchable_space_info.keys())+list(unexplored_entrance_space_info.keys())
        prompt = None
        if len(eligible_neighbors) > 0:
            # 构建提示
            cur_label = node_labels.get(current_node, "no semantic information")
            cur_obs = map_manager.get_node_observations(current_node)
            cur_obs_str = ".".join(cur_obs)

            unexplored_searchable_space_prompt = [f"Node {n}: {unexplored_searchable_space_info[n]['label']}." for n in unexplored_searchable_space_info]
            unexplored_entrance_space_prompt = [f"Node {n}: {unexplored_entrance_space_info[n]['label']}." for n in unexplored_entrance_space_info]

            unexplored_searchable_space_prompt = "    \n".join(unexplored_searchable_space_prompt)
            unexplored_entrance_space_prompt = "    \n".join(unexplored_entrance_space_prompt)

            prompt = (
                f"You are a navigation assistant searching the target in an unknown indoor space. The indoor space is classifed into searchable spaces and entrance spaces."
                f"The target object is hidden in a searchable space and entrance spaces lead to different searchable spaces."
                f"At each time step, you have three options:\n"
                f"1. Search a searchable space for the target. 2. Explore a entrance space for finding more room space. 3. Stop if the target object is found.\n"
                f"Your target object is {target_object}.\n"
                f"Current location is: 'Node_id: {current_node}. Label: {node_labels.get(current_node, 'No semantic information')}'.\n"
                f"Your observation from current location is: '{cur_obs_str}'\n"
                f"Here are the searchable spaces:\n{unexplored_searchable_space_prompt}\n"
                f"Here are the explorable entrance spaces:\n{unexplored_entrance_space_prompt}\n"
                f"Already visited nodes: {', '.join(map(str, visited))}.\n"
                f"Please choose the next node id from the searchable or explorable spaces to find the target efficiently.\n"
                f"Provide your response in the following JSON format:\n"
                f"{{\n"
                f'  "reasoning": "Your reasoning here.",\n'
                f'  "action": "Search"|"Explore"|"Stop",\n'
                f'  "chosen_node": <integer>\n'
                f"}}\n"
                f"Ensure that the 'chosen_node' is an integer representing the next node ID, if your action is 'Stop', your node ID is -1."
            )

            prompt = nav_prompt_builder(target_object, current_node, cur_label, cur_obs_str, unexplored_searchable_space_prompt, unexplored_entrance_space_prompt, visited)
            allow_revisit = False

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
                )
                response = completion.model_dump_json()
                response_dict = json.loads(response)
                model_response = response_dict.get('choices', [{}])[0].get('message', {}).get('content', '').strip()

                print(f"Model response: '{model_response}'")

                # 尝试解析 JSON 响应
                try:
                    response_json = json.loads(model_response)
                    reasoning = response_json.get('reasoning', '').strip()
                    next_node = response_json.get('chosen_node', None)
                    action = response_json.get('action', '').strip().lower()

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
                            "step": len(path),
                            "prompt": prompt,
                            "reasoning": reasoning,
                            "chosen_node": next_node,
                            "node_coords": list(node_positions.get(next_node, [0.0, 0.0, 0.0]))  # 转换为 list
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
                        "step": len(path),
                        "prompt": prompt,
                        "reasoning": reasoning,
                        "chosen_node": next_node,
                        "node_coords": list(node_positions.get(next_node, [0.0, 0.0, 0.0]))  # 转换为 list
                    }
                    steps_record.append(step_info)

                    # 继续前进到选择的节点
                    path.append(next_node)
                    current_node = next_node
                    map_manager.explore_space(current_node)

                    print(f"Moved to node {next_node}. Current path: {path}")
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

    return path  # 确保函数返回路径


def navigation_v2():
    graph_path = "maps\\lab_f11.pickle"
    target_object = "Podium"
    start_node_id = 23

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

    generate_path_step_by_step_v2(client, start_node_id, target_object, G)


if __name__ == "__main__":
    # visualize_scene_graph_with_navigation()

    navigation_v2()
