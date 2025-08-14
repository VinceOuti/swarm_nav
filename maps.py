import json
import os

import open3d as o3d
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.spatial import KDTree
import pickle

def scene_graph_anchor_select():
    pc_file_path = "C:\\Users\\DELL\\Desktop\\point_clouds_v2\\2025-01-12-22-08-43.npy"
    save_json_file = "C:\\Users\\DELL\\Desktop\\point_clouds_v2\\2025-01-12-22-08-43.json"

    with open(save_json_file, "r") as f:
        total_nodes = json.load(f)

    pcds = np.load(pc_file_path)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcds)
    print("->正在加载点云... ")

    print("请在弹出的窗口中用鼠标选择点（Shift + 左键选择点，Shift + 右键取消选择）。")
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window()
    vis.add_geometry(pcd)
    vis.run()  # 交互窗口运行
    vis.destroy_window()

    # 获取用户选择的点的索引
    selected_indices = vis.get_picked_points()
    print(f"你选择的点索引: {selected_indices}")

    # 打印选择的点
    selected_points = np.asarray(pcd.points)[selected_indices]
    print("你选择的点坐标:")
    print(selected_points)

    label = input("semantic information for this node: ")

    node = {
        "node_id": len(total_nodes),
        "point_idxes": selected_indices,
        "points": selected_points.tolist(),
        "label": label
    }
    total_nodes.append(node)
    with open(save_json_file, "w") as f:
        json.dump(total_nodes, f, indent=4)


def build_scene_graph_node_o3d():
    anchor_file = "C:\\Users\\DELL\\Desktop\\point_clouds_v2\\2025-01-12-22-08-43.json"
    with open(anchor_file, "r") as f:
        total_nodes = json.load(f)

    for i, node in enumerate(total_nodes):
        points = np.asarray(node["points"])
        node_coords = points.mean(axis=0)
        if node_coords[2] < 1.75:
            node_coords[2] = 1.75
        total_nodes[i]["node_coords"] = node_coords.tolist()

    with open(anchor_file, 'w') as f:
        json.dump(total_nodes, f, indent=4)


def visualize_scene_graph_o3d():
    pc_file_path = "C:\\Users\\DELL\\Desktop\\point_clouds_v2\\2025-01-12-22-08-43.npy"
    anchor_file = "C:\\Users\\DELL\\Desktop\\point_clouds_v2\\2025-01-12-22-08-43.json"
    with open(anchor_file, 'r') as f:
        total_nodes = json.load(f)

    pcds = np.load(pc_file_path)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcds)

    sphere_list = []
    for i, node in enumerate(total_nodes):
        # if i != 22:
        #     continue
        node_coords = node["node_coords"]
        print(i, node_coords)
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.4)
        sphere.translate((node_coords[0], node_coords[1], node_coords[2]))  # 将球体移动到 (x, y, z) 处
        sphere.paint_uniform_color([0.8, 0.2, 0.1])
        sphere_list.append(sphere)

        # 创建 Open3D 可视化窗口
        vis = o3d.visualization.Visualizer()
        vis.create_window()

        # 添加点云和球体到可视化窗口
        vis.add_geometry(pcd)
        for i, sphere in enumerate(sphere_list):
            vis.add_geometry(sphere)

        # 设置摄像机参数
        vis.get_view_control().set_constant_z_far(1000)

        # 渲染并显示窗口
        vis.run()
        vis.destroy_window()


def build_scene_graph_nx():
    anchor_file = "C:\\Users\\DELL\\Desktop\\point_clouds_v2\\2025-01-12-22-08-43_node_raw.json"
    with open(anchor_file, 'r') as f:
        total_nodes = json.load(f)

    node_coords = []
    for i, node in enumerate(total_nodes):
        node_coords.append(node["node_coords"])
    node_coords = np.array(node_coords)

    kdtree = KDTree(node_coords)
    distances, indices = kdtree.query(node_coords, k=2)  # k=2 表示找到最近的两个点，第一个是自身

    G = nx.Graph()
    for i, coord in enumerate(node_coords):
        G.add_node(i, pos=coord)

        # add edge
        near_node_idx = indices[i, 1]
        G.add_edge(i, near_node_idx, weight=np.linalg.norm(node_coords[i]-node_coords[near_node_idx]))

    ########################人工删除一下被遮挡的边 ##########################
    # G.remove_edge(0, 6)
    G.remove_edge(10, 14)
    G.remove_edge(14, 16)
    G.remove_edge(12, 22)

    ######################## 人工添加一些相邻的边，连通整个scene graph ####################
    G.add_edge(3, 8, weight=np.linalg.norm(node_coords[3]-node_coords[8]))
    G.add_edge(3, 7, weight=np.linalg.norm(node_coords[3]-node_coords[7]))
    G.add_edge(3, 5, weight=np.linalg.norm(node_coords[3]-node_coords[5]))
    G.add_edge(0, 5, weight=np.linalg.norm(node_coords[0]-node_coords[5]))
    G.add_edge(4, 6, weight=np.linalg.norm(node_coords[4]-node_coords[6]))
    G.add_edge(5, 7, weight=np.linalg.norm(node_coords[5]-node_coords[7]))
    G.add_edge(5, 9, weight=np.linalg.norm(node_coords[5]-node_coords[9]))
    G.add_edge(11, 19, weight=np.linalg.norm(node_coords[11]-node_coords[19]))
    G.add_edge(12, 15, weight=np.linalg.norm(node_coords[12]-node_coords[15]))
    G.add_edge(9, 19, weight=np.linalg.norm(node_coords[9]-node_coords[19]))
    G.add_edge(7, 10, weight=np.linalg.norm(node_coords[7]-node_coords[10]))
    G.add_edge(10, 15, weight=np.linalg.norm(node_coords[10]-node_coords[15]))
    G.add_edge(7, 15, weight=np.linalg.norm(node_coords[7]-node_coords[15]))
    G.add_edge(16, 21, weight=np.linalg.norm(node_coords[16]-node_coords[21]))
    G.add_edge(14, 15, weight=np.linalg.norm(node_coords[14]-node_coords[15]))
    G.add_edge(13, 14, weight=np.linalg.norm(node_coords[13]-node_coords[14]))
    G.add_edge(21, 22, weight=np.linalg.norm(node_coords[21]-node_coords[22]))
    G.add_edge(18, 20, weight=np.linalg.norm(node_coords[18]-node_coords[20]))
    G.add_edge(7, 8, weight=np.linalg.norm(node_coords[7]-node_coords[8]))
    pos = nx.get_node_attributes(G, 'pos')
    for i in pos:
        pos[i] = pos[i][:2]

    nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=700, edge_color='black')

    plt.show()
    pickle.dump(G, open("C:\\Users\\DELL\\Desktop\\point_clouds_v2\\2025-01-12-22-08-43.pickle", 'wb'))


def build_scene_graph_nx_v2():
    anchor_file = "C:\\Users\\DELL\\Desktop\\point_clouds_v2\\2025-01-12-22-08-43.json"
    edge_file = "C:\\Users\\DELL\\Desktop\\point_clouds_v2\\edges.txt"

    with open(anchor_file, 'r') as f:
        total_nodes = json.load(f)

    with open(edge_file, 'r') as f:
        edges = f.readlines()

    node_coords = []
    for i, node in enumerate(total_nodes):
        node_coords.append(node["node_coords"])
    node_coords = np.array(node_coords)

    G = nx.Graph()
    for i, coord in enumerate(node_coords):
        G.add_node(i, pos=coord)

    for i, edge_line in enumerate(edges):
        # add edge
        n1, n2 = edge_line.strip("\n").split(" ")
        n1 = int(n1)
        n2 = int(n2)
        G.add_edge(n1, n2, weight=np.linalg.norm(node_coords[n1]-node_coords[n2]))

    pos = nx.get_node_attributes(G, 'pos')
    for i in pos:
        pos[i] = pos[i][:2]

    nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=700, edge_color='black')

    plt.show()
    pickle.dump(G, open("C:\\Users\\DELL\\Desktop\\point_clouds_v2\\2025-01-12-22-08-43.pickle", 'wb'))


def visualize_scene_graph_nx():
    file_path = "C:\\Users\\DELL\\Desktop\\point_clouds_v2\\2025-01-12-22-08-43.pickle"
    with open(file_path, "rb") as f:
        G = pickle.load(f)

    pos = nx.get_node_attributes(G, 'pos')
    for i in pos:
        pos[i] = pos[i][:2]

    nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=700, edge_color='black')
    plt.show()


def create_text_label(text, position):
    """
    模拟 3D 文本标签，使用小立方体替代文字
    :param text: 显示的文本内容
    :param position: 文本的位置
    :return: 包含文本的几何体列表
    """
    geometries = []
    offset = np.array([0.3, 0.3, 0])  # 文字相对于球体的偏移量

    for i, char in enumerate(text):
        char_box = o3d.geometry.TriangleMesh.create_box(width=0.1, height=0.1, depth=0.02)
        char_box.translate(position + offset + np.array([i * 0.15, 0, 0]))
        char_box.paint_uniform_color([0, 0, 0])  # 黑色
        geometries.append(char_box)

    return geometries


def visualize_scene_graph_all():
    graph_path = "C:\\Users\\DELL\\Desktop\\point_clouds_v2\\2025-01-12-22-08-43.pickle"
    pc_file_path = "C:\\Users\\DELL\\Desktop\\point_clouds_v2\\2025-01-12-22-08-43.npy"


    with open(graph_path, "rb") as f:
        G = pickle.load(f)

    geometries = []
    pcds = np.load(pc_file_path)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcds)
    geometries.append(pcd)

    # 添加节点（用球体表示）
    for node, position in nx.get_node_attributes(G, "pos").items():
        # 创建球体表示节点
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.4)
        sphere.translate(position)  # 平移到节点位置
        sphere.paint_uniform_color([0.5, 0.5, 0.5])  # 红色
        geometries.append(sphere)

    # 添加边（用直线表示）
    for edge in G.edges:
        # 获取边的起点和终点
        start = np.array(G.nodes[edge[0]]["pos"])
        end = np.array(G.nodes[edge[1]]["pos"])

        # 创建直线
        line = o3d.geometry.LineSet()
        line.points = o3d.utility.Vector3dVector([start, end])
        line.lines = o3d.utility.Vector2iVector([[0, 1]])
        line.colors = o3d.utility.Vector3dVector([[0.0, 0.0, 0.0]])  # 黑色

        # 模拟直线粗细：用多个平行线模拟粗线（Open3D 不支持线宽）
        line_thickness = 0.1
        offset = np.cross(end - start, [0, 0, 1])
        offset = line_thickness * offset / np.linalg.norm(offset)

        for factor in [-0.5, 0.5]:
            offset_start = start + factor * offset
            offset_end = end + factor * offset
            thick_line = o3d.geometry.LineSet()
            thick_line.points = o3d.utility.Vector3dVector([offset_start, offset_end])
            thick_line.lines = o3d.utility.Vector2iVector([[0, 1]])
            thick_line.colors = o3d.utility.Vector3dVector([[0.0, 0.0, 0.0]])  # 黑色
            geometries.append(thick_line)

    # 显示几何
    o3d.visualization.draw_geometries(geometries)


def load_pcd_maps(data_path, save_path=""):
    # data_path = "C:\\Users\\DELL\\Desktop\\point_clouds_v2\\2025-01-12-22-08-43.pcd"
    pcd_maps = o3d.io.read_point_cloud(data_path)

    pcd_np = np.array(pcd_maps.points)
    print(len(pcd_np))
    if save_path == "":
        np.save(data_path.replace(".pcd", ".npy"), pcd_np)
    else:
        np.save(save_path, pcd_np)
    # # 创建 Open3D 可视化窗口
    # o3d.visualization.draw_geometries(
    #     [pcd_maps],
    #     window_name="Scene with BBoxes (from Numpy)",
    #     width=800,
    #     height=600
    # )

def build_scene_graph_nx_v3():
    ### 用于鹏城建图
    data_path = "maps\\lab_f11.json"
    with open(data_path, 'r') as f:
        total_nodes = json.load(f)

    node_dict = {}
    for i, node in enumerate(total_nodes):
        node_id = node['node_id']
        node_dict[node_id] = node

    G = nx.Graph()
    for node_id, node in node_dict.items():
        n_pos = np.array(node['node_coords'])
        n_label = node['label']
        n_obs = node['observations']
        n_type = node['node_type']
        G.add_node(node_id, pos=n_pos,label=n_label,node_type=n_type,obs=n_obs)

    for node_id, node in node_dict.items():
        neighbors = node['neighbor_nodes']
        for nn_id in neighbors:
            nn = node_dict[nn_id]
            if G.has_edge(node_id, nn_id) or G.has_edge(nn_id, node_id):
                continue
            G.add_edge(node_id, nn_id, weight=np.linalg.norm(np.array(node['node_coords'])-np.array(nn['node_coords'])))

    pos = nx.get_node_attributes(G, 'pos')
    labels = nx.get_node_attributes(G, 'label')
    types = nx.get_node_attributes(G, 'node_type')
    print(labels)
    print(types)
    for i in pos:
        pos[i] = pos[i][:2]

    nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=700, edge_color='black')

    plt.show()
    # pickle.dump(G, open("E:\\MapNav\\maps\\lab_f11.pickle", 'wb'))


if __name__ == "__main__":
    # scene_graph_anchor_select()
    # build_scene_graph_node_o3d()
    # visualize_scene_graph_o3d()
    # build_scene_graph_nx_v2()
    # visualize_scene_graph_nx()
    # visualize_scene_graph_all()
    build_scene_graph_nx_v3()
