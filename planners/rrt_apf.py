# 使用pybullet自带的机械臂，在关节空间进行路径规划，输入起始和目标的末端位置，输出关节空间的路径。在探索中加入apf。

import pybullet as p
import pybullet_data
import numpy as np
import math
import time


class Node:
    """RRT树节点"""
    def __init__(self, joint_config):
        self.joint_config = np.array(joint_config)  # 关节配置
        self.parent = None
        self.cost = 0.0  # 从起点到当前节点的代价


class RRTStarAPF:
    """RRT*算法结合人工势场法进行机械臂路径规划"""
    
    def __init__(self, robot_id, end_effector_link, joint_indices, 
                 max_iter=1000, step_size=0.2, search_radius=0.5,
                 apf_attractive_gain=1.0, apf_repulsive_gain=0.5, 
                 obstacle_influence_distance=0.3, use_apf=True,
                 use_manipulability_cost=False, manipulability_weight=0.05,
                 use_manipulability_filter=False, min_manipulability=0.01,
                 direction_weight=0.7, apf_direction_weight=0.3):
        """
        初始化RRT*-APF规划器
        
        参数:
            robot_id: PyBullet机器人ID
            end_effector_link: 末端执行器链接索引
            joint_indices: 用于规划的关节索引列表
            max_iter: 最大迭代次数
            step_size: 每步的最大关节空间距离
            search_radius: RRT*重连接的搜索半径
            apf_attractive_gain: APF引力增益
            apf_repulsive_gain: APF斥力增益
            obstacle_influence_distance: 障碍物影响距离
            use_apf: 是否使用人工势场法（True/False）
            use_manipulability_cost: 是否启用可操作度代价项（True/False）
            manipulability_weight: 可操作度代价权重（越大越倾向高可操作度姿态）
            use_manipulability_filter: 是否启用可操作度硬阈值过滤（True/False）
            min_manipulability: 可操作度最小阈值，低于该值的扩展点会被直接跳过
            direction_weight: 朝随机采样方向的权重
            apf_direction_weight: 朝APF合力方向的权重
        """
        self.robot_id = robot_id
        self.end_effector_link = end_effector_link
        self.joint_indices = joint_indices
        self.num_joints = len(joint_indices)
        
        self.max_iter = max_iter
        self.step_size = step_size
        self.search_radius = search_radius
        
        # APF参数
        self.use_apf = use_apf  # APF开关
        self.apf_attractive_gain = apf_attractive_gain
        self.apf_repulsive_gain = apf_repulsive_gain
        self.obstacle_influence_distance = obstacle_influence_distance
        self.use_manipulability_cost = use_manipulability_cost  # manipulability代价开关
        self.manipulability_weight = manipulability_weight
        self.use_manipulability_filter = use_manipulability_filter  # manipulability硬约束开关
        self.min_manipulability = min_manipulability
        self.direction_weight = direction_weight
        self.apf_direction_weight = apf_direction_weight
        
        # 获取关节限制
        self.joint_lower_limits = []
        self.joint_upper_limits = []
        for joint_idx in joint_indices:
            joint_info = p.getJointInfo(robot_id, joint_idx)
            self.joint_lower_limits.append(joint_info[8])
            self.joint_upper_limits.append(joint_info[9])
        
        self.nodes = []
        self.last_sampling_count = 0  # 最近一次规划中的随机采样次数
        self.last_tree_node_count = 0  # 最近一次规划树节点数
        self.last_avg_manipulability = 0.0  # 最近一次成功路径的平均可操作度
        self.last_manipulability_reject_count = 0  # 最近一次规划中因可操作度阈值被拒绝的扩展点个数
        
    def inverse_kinematics(self, target_pos, target_orn=None):
        """
        求解逆运动学，获取关节配置
        
        参数:
            target_pos: 目标末端位置 [x, y, z]
            target_orn: 目标末端姿态（四元数），如果为None则不考虑姿态
            
        返回:
            关节配置
        """
        # 始终从零位开始求解，确保IK结果与外部关节状态无关
        for jidx in self.joint_indices:
            p.resetJointState(self.robot_id, jidx, 0.0)
        if target_orn is None:
            joint_poses = p.calculateInverseKinematics(
                self.robot_id,
                self.end_effector_link,
                target_pos
            )
        else:
            joint_poses = p.calculateInverseKinematics(
                self.robot_id,
                self.end_effector_link,
                target_pos,
                target_orn
            )
        
        # 只返回我们关心的关节
        return [joint_poses[i] for i in self.joint_indices]
    
    def forward_kinematics(self, joint_config):
        """
        正运动学，获取末端执行器位置
        
        参数:
            joint_config: 关节配置
            
        返回:
            末端执行器位置 [x, y, z]
        """
        # 设置关节状态
        for i, joint_idx in enumerate(self.joint_indices):
            p.resetJointState(self.robot_id, joint_idx, joint_config[i])
        
        # 获取末端位置
        link_state = p.getLinkState(self.robot_id, self.end_effector_link)
        return np.array(link_state[0])
    
    def distance(self, config1, config2):
        """计算两个关节配置之间的欧氏距离"""
        return np.linalg.norm(np.array(config1) - np.array(config2))
    
    def is_collision_free(self, joint_config):
        """
        检查给定关节配置是否无碰撞
        
        参数:
            joint_config: 关节配置
            
        返回:
            True如果无碰撞，否则False
        """
        # 设置机器人到给定配置
        for i, joint_idx in enumerate(self.joint_indices):
            p.resetJointState(self.robot_id, joint_idx, joint_config[i])
        
        # 检查碰撞
        p.performCollisionDetection()
        contact_points = p.getContactPoints(self.robot_id)
        
        # 过滤自碰撞（如果需要）
        for contact in contact_points:
            # contact[1]和contact[2]是碰撞的两个物体ID
            # 如果contact[2]不是机器人自身，则存在与环境的碰撞
            if contact[2] != self.robot_id:
                return False
        
        return True
    
    def interpolate_path(self, config1, config2, steps=10):
        """
        在两个配置之间插值
        
        参数:
            config1: 起始配置
            config2: 目标配置
            steps: 插值步数
            
        返回:
            插值路径配置列表
        """
        config1 = np.array(config1)
        config2 = np.array(config2)
        path = []
        for i in range(steps + 1):
            alpha = i / steps
            config = config1 + alpha * (config2 - config1)
            path.append(config)
        return path
    
    def is_path_collision_free(self, config1, config2):
        """检查两个配置之间的路径是否无碰撞"""
        path = self.interpolate_path(config1, config2, steps=10)
        for config in path:
            if not self.is_collision_free(config):
                return False
        return True
    
    def compute_apf_force(self, current_config, goal_config, obstacles_info=None):
        """
        计算人工势场力
        
        参数:
            current_config: 当前关节配置
            goal_config: 目标关节配置
            obstacles_info: 障碍物信息列表（可选）
            
        返回:
            合力向量（在关节空间中）
        """
        current_config = np.array(current_config)
        goal_config = np.array(goal_config)
        
        # 引力：指向目标
        attractive_force = self.apf_attractive_gain * (goal_config - current_config)
        
        # 斥力：远离障碍物
        repulsive_force = np.zeros(self.num_joints)
        
        # 获取当前末端位置
        current_pos = self.forward_kinematics(current_config)
        
        # 检查附近的障碍物
        # 简化版：检查所有物体
        num_objects = p.getNumBodies()
        for i in range(num_objects):
            obj_id = p.getBodyUniqueId(i)
            if obj_id == self.robot_id:
                continue
            
            # 获取物体位置
            obj_pos, _ = p.getBasePositionAndOrientation(obj_id)
            obj_pos = np.array(obj_pos)
            
            # 计算距离
            distance_to_obstacle = np.linalg.norm(current_pos - obj_pos)
            
            if distance_to_obstacle < self.obstacle_influence_distance:
                # 计算斥力方向（在末端位置空间）
                repulsive_direction = (current_pos - obj_pos) / (distance_to_obstacle + 1e-6)
                
                # 斥力大小
                repulsive_magnitude = self.apf_repulsive_gain * (
                    1.0 / distance_to_obstacle - 1.0 / self.obstacle_influence_distance
                ) / (distance_to_obstacle ** 2)
                
                # 将斥力映射到关节空间（简化：使用雅可比矩阵的近似）
                # 这里使用数值方法近似雅可比
                epsilon = 0.01
                jacobian = []
                for i in range(self.num_joints):
                    perturbed_config = current_config.copy()
                    perturbed_config[i] += epsilon
                    perturbed_pos = self.forward_kinematics(perturbed_config)
                    jacobian_col = (perturbed_pos - current_pos) / epsilon
                    jacobian.append(jacobian_col)
                
                jacobian = np.array(jacobian).T  # 3xN矩阵
                
                # 将笛卡尔空间的斥力映射到关节空间
                cartesian_force = repulsive_magnitude * repulsive_direction
                joint_force = jacobian.T @ cartesian_force
                repulsive_force += joint_force
        
        # 总合力
        total_force = attractive_force + repulsive_force
        
        return total_force

    def compute_manipulability(self, joint_config, epsilon=1e-6):
        """
        计算给定关节配置下的可操作度（Yoshikawa，可操作度）

        使用末端位置对关节的数值雅可比 J（3xN），
        manipulability = sqrt(det(J * J^T))。
        """
        joint_config = np.array(joint_config, dtype=float)
        current_pos = self.forward_kinematics(joint_config)

        jacobian = np.zeros((3, self.num_joints))
        for i in range(self.num_joints):
            perturbed = joint_config.copy()
            perturbed[i] += epsilon
            perturbed_pos = self.forward_kinematics(perturbed)
            jacobian[:, i] = (perturbed_pos - current_pos) / epsilon

        # 恢复当前姿态
        self.forward_kinematics(joint_config)

        jj_t = jacobian @ jacobian.T
        det_val = np.linalg.det(jj_t)
        if det_val < 0:
            det_val = 0.0
        return float(np.sqrt(det_val))

    def compute_edge_cost(self, from_config, to_config):
        """计算边代价：几何距离 + manipulability惩罚（可选）"""
        base_cost = self.distance(from_config, to_config)

        if not self.use_manipulability_cost:
            return base_cost

        manipulability = self.compute_manipulability(to_config)
        manipulability_penalty = self.manipulability_weight / (manipulability + 1e-6)
        return base_cost + manipulability_penalty

    def compute_path_avg_manipulability(self, path, interpolation_steps=20):
        """
        计算一条路径的平均可操作度
        """
        if path is None or len(path) == 0:
            return 0.0

        manip_values = []
        for idx in range(len(path)):
            current_config = path[idx]

            if idx < len(path) - 1:
                next_config = path[idx + 1]
                interpolated_configs = self.interpolate_path(
                    current_config, next_config, steps=interpolation_steps
                )
                for joint_config in interpolated_configs:
                    manip_values.append(self.compute_manipulability(joint_config))
            else:
                manip_values.append(self.compute_manipulability(current_config))

        if len(manip_values) == 0:
            return 0.0
        return float(np.mean(manip_values))
    
    def sample_random_config(self):
        """随机采样关节配置"""
        config = []
        for i in range(self.num_joints):
            val = np.random.uniform(self.joint_lower_limits[i], 
                                   self.joint_upper_limits[i])
            config.append(val)
        return config
    
    def steer(self, from_config, to_config, goal_config=None):
        """
        从from_config向to_config方向移动一步
        
        参数:
            from_config: 起始配置
            to_config: 目标配置
            goal_config: 最终目标配置（用于APF计算）
            
        返回:
            新的配置
        """
        from_config = np.array(from_config)
        to_config = np.array(to_config)
        
        # 基本方向
        direction = to_config - from_config
        dist = np.linalg.norm(direction)
        
        if dist < self.step_size:
            new_config = to_config
        else:
            direction = direction / dist
            
            # 如果使用APF，则结合势场力
            if self.use_apf and goal_config is not None:
                apf_force = self.compute_apf_force(from_config, goal_config)
                # 归一化APF力
                apf_magnitude = np.linalg.norm(apf_force)
                if apf_magnitude > 1e-6:
                    apf_force = apf_force / apf_magnitude
                    # 结合原方向和APF方向
                    total_weight = self.direction_weight + self.apf_direction_weight
                    if total_weight > 1e-9:
                        w_dir = self.direction_weight / total_weight
                        w_apf = self.apf_direction_weight / total_weight
                    else:
                        w_dir, w_apf = 0.7, 0.3
                    combined_direction = w_dir * direction + w_apf * apf_force
                    combined_direction = combined_direction / (np.linalg.norm(combined_direction) + 1e-6)
                    direction = combined_direction
            
            new_config = from_config + direction * self.step_size
        
        # 限制在关节范围内
        new_config = np.clip(new_config, self.joint_lower_limits, self.joint_upper_limits)
        
        return new_config
    
    def find_nearest_node(self, config):
        """找到树中距离给定配置最近的节点"""
        min_dist = float('inf')
        nearest_node = None
        
        for node in self.nodes:
            dist = self.distance(node.joint_config, config)
            if dist < min_dist:
                min_dist = dist
                nearest_node = node
        
        return nearest_node
    
    def find_near_nodes(self, config, radius):
        """找到半径内的所有节点"""
        near_nodes = []
        for node in self.nodes:
            if self.distance(node.joint_config, config) < radius:
                near_nodes.append(node)
        return near_nodes
    
    def plan(self, start_pos, goal_pos, start_orn=None, goal_orn=None):
        """
        规划从start_pos到goal_pos的路径
        
        参数:
            start_pos: 起始末端位置 [x, y, z]
            goal_pos: 目标末端位置 [x, y, z]
            start_orn: 起始末端姿态（四元数，可选）
            goal_orn: 目标末端姿态（四元数，可选）
            
        返回:
            关节空间路径列表，如果失败返回None
        """
        print("正在计算起始和目标的逆运动学...")

        # 每次规划前重置机械臂到固定初始姿态，避免多次任务中IK解受上一轮末状态影响
        for joint_idx in self.joint_indices:
            p.resetJointState(self.robot_id, joint_idx, 0.0)
        
        # 求解起始和目标的关节配置
        start_config = self.inverse_kinematics(start_pos, start_orn)
        goal_config = self.inverse_kinematics(goal_pos, goal_orn)
        
        print(f"起始关节配置: {start_config}")
        print(f"目标关节配置: {goal_config}")
        
        # 检查起始和目标是否无碰撞
        if not self.is_collision_free(start_config):
            print("起始配置存在碰撞！")
            self.last_sampling_count = 0
            self.last_tree_node_count = 0
            self.last_avg_manipulability = 0.0
            return None
        
        if not self.is_collision_free(goal_config):
            print("目标配置存在碰撞！")
            self.last_sampling_count = 0
            self.last_tree_node_count = 0
            self.last_avg_manipulability = 0.0
            return None
        
        # 初始化树
        self.nodes = []
        start_node = Node(start_config)
        start_node.cost = 0.0
        self.nodes.append(start_node)
        
        goal_node = None
        sampling_count = 0
        manipulability_reject_count = 0
        
        print(f"开始RRT*-APF规划，最大迭代次数: {self.max_iter}")
        
        for iteration in range(self.max_iter):
            sampling_count += 1
            # 随机采样（10%概率采样目标）
            if np.random.random() < 0.1:
                random_config = goal_config
            else:
                random_config = self.sample_random_config()
            
            # 找到最近的节点
            nearest_node = self.find_nearest_node(random_config)
            
            # 使用APF引导扩展（是否使用APF由初始化时的use_apf参数决定）
            new_config = self.steer(nearest_node.joint_config, random_config, 
                                   goal_config=goal_config)

            # 可操作度硬约束：不满足阈值直接跳过该扩展点
            if self.use_manipulability_filter:
                new_manipulability = self.compute_manipulability(new_config)
                if new_manipulability < self.min_manipulability:
                    manipulability_reject_count += 1
                    continue
            
            # 检查新配置是否无碰撞
            if not self.is_collision_free(new_config):
                continue
            
            # 检查路径是否无碰撞
            if not self.is_path_collision_free(nearest_node.joint_config, new_config):
                continue
            
            # 创建新节点
            new_node = Node(new_config)
            
            # RRT*：在半径内找到所有近邻节点
            near_nodes = self.find_near_nodes(new_config, self.search_radius)
            
            # 选择最佳父节点（成本最低）
            min_cost = nearest_node.cost + self.compute_edge_cost(nearest_node.joint_config, new_config)
            best_parent = nearest_node
            
            for near_node in near_nodes:
                if self.is_path_collision_free(near_node.joint_config, new_config):
                    cost = near_node.cost + self.compute_edge_cost(near_node.joint_config, new_config)
                    if cost < min_cost:
                        min_cost = cost
                        best_parent = near_node
            
            new_node.parent = best_parent
            new_node.cost = min_cost
            self.nodes.append(new_node)
            
            # RRT*：重新连接（rewire）
            for near_node in near_nodes:
                if near_node == best_parent:
                    continue
                
                new_cost = new_node.cost + self.compute_edge_cost(new_node.joint_config, near_node.joint_config)
                if new_cost < near_node.cost:
                    if self.is_path_collision_free(new_node.joint_config, near_node.joint_config):
                        near_node.parent = new_node
                        near_node.cost = new_cost
            
            # 检查是否到达目标
            if self.distance(new_config, goal_config) < self.step_size:
                goal_node = new_node
                print(f"在第 {iteration + 1} 次迭代找到路径！")
                break
            
            if (iteration + 1) % 100 == 0:
                print(f"迭代 {iteration + 1}/{self.max_iter}，树中节点数: {len(self.nodes)}")
        
        # 如果找到目标，提取路径
        if goal_node is not None:
            self.last_sampling_count = sampling_count
            self.last_tree_node_count = len(self.nodes)
            self.last_manipulability_reject_count = manipulability_reject_count
            path = []
            current = goal_node
            while current is not None:
                path.append(current.joint_config.tolist())
                current = current.parent
            path.reverse()
            
            print(f"路径规划成功！路径包含 {len(path)} 个路径点。")
            print(f"RRT搜索采样点个数: {self.last_sampling_count}")
            print(f"RRT树节点数: {self.last_tree_node_count}")
            if self.use_manipulability_filter:
                print(f"因可操作度阈值跳过的扩展点个数: {self.last_manipulability_reject_count}")
            return path
        else:
            self.last_sampling_count = sampling_count
            self.last_tree_node_count = len(self.nodes)
            self.last_manipulability_reject_count = manipulability_reject_count
            self.last_avg_manipulability = 0.0
            print("路径规划失败，未找到有效路径。")
            print(f"RRT搜索采样点个数: {self.last_sampling_count}")
            print(f"RRT树节点数: {self.last_tree_node_count}")
            if self.use_manipulability_filter:
                print(f"因可操作度阈值跳过的扩展点个数: {self.last_manipulability_reject_count}")
            return None
    
    def smooth_path(self, path, iterations=50):
        """
        对路径进行平滑处理
        
        参数:
            path: 原始路径
            iterations: 平滑迭代次数
            
        返回:
            平滑后的路径
        """
        if len(path) <= 2:
            return path
        
        smoothed_path = [config for config in path]
        
        for _ in range(iterations):
            # 随机选择两个不相邻的点
            if len(smoothed_path) <= 2:
                break
            
            i = np.random.randint(0, len(smoothed_path) - 2)
            j = np.random.randint(i + 2, len(smoothed_path))
            
            # 尝试直接连接
            if self.is_path_collision_free(smoothed_path[i], smoothed_path[j]):
                # 移除中间的点
                smoothed_path = smoothed_path[:i+1] + smoothed_path[j:]
        
        return smoothed_path

    def compute_end_effector_trajectory_stats(self, path, interpolation_steps=20):
        """
        计算末端轨迹统计信息

        参数:
            path: 关节空间路径
            interpolation_steps: 相邻路径点之间的插值步数

        返回:
            (trajectory_length, sample_count)
            trajectory_length: 末端轨迹总长度（米）
            sample_count: 末端轨迹采样点个数
        """
        if path is None or len(path) == 0:
            return 0.0, 0

        end_effector_points = []

        for idx in range(len(path)):
            current_config = path[idx]

            # 与可视化一致：对相邻点做插值采样
            if idx < len(path) - 1:
                next_config = path[idx + 1]
                interpolated_configs = self.interpolate_path(
                    current_config, next_config, steps=interpolation_steps
                )
                for joint_config in interpolated_configs:
                    end_effector_points.append(self.forward_kinematics(joint_config))
            else:
                end_effector_points.append(self.forward_kinematics(current_config))

        # 计算轨迹长度
        trajectory_length = 0.0
        for i in range(1, len(end_effector_points)):
            trajectory_length += np.linalg.norm(end_effector_points[i] - end_effector_points[i - 1])

        sample_count = len(end_effector_points)
        return float(trajectory_length), sample_count


def demo():
    """演示RRT*-APF路径规划"""
    # 连接到PyBullet
    physicsClient = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8)
    
    # 加载平面和机器人
    planeId = p.loadURDF("plane.urdf")
    robot_id = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True)
    
    # 添加一些障碍物（设置为固定，不会掉落）
    # 创建长方体柱状障碍物：宽0.3m，高1.2m（4倍高度），底端在地面
    # 碰撞形状和视觉形状
    col_shape1 = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.15, 0.15, 0.6])
    vis_shape1 = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.15, 0.15, 0.6], rgbaColor=[1, 0, 0, 0.8])
    obstacle1 = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_shape1, 
                                  baseVisualShapeIndex=vis_shape1, basePosition=[0.5, 0.3, 0.6])
    
    col_shape2 = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.15, 0.15, 0.6])
    vis_shape2 = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.15, 0.15, 0.6], rgbaColor=[1, 0, 0, 0.8])
    obstacle2 = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_shape2, 
                                  baseVisualShapeIndex=vis_shape2, basePosition=[0.3, -0.3, 0.6])
    
    # 获取机器人信息
    num_joints = p.getNumJoints(robot_id)
    print(f"机器人关节数: {num_joints}")
    
    # 使用前7个可动关节
    joint_indices = list(range(7))
    end_effector_link = 6  # KUKA的末端执行器
    
    # 创建规划器
    # 通过修改下面的use_apf参数来开关APF功能（True开启，False关闭）
    planner = RRTStarAPF(
        robot_id=robot_id,
        end_effector_link=end_effector_link,
        joint_indices=joint_indices,
        max_iter=2000,
        step_size=0.2,
        search_radius=0.5,
        apf_attractive_gain=1.0,
        apf_repulsive_gain=0.3,
        obstacle_influence_distance=0.3,
        use_apf=True,  # <<<< 改为False可关闭APF
        use_manipulability_cost=False,  # <<<< 改为False可关闭manipulability代价
        manipulability_weight=0.05,
        use_manipulability_filter=False,  # <<<< 改为False可关闭manipulability硬约束
        min_manipulability=0.01,
        direction_weight=0.7,
        apf_direction_weight=0.3
    )
    
    # 定义起始和目标位置
    start_pos = [-0.3, -0.5, 0.5]
    goal_pos = [0.6, 0.0, 0.1]
    
    # 连续运行10次任务，统计均值
    num_trials = 10
    sampling_counts = []
    ee_lengths = []
    avg_manipulabilities = []
    last_success_smoothed_path = None

    print(f"\n开始路径规划，共运行 {num_trials} 次...")
    for trial in range(num_trials):
        print(f"\n===== 第 {trial + 1}/{num_trials} 次 =====")
        path = planner.plan(start_pos, goal_pos)

        if path is None:
            print("本次规划失败，跳过轨迹长度统计。")
            continue

        # 平滑路径
        smoothed_path = planner.smooth_path(path)
        ee_length, _ = planner.compute_end_effector_trajectory_stats(
            smoothed_path, interpolation_steps=20
        )
        avg_manip = planner.compute_path_avg_manipulability(
            smoothed_path, interpolation_steps=20
        )
        planner.last_avg_manipulability = avg_manip

        sampling_counts.append(planner.last_sampling_count)
        ee_lengths.append(ee_length)
        avg_manipulabilities.append(avg_manip)
        last_success_smoothed_path = smoothed_path

        print(f"本次末端轨迹长度: {ee_length:.4f} m")
        print(f"本次RRT搜索采样点个数: {planner.last_sampling_count}")
        print(f"本次平均manipulability: {avg_manip:.6f}")

    print("\n===== 10次任务统计结果 =====")
    print(f"成功次数: {len(sampling_counts)}/{num_trials}")
    if len(sampling_counts) > 0:
        mean_sampling = float(np.mean(sampling_counts))
        mean_ee_length = float(np.mean(ee_lengths))
        mean_manipulability = float(np.mean(avg_manipulabilities))
        print(f"RRT搜索采样点个数均值: {mean_sampling:.2f}")
        print(f"末端轨迹长度均值: {mean_ee_length:.4f} m")
        print(f"平均manipulability均值: {mean_manipulability:.6f}")
    else:
        print("10次任务均失败，无法计算均值。")
    
    # 可视化最后一次成功路径（循环播放）
    if last_success_smoothed_path is not None:
        print("\n开始循环播放最后一次成功路径（按Ctrl+C退出）...")
        
        try:
            loop_count = 0
            while True:
                loop_count += 1
                print(f"\n第 {loop_count} 次播放路径")
                
                for idx in range(len(last_success_smoothed_path)):
                    config = last_success_smoothed_path[idx]
                    
                    # 如果不是最后一个点，进行插值
                    if idx < len(last_success_smoothed_path) - 1:
                        next_config = last_success_smoothed_path[idx + 1]
                        # 在两个配置之间插值20步
                        interpolated = planner.interpolate_path(config, next_config, steps=20)
                        for interp_config in interpolated:
                            for i, joint_idx in enumerate(joint_indices):
                                p.resetJointState(robot_id, joint_idx, interp_config[i])
                            p.stepSimulation()
                            time.sleep(0.05)  # 减慢速度，从0.1改为0.05每个插值步
                    else:
                        # 最后一个点
                        for i, joint_idx in enumerate(joint_indices):
                            p.resetJointState(robot_id, joint_idx, config[i])
                        p.stepSimulation()
                        time.sleep(1.0)  # 在最后位置停留1秒
                
                # 每次循环结束后暂停2秒
                print("路径播放完成，2秒后重新播放...")
                time.sleep(2.0)
                
        except KeyboardInterrupt:
            print("\n停止播放。")
    
    p.disconnect()


if __name__ == "__main__":
    demo()
