# AGENTS.md — Gungnir

You are working on **Gungnir**, an AI-driven grasping pipeline for FANUC robots. Gungnir allows a 6-DOF FANUC CRX robot to pick up unseen objects by combining depth sensing, object detection, and neural-network-based grasp prediction.

## The Gungnir Pipeline (Dependency Rule)
The system operates as a linear pipeline. Each step must successfully provide its output before the subsequent step can proceed:

1.  **See (Vision):** An Intel RealSense L515 camera captures a color and depth image.
2.  **Find objects (Segmentation):** The client computer processes the images using FastSAM to identify separate objects.
3.  **Predict grasps (Inference):** A GPU computer runs the Contact-GraspNet neural network to generate hundreds of possible grasps with quality scores from the depth data.
4.  **Approve (User Interface):** A web page presents the predicted grasps to a human user, who selects the best one for approval.
5.  **Move (Robotics):** MoveIt 2 plans a collision-aware trajectory from the robot's current position to the approved grasp, and the FANUC controller executes the motion.

## Software Components (Agents)
- **Vision Agent:** Handles camera drivers (`l515_node.py`), image capture, and simulation of camera data (`sim_camera_adapter.py`).
- **Detection Agent:** Processes FastSAM segmentation on the client computer.
- **Grasp Agent:** A persistent inference server (`ContactGraspnet_Server.py`) running on a GPU computer, providing grasp predictions via an HTTP interface.
- **User Agent (UI):** A web page (running in the Gungnir client) that manages the interaction between the prediction data and the user approval.
- **Robotics Agent:** Orchestrates motion planning (`Cartesian_Path_Planner.py`) and joint trajectory execution via MoveIt 2 and the FANUC driver.

## Assistant Instructions
Before beginning any task, review the following:
1.  `README.md`: Understand the overall layers, system architecture, and the technical details of the hardware/software interfaces.
2.  `TODO.md`: Check the current milestone and task checklist. Work only on the item you are given; do not start or complete unnamed work.
3.  Project Status: Check the "Project status" section in `README.md` to understand the current development progress.
4.  Local Rules: Check for any `AGENTS.md` files in the specific subdirectory you are editing; they provide local context and constraints.
5.  Dependency Rule: Ensure that any changes to a component respect its position in the pipeline (e.g., changing the output format of the Grasp Agent requires corresponding changes in the UI and Robotics Agents).
