# Gungnir: flowcharts of the AI-assisted code

One drawing set per file marked “Flowchart: Yes” in the README’s AI-use disclosure, traced from the code at the current commit of jcsnyds/Gungnir.

[Overview](#overview)[Grasp server](#contactgraspnet-server)[Client](#gungnir-client-ros2)[Planner](#cartesian-path-planner)[Gripper](#gripper-node)[L515 camera](#l515-node)[Launch files](#launch-files)[setup.py](#setup)

## Overview: one capture-to-pick cycle

How the seven pieces talk to each other. Every robot motion waits for the operator’s approval; red boxes in the charts below are the places where a step stops the sequence.

Drawing the diagrams…

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "14px"}}}%%
sequenceDiagram
    autonumber
    actor Op as Operator (browser)
    participant Cam as l515_node.py
    participant Cli as Gungnir_Client_ROS2.py
    participant LLM as llama-server (Gemma 4)
    participant Srv as ContactGraspnet_Server.py (GPU)
    participant Pln as Cartesian_Path_Planner.py
    participant Grp as gripper_node.py
    participant Bot as MoveIt 2 + FANUC CRX

    Cam-)Cli: depth, colour, camera_info topics (≤ 10 Hz)
    Cli->>Srv: GET /health every 1 s
    Op->>Cli: Capture & run (+ optional prompt)
    opt prompt given and LLM enabled
        Cli->>LLM: find the named object
        LLM-->>Cli: bounding box (or failure → full frame)
    end
    Cli->>Cli: crop + shift K, FastSAM segment, save input.npz
    Cli->>Srv: POST /infer (input.npz)
    Srv-->>Cli: result.npz (grasps, scores)
    Cli->>Cli: best grasp → TCP pose, draw views
    Cli->>Pln: --plan-only (dry run)
    Pln->>Bot: /compute_cartesian_path (approach, grasp)
    Pln-->>Cli: GUNGNIR_POSE / GUNGNIR_JOINTS
    Cli-->>Op: approval panel (score, pose, joint angles)
    Op->>Cli: Approve
    Cli->>Grp: open
    Cli->>Pln: approach then grasp
    Pln->>Bot: plan + /execute_trajectory
    Cli->>Grp: close
    Cli->>Pln: retreat (dz = -retreat distance)
    Pln->>Bot: plan + execute
    Cli-->>Op: pick finished / where it stopped
```

## `ContactGraspnet_Server.py`

The persistent Contact-GraspNet inference server that runs on the GPU computer (Jetson Orin Nano, or a Linux/WSL2 PC with an NVIDIA GPU). It loads the network once and answers HTTP requests from the client on port 8765.

**AI use:** written by Claude, later converted from a pipe protocol to HTTP, with a CUDA library path fix for WSL2 (see the AI use statement at the top of the file). Tested on the Jetson and on WSL2.

### 1. Start-up and the main-thread job loop

TensorFlow only runs on the main thread, so the HTTP server runs in a background thread and hands jobs to the main thread through a queue.

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    START(["python ContactGraspnet_Server.py"]) --> ARGS["Parse options<br/>--port 8765, --token, --repo-dir,<br/>--ckpt-dir, --forward-passes 5"]
    ARGS --> ENV{"bootstrap_env():<br/>TF_USE_LEGACY_KERAS, CUDA_LAUNCH_BLOCKING,<br/>LD_LIBRARY_PATH (TF dir + pip CUDA 12 libs)<br/>all already set?"}
    ENV -- "no: set the missing ones" --> REEXEC["os.execv: restart this same<br/>command so the dynamic linker<br/>sees the new LD_LIBRARY_PATH"]
    REEXEC --> START
    ENV -- "yes" --> LOGCAP["capture_output():<br/>redirect stdout/stderr into a pipe;<br/>log-pump thread keeps the last 300 lines<br/>and echoes them to the terminal"]
    LOGCAP --> SIG["Install SIGINT / SIGTERM / SIGHUP<br/>handlers → die(0)"]
    SIG --> SHARED["Shared state: state = starting,<br/>random boot_id, job queue"]
    SHARED --> BIND{"Bind ThreadingHTTPServer<br/>on host:port?"}
    BIND -- "OSError<br/>(port in use)" --> DIE2(["print error, exit code 2"])
    BIND -- "ok" --> HTTP["Start HTTP thread<br/>(serve_forever)<br/>/health already answers 'starting'"]
    HTTP --> HINT["Print the client hint:<br/>ros2 launch gungnir gungnir.full.launch.py<br/>grasp_server:=&lt;LAN ip&gt; mode:=real"]
    HINT --> LOAD["GraspModel.__init__():<br/>disable eager mode, check a GPU exists,<br/>memory growth on, check checkpoint exists,<br/>build network, load weights,<br/>build Panda gripper wireframe"]
    LOAD -- "any exception<br/>(no GPU, no checkpoint, import error)" --> DIE2
    LOAD -- "loaded" --> READY["state = ready<br/>'Model ready'"]
    READY --> WAIT["serve_jobs(): wait for<br/>the next Job on the queue"]
    WAIT --> INFER["model.infer(input.npz → result.npz, z_range)"]
    INFER --> OK{"Inference<br/>succeeded?"}
    OK -- "yes" --> SETREADY["state = ready<br/>job.done.set()"]
    SETREADY --> WAIT
    OK -- "no (e.g. sticky<br/>CUDA error)" --> FAIL["job.error = message<br/>state = starting<br/>job.done.set()"]
    FAIL --> RESP["Wait ≤ 10 s for the HTTP thread<br/>to send the 500 reply"]
    RESP --> RESTART["restart_self(): os.execv<br/>(fresh process, new CUDA context,<br/>new boot_id)"]
    RESTART --> START

    classDef io fill:#dbeafe,stroke:#2563eb,color:#0f172a
    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class START,HINT io
    class ENV,BIND,OK dec
    class DIE2,FAIL,RESTART,REEXEC bad
    class READY,SETREADY good
```

### 2. Inside `model.infer()`

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    A(["infer(input_path, output_path, z_range)"]) --> B["z_range = client's X-Z-Min / X-Z-Max<br/>or default 0.1–9.0 m"]
    B --> C["load_available_input_data():<br/>segmap, rgb, depth, K, pc_full, pc_colors"]
    C --> D{"Point cloud<br/>in the file?"}
    D -- "no (normal: depth image)" --> E["extract_point_clouds():<br/>back-project depth with K,<br/>keep points inside z_range,<br/>attach rgb colours"]
    D -- "yes" --> F
    E --> F["predict_scene_grasps()<br/>whole scene (segment -1),<br/>local_regions = False, filter_grasps = False,<br/>forward_passes = N"]
    F --> G["save_result() → result.npz (no pickles):<br/>grasps (N,4,4) camera frame, scores (N),<br/>contact_pts, pc_full, pc_colors,<br/>gripper_points, gripper_segments"]
    G --> H(["return num_grasps, seconds"])
```

### 3. HTTP request handling (one HTTP thread per request)

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    REQ(["HTTP request from the client"]) --> AUTH{"Token required and<br/>Authorization: Bearer token<br/>wrong or missing?"}
    AUTH -- "yes" --> R401(["401 Missing or wrong token"])
    AUTH -- "no" --> ROUTE{"Method + path"}
    ROUTE -- "GET /health" --> H200(["200 JSON: state, message, boot_id,<br/>forward_passes, last 20 log lines"])
    ROUTE -- "POST /restart" --> RST["state = starting<br/>reply 200 ok"] --> RSTT(["after 0.5 s: restart_self()"])
    ROUTE -- "other" --> R404(["404 Not found"])
    ROUTE -- "POST /infer" --> HDR{"Content-Length and<br/>X-Z-Min / X-Z-Max valid,<br/>size 1 B – 256 MB?"}
    HDR -- "no" --> R400A(["400 bad headers / size"])
    HDR -- "yes" --> STATE{"state == ready?"}
    STATE -- "no (starting / busy)" --> R409(["409 not ready"])
    STATE -- "yes" --> BUSY["state = busy<br/>temporary folder"]
    BUSY --> READ["Read the body → input.npz"]
    READ --> VAL{"Complete upload and<br/>validate_npz(): plain numeric<br/>arrays, no pickles?"}
    VAL -- "no" --> BACK["state = ready"] --> R400B(["400 Rejected input"])
    VAL -- "yes" --> QUEUE["Put Job on the queue<br/>wait for job.done<br/>(main thread runs the model)"]
    QUEUE --> ERR{"job.error?"}
    ERR -- "yes" --> R500(["500 error text<br/>(server then restarts itself)"])
    ERR -- "no" --> R200(["200 result.npz<br/>X-Num-Grasps, X-Seconds"])
    R500 --> SETR["job.responded.set()"]
    R200 --> SETR

    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    class R401,R404,R400A,R400B,R409,R500 bad
    class H200,R200 good
    class AUTH,ROUTE,HDR,STATE,VAL,ERR dec
```

## `Gungnir_Client_ROS2.py`

The Gungnir client on the camera computer: a ROS 2 node plus a Flask web page (port 8000). It reads the camera topics, optionally asks Gemma 4 to crop the image to a named object, segments it with FastSAM, sends it to the GPU grasp server, shows the grasps, proposes the best one, dry-runs it in MoveIt, and runs the pick after a person approves it.

**AI use:** first written by Claude; ChatGPT moved the camera to ROS 2 topics; Claude added best-grasp selection, the approval panel, grasp-to-TCP conversion, the approach move, the pick sequence, the dry-run preview and LLM crop padding (see the AI use statement at the top of the file). Not yet tested end to end on hardware.

### 1. Start-up

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    S(["Gungnir_Client_ROS2.py &lt;server&gt; [options]<br/>(started by gungnir.full.launch.py)"]) --> P["Parse options: server, token, LLM,<br/>planner, approach / retreat distance,<br/>gripper, min score, approval timeout"]
    P --> V{"Options valid?<br/>speed 0–1, approach & retreat 0–0.5 m,<br/>LLM timeout / pad / min size"}
    V -- "no" --> X(["parser.error: exit"])
    V -- "yes" --> G{"Gripper on and<br/>gripper_node.py found?"}
    G -- "no" --> W["Warn: picks will fail at<br/>'Opening the gripper'"]
    G -- "yes" --> ST
    W --> ST["Shared state: pending, latest, proposal,<br/>gripper, activity + locks<br/>make_callbacks() → on_done / on_error"]
    ST --> R["rclpy.init()<br/>SIGTERM / SIGHUP → same cleanup as Ctrl-C"]
    R --> SL["ServerLink: poll GET /health every second<br/>(state, boot_id → restart count, log)"]
    R --> CF["CameraFeed node: subscribe to<br/>/camera/color/image_raw,<br/>/camera/depth/image_rect_raw,<br/>/camera/color/camera_info<br/>keep latest depth, rgb, K + JPEGs"]
    SL --> APP
    CF --> APP["create_app(): load FastSAM,<br/>register the web routes"]
    APP --> RUN["Flask serves http://host:8000<br/>until stopped"]
    RUN --> STOP(["Cleanup: stop running planners,<br/>stop ServerLink, destroy camera node,<br/>rclpy.shutdown()"])
```

### 2. Capture & run (`POST /api/capture`)

The LLM step is an optimisation: any failure falls back to the full frame and records the reason in `meta.json`.

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    A(["User presses Capture & run<br/>(optional prompt, e.g. 'the red can')"]) --> F{"Camera frame<br/>available?"}
    F -- "no" --> E503(["503 No camera frame yet"])
    F -- "yes: snapshot depth, rgb, K" --> M{"Robot moving?"}
    M -- "yes" --> E409a(["409 Wait for the move"])
    M -- "no" --> PR{"Prompt empty or<br/>--no-llm?"}
    PR -- "yes" --> NOCROP["crop_reason recorded"]
    PR -- "no" --> LLM["get_bounding_boxes(rgb, prompt)<br/>Gemma 4 via llama-server<br/>(BEFORE taking the capture lock)"]
    LLM --> LV{"Any valid box<br/>(4 numbers, x1&gt;x0, y1&gt;y0)?"}
    LLM -- "exception: unreachable,<br/>parse error, no module" --> NOCROP
    LV -- "no" --> NOCROP
    LV -- "yes" --> PICK["Pick the detection with the<br/>highest confidence (then largest area)"]
    PICK --> LOCK
    NOCROP --> LOCK{"Take lock:<br/>server ready, nothing pending,<br/>robot not moving?"}
    LOCK -- "no" --> E409b(["409 Not ready / busy / moving"])
    LOCK -- "yes" --> HAS{"Detection?"}
    HAS -- "yes" --> EXP["expand_box(): pad 0.5 per side,<br/>at least 128 px, kept inside image<br/>crop_frame(): crop depth & rgb,<br/>shift K principal point (cx-x0, cy-y0)"]
    HAS -- "no" --> FULL["Use the full frame"]
    EXP --> SEG
    FULL --> SEG["FastSAM: segment the<br/>(cropped) rgb → seg_map"]
    SEG --> SAVE["New run folder output/runs/&lt;timestamp&gt;/<br/>input.npz (depth, K, rgb, seg_map)<br/>full.npz if cropped<br/>meta.json (prompt, z range, crop info)"]
    SAVE --> SUB{"server.submit(): POST /infer<br/>in a background thread"}
    SUB -- "not ready" --> E503b(["503 server not ready"])
    SUB -- "started" --> OKR(["200 {id: run_id}<br/>browser polls /api/status"])

    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    classDef ai fill:#f3e8ff,stroke:#9333ea,color:#0f172a
    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    class E503,E409a,E409b,E503b bad
    class LLM,SEG ai
    class F,M,PR,LV,LOCK,HAS,SUB dec
```

### 3. Inference result → move proposal → dry run

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    A(["ServerLink._run(): upload input.npz<br/>POST /infer (timeout 300 s)"]) --> R{"HTTP 200?"}
    R -- "no / exception" --> ERR["state = starting<br/>on_error(): last_error shown in UI,<br/>pending cleared"]
    R -- "yes" --> W["Write result.npz<br/>state = ready → on_done()"]
    W --> BV["build_views():<br/>best = argmax(scores)<br/>grasp_to_target(): 4×4 grasp @ TCP_IN_GRASP<br/>→ xyz (m) + roll/pitch/yaw (rad)"]
    BV --> OV["Draw overlay.jpg (2D, score tiers,<br/>crop box) and scene.json (3D Plotly)<br/>on the full frame if cropped"]
    OV --> ANY{"Any grasps?"}
    ANY -- "no" --> NP(["No proposal; results shown"])
    ANY -- "yes" --> MIN{"best score ≥ --min-score?"}
    MIN -- "no" --> SK(["proposal status = skipped<br/>(no move offered)"])
    MIN -- "yes" --> AW["proposal status = awaiting<br/>expires_at = now + approval timeout"]
    AW --> PV{"--no-joint-preview?"}
    PV -- "yes" --> UI
    PV -- "no" --> DRY["preview_joints() thread:<br/>Cartesian_Path_Planner.py --plan-only<br/>--approach-distance (robot NOT moved)"]
    DRY --> PARSE["Parse GUNGNIR_POSE / GUNGNIR_JOINTS lines<br/>→ TCP poses and joint angles<br/>at approach and grasp"]
    PARSE --> PVOK{"Planner exit 0?"}
    PVOK -- "yes" --> PVG["preview ok"]
    PVOK -- "no" --> PVB["preview failed: 'approving<br/>would most likely be refused'"]
    PVG --> UI(["Approval panel in the browser:<br/>score, pose, joint angles,<br/>Approve / Decline"])
    PVB --> UI

    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    class ERR,PVB,SK bad
    class PVG,UI good
    class R,ANY,MIN,PV,PVOK dec
```

### 4. Approval and the pick sequence (`/api/move/approve` → `run_move()`)

Nothing moves until a person approves. Each step runs only if the one before it succeeded.

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    U(["Operator clicks"]) --> CH{"Approve or Decline?"}
    CH -- "Decline" --> DEC(["status = declined<br/>robot not moved"])
    CH -- "Approve" --> C1{"Planner script exists?"}
    C1 -- "no" --> E500(["500 planner not found"])
    C1 -- "yes" --> C2{"Proposal is current<br/>and status awaiting?"}
    C2 -- "no" --> E409(["409 no longer current"])
    C2 -- "yes" --> C3{"Approval expired?"}
    C3 -- "yes" --> EXP(["status = expired<br/>'Capture & run again'"])
    C3 -- "no" --> C4{"Gripper command<br/>still running?"}
    C4 -- "yes" --> E409g(["409 try again"])
    C4 -- "no" --> RUN["status = running<br/>start run_move() thread"]
    RUN --> G1{"Gripper enabled?"}
    G1 -- "yes" --> OPEN["gripper_node.py open"]
    OPEN -- "fails" --> F1(["failed: gripper did not open,<br/>robot NOT moved"])
    OPEN -- "ok" --> MOVE
    G1 -- "no" --> MOVE["Cartesian_Path_Planner.py<br/>6 numbers + --approach-distance<br/>(approach point, then straight in)"]
    MOVE --> MC{"Planner exit code"}
    MC -- "&lt; 0 (killed, 300 s limit)" --> F2(["failed: check the robot state"])
    MC -- "≠ 0" --> F3(["failed: path incomplete or joint jump;<br/>gripper not closed"])
    MC -- "0" --> G2{"Gripper enabled?"}
    G2 -- "no" --> DONE2(["succeeded: robot at target"])
    G2 -- "yes" --> CLOSE["gripper_node.py close"]
    CLOSE -- "fails" --> F4(["failed: at grasp, gripper not closed,<br/>no retreat"])
    CLOSE -- "ok" --> RT{"retreat distance &gt; 0?"}
    RT -- "no" --> DONE(["succeeded: gripper closed<br/>(no sensors: check the part)"])
    RT -- "yes" --> RETR["Planner: dz = -retreat<br/>in the TCP frame (back out)"]
    RETR -- "fails" --> F5(["failed: at grasp with gripper CLOSED"])
    RETR -- "ok" --> DONE

    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef act fill:#ffedd5,stroke:#ea580c,color:#0f172a
    class DEC,E500,E409,EXP,E409g,F1,F2,F3,F4,F5 bad
    class DONE,DONE2 good
    class CH,C1,C2,C3,C4,G1,MC,G2,RT dec
    class OPEN,MOVE,CLOSE,RETR act
```

## `Cartesian_Path_Planner.py`

A one-shot ROS 2 node that plans a straight-line TCP move with MoveIt 2 (`/compute_cartesian_path`) and executes it (`/execute_trajectory`). The client runs it as a subprocess for the dry run (`--plan-only`), the pick and the retreat. It exits 0 on success and 1 on anything else.

**AI use:** ChatGPT helped write the MoveIt straight-line planner; Claude added options, the approach move and the dry-run report (see the AI use statement at the top of the file). Tested on hardware.

### 1. Main flow

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    S(["Cartesian_Path_Planner.py [numbers] [options]"]) --> N{"How many numbers?"}
    N -- "not 0, 3 or 6" --> X(["exit: give 0, 3 or 6 numbers"])
    N -- "ok" --> AP{"--approach-distance set<br/>without a 6-number pose,<br/>or outside 0–0.5 m?"}
    AP -- "yes" --> X
    AP -- "no" --> INIT["rclpy.init()<br/>CartesianPathPlanner node:<br/>TF listener, /compute_cartesian_path client,<br/>/execute_trajectory action client"]
    INIT --> T{"6 numbers?"}
    T -- "yes" --> ABS["target = absolute pose<br/>x y z roll pitch yaw<br/>in --frame (camera frame)"]
    T -- "0 or 3" --> REL["target = current TCP pose (TF)<br/>+ dx dy dz (default dz = 1 cm)"]
    ABS --> TWO
    REL --> TWO{"approach distance &gt; 0?"}

    TWO -- "no: single move" --> RP1["Report target TCP pose in<br/>the world frame (GUNGNIR_POSE)"]
    RP1 --> PC1["plan_and_check(target)"]
    PC1 --> PJ1["Print joint angles at the end<br/>(GUNGNIR_JOINTS)"]
    PJ1 --> PO1{"--plan-only?"}
    PO1 -- "yes" --> RES["success = plan found<br/>'robot was NOT moved'"]
    PO1 -- "no" --> EX1["execute_plan()"]
    EX1 --> RES2["success = MoveIt SUCCESS"]

    TWO -- "yes: two-stage move" --> FIX["to_fixed_frame(): re-express target in the<br/>robot base frame using TF now<br/>(the camera moves with the arm)"]
    FIX --> BO["approach = back_off_pose():<br/>target moved back along its own<br/>z (approach) axis by the distance"]
    BO --> RP2["Report approach and grasp TCP<br/>poses in the world frame"]
    RP2 --> PA["plan_and_check(approach)<br/>from the current joints"]
    PA -- "ok" --> PG["plan_and_check(grasp, pre-check)<br/>starting from the END joints<br/>of the approach plan"]
    PA -- "refused" --> PO2
    PG --> PO2{"--plan-only?"}
    PO2 -- "yes" --> RES3["success = both plans found<br/>'robot was NOT moved'"]
    PO2 -- "no" --> BOTH{"Both plans found?"}
    BOTH -- "no" --> FAILX["success = False<br/>(nothing executed)"]
    BOTH -- "yes" --> EXA["execute approach plan"]
    EXA -- "fails" --> FA["'approach move failed;<br/>final move not made'"]
    EXA -- "ok" --> SET["wait to settle"]
    SET --> PG2["Re-plan grasp from the real<br/>current position: plan_and_check()"]
    PG2 -- "refused" --> FB["'stopped at the approach point'"]
    PG2 -- "ok" --> EXG["execute grasp plan<br/>success = MoveIt SUCCESS"]

    RES --> OUT
    RES2 --> OUT
    RES3 --> OUT
    FAILX --> OUT
    FA --> OUT
    FB --> OUT
    EXG --> OUT(["destroy node, rclpy.shutdown()<br/>exit 0 if success else 1"])

    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    classDef act fill:#ffedd5,stroke:#ea580c,color:#0f172a
    class N,AP,T,TWO,PO1,PO2,BOTH dec
    class X,FAILX,FA,FB bad
    class EX1,EXA,EXG act
```

### 2. `plan_and_check()` and `execute_plan()`

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    A(["plan_and_check(pose, frame, max_joint_step)"]) --> REQ["GetCartesianPath request:<br/>one waypoint, eef step 1 cm,<br/>avoid_collisions = True,<br/>velocity/accel scaling = --speed,<br/>optional start joint state"]
    REQ --> SV{"Service available<br/>within 5 s and answers<br/>within 30 s?"}
    SV -- "no" --> NONE(["return None"])
    SV -- "yes" --> FR{"fraction ≥ 99.9 %?"}
    FR -- "no" --> INC["'planning was incomplete.<br/>Execution canceled.'"] --> NONE
    FR -- "yes" --> JS{"Largest joint step between<br/>points &gt; --max-joint-step?<br/>(IK branch flip near a singularity)"}
    JS -- "yes" --> JUMP["'Path jumps … deg.<br/>Execution canceled.'"] --> NONE
    JS -- "no" --> OK(["return the trajectory"])

    E(["execute_plan(trajectory)"]) --> AS{"Action server<br/>within 5 s?"}
    AS -- "no" --> EF(["False"])
    AS -- "yes" --> GOAL{"Goal accepted<br/>within 10 s?"}
    GOAL -- "no" --> EF
    GOAL -- "yes" --> RESU{"Result within 120 s<br/>and error code SUCCESS?"}
    RESU -- "no" --> EF
    RESU -- "yes" --> ET(["True"])

    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class SV,FR,JS,AS,GOAL,RESU dec
    class NONE,EF,INC,JUMP bad
    class OK,ET good
```

## `gripper_node.py`

Drives the pneumatic gripper through two outputs on the CRX end-effector connector (default RO\[1\] = close coil, RO\[2\] = open coil) using FANUC's `/fanuc_gpio_controller/set_bool_io` service. The same file runs in two modes: as a long-running node (started by `gungnir.launch.py`) or as a one-shot command (`gripper_node.py open|close`, used by the client).

**AI use:** written by Claude from the team's wiring description (see the AI use statement at the top of the file). Tested with stand-in modules, not yet on hardware.

### 1. Modes and the service call

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    S(["gripper_node.py [open|close]"]) --> M{"Command given?"}

    M -- "no: node mode" --> P["Read parameters: io_type RO/DO,<br/>close_output 1, open_output 2,<br/>actuation_time 1.0 s, pulse,<br/>io_service_ns, io_timeout 3 s"]
    P --> PV{"Valid? io_type RO or DO,<br/>outputs ≥ 1 and different,<br/>actuation_time ≥ 0"}
    PV -- "no" --> X2(["'Invalid settings', exit 2"])
    PV -- "yes" --> NODE["Create: set_bool_io client (reentrant group),<br/>latched ~/state topic = unknown,<br/>~/open and ~/close Trigger services<br/>(one mutually exclusive group:<br/>one command at a time)"]
    NODE --> SPIN["MultiThreadedExecutor (4 threads)<br/>spin until Ctrl-C"]
    SPIN --> CB["Service call ~/open or ~/close"]
    CB --> MOV["publish state opening / closing"]
    MOV --> SEQ[["GripperSequencer.run(command)<br/>(see chart 2)"]]
    SEQ --> R{"ok?"}
    R -- "yes" --> ST1["publish open / closed"]
    R -- "no" --> ST2["publish fault"]
    ST1 --> RESP["Trigger response:<br/>success + message"]
    ST2 --> RESP
    RESP --> SPIN

    M -- "open / close: command mode" --> CN["Temporary node; Trigger client for<br/>/gungnir_gripper/&lt;command&gt;"]
    CN --> AV{"Service available<br/>within 5 s?"}
    AV -- "no" --> E1(["'Is gripper_node.py running?'<br/>exit 1"])
    AV -- "yes" --> CALL["Call it, wait ≤ --timeout (15 s)"]
    CALL --> ANS{"Answer with success?"}
    ANS -- "yes" --> E0(["print message, exit 0"])
    ANS -- "no / timeout" --> E1b(["print message, exit 1"])

    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class M,PV,R,AV,ANS dec
    class X2,E1,E1b,ST2 bad
    class E0,ST1 good
```

### 2. `GripperSequencer.run()` — never leaves both coils on

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    A(["run(command)"]) --> K{"command is<br/>open or close?"}
    K -- "no" --> F0(["False: unknown command"])
    K -- "yes" --> OFF["set_io(OTHER coil, OFF)<br/>e.g. close: RO[2] = OFF"]
    OFF -- "fails" --> F1(["False: gripper NOT switched"])
    OFF -- "ok" --> ON["set_io(THIS coil, ON)<br/>e.g. close: RO[1] = ON"]
    ON -- "fails" --> UNDO["try set_io(THIS coil, OFF)"] --> F2(["False: may not have moved"])
    ON -- "ok" --> WAIT["sleep actuation_time<br/>(no sensors: time for the jaws)"]
    WAIT --> PU{"pulse = True?"}
    PU -- "no" --> OK(["True: 'Gripper open/closed<br/>(commanded, not sensed)'"])
    PU -- "yes" --> OFF2["set_io(THIS coil, OFF)"]
    OFF2 -- "ok" --> OK
    OFF2 -- "fails" --> F3(["False: switched, but coil<br/>could not be turned off"])

    subgraph IO ["set_io(index, value): one write through FANUC's service"]
        I1["wait for /fanuc_gpio_controller/set_bool_io<br/>(io_timeout)"] --> I2["call_async(io_type, index, value)<br/>wait on an Event (other executor<br/>thread delivers the answer)"]
        I2 --> I3{"answer in time and<br/>result == 0?"}
        I3 -- "yes" --> I4["(True, 'ok')"]
        I3 -- "no" --> I5["(False, reason)"]
    end

    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class K,PU,I3 dec
    class F0,F1,F2,F3,I5 bad
    class OK,I4 good
```

## `l515_node.py`

ROS 2 camera node for the Intel RealSense L515. A background thread captures frames through the project's `l515` wrapper (or replays a saved capture with `fake_dir`) and publishes depth, colour and camera info in `camera_depth_optical_frame`.

**AI use:** generated by Claude (see the AI use statement at the top of the file). Tested with a real L515 in mock mode.

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    S(["l515_node.py (started by gungnir.launch.py<br/>when camera:=real)"]) --> P["Parameters: frame_id, max_rate 10 Hz,<br/>swap_rb, l515_path, fake_dir,<br/>640×480 @ 30 fps"]
    P --> PUB["Publishers:<br/>/camera/depth/image_rect_raw (32FC1)<br/>/camera/color/image_raw (rgb8)<br/>/camera/depth/camera_info<br/>/camera/color/camera_info"]
    PUB --> TH["Start capture thread; main thread rclpy.spin()"]
    TH --> LOOP{"Stop requested?"}
    LOOP -- "yes" --> CLOSE["Close the camera"]
    LOOP -- "no" --> OPEN{"Camera open?"}
    OPEN -- "no" --> SRC{"fake_dir set?"}
    SRC -- "yes" --> FAKE["FakeL515: replay depth.npy,<br/>k.npy, rgb.npy at max_rate"]
    SRC -- "no" --> REAL["add l515_path to sys.path<br/>import l515 → L515(640, 480, 30)"]
    FAKE --> CAP
    REAL --> CAP
    OPEN -- "yes" --> CAP["cam.capture_image()"]
    CAP --> RATE{"Less than 1/max_rate<br/>since the last publish?"}
    RATE -- "yes: skip" --> LOOP
    RATE -- "no" --> CONV["depth: NaN/inf → 0 (float32 m)<br/>colour: BGR → RGB unless swap_rb<br/>K read once from the camera"]
    CONV --> SEND["_publish(): build Image + CameraInfo<br/>(plumb_bob, zero distortion, same stamp)<br/>publish all four topics"]
    SEND --> RST["failures = 0"] --> LOOP

    CAP -- "ImportError" --> FATAL["'Cannot import l515': fatal = True"] --> CLOSE
    CAP -- "other exception" --> FL["failures += 1, warn (throttled 5 s)"]
    FL --> F5{"failures ≥ 5?"}
    F5 -- "yes" --> REOPEN["close camera; reopen next loop"] --> BK
    F5 -- "no" --> BK["sleep min(2 s, 0.2 s × failures)"] --> LOOP
    CLOSE --> FIN{"fatal?"}
    FIN -- "yes" --> X1(["rclpy.shutdown(), exit 1"])
    FIN -- "no" --> X0(["exit 0"])

    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    classDef cam fill:#dbeafe,stroke:#2563eb,color:#0f172a
    class LOOP,OPEN,SRC,RATE,F5,FIN dec
    class FATAL,FL,X1 bad
    class CAP,SEND,PUB cam
```

## `gungnir.launch.py` and `gungnir.full.launch.py`

`gungnir.launch.py` starts the robot side (robot description, ros2_control, MoveIt 2, RViz, camera, gripper) in one of three modes: `sim` (Gazebo), `mock` (mock hardware) or `real` (FANUC driver). `gungnir.full.launch.py` includes it and adds the Gungnir client and, when needed, the local Gemma 4 LLM server.

**AI use:** `gungnir.launch.py` was written by the team and extended by Claude (safe start-up, arm choice, gripper, LLM server); `gungnir.full.launch.py` was written by Claude (see the AI use statements in the files). Partly tested on hardware.

### 1. `gungnir.launch.py` → `launch_setup()`

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    S(["ros2 launch gungnir gungnir.launch.py<br/>mode:= sim | mock | real, camera:= auto | sim | real | none"]) --> CAM["camera:=auto → sim in sim mode,<br/>real in real mode, none in mock"]
    CAM --> CC{"camera / mode<br/>combination valid?"}
    CC -- "camera:=sim without mode:=sim,<br/>or camera:=real with mode:=sim" --> ERR(["RuntimeError: stop the launch"])
    CC -- "ok" --> CG{"clean_gazebo:=true?"}
    CG -- "yes" --> KILL["Stop this user's left-over<br/>ign/gz gazebo processes<br/>(SIGTERM, then SIGKILL)"]
    CG -- "no" --> MV
    KILL --> MV["Robot model (default crx30ia) →<br/>per-arm joint-limits file<br/>MoveItConfigsBuilder: URDF xacro, SRDF,<br/>controllers, joint limits"]
    MV --> COMMON["Build common nodes: robot_state_publisher,<br/>move_group, RViz, joint_state_broadcaster and<br/>joint_trajectory_controller spawners"]
    COMMON --> GR{"gripper:=true?"}
    GR -- "yes" --> GV{"gripper_* arguments valid?<br/>whole numbers ≥ 1, different,<br/>actuation time ≥ 0"}
    GV -- "no" --> ERR
    GV -- "yes" --> GN["gripper_node.py node"]
    GR -- "no" --> CAMR
    GN --> CAMR{"camera = real?"}
    CAMR -- "yes" --> L5{"fake_camera_dir set, or<br/>l515.py found (explicit path,<br/>project folders, or importable)?"}
    L5 -- "no" --> L5E["Log ERROR: no camera node"]
    L5 -- "yes" --> L5N["l515_node.py"]
    CAMR -- "no" --> VIZ
    L5E --> VIZ
    L5N --> VIZ["camera_viz.py if camera ≠ none;<br/>world_markers.py if show_world"]
    VIZ --> MODE{"mode"}

    MODE -- "mock / real" --> HW["ros2_control_node + spawners"]
    HW --> IO{"mode"}
    IO -- "real" --> GPIO["spawn fanuc_gpio_controller<br/>(real set_bool_io)"]
    IO -- "mock" --> STUB["sim_gripper_stub.py<br/>(logs IO writes only)"]
    GPIO --> L1(["Launch: nodes + gripper + camera<br/>+ move_group + RViz"])
    STUB --> L1

    MODE -- "sim" --> GZ["ign gazebo server (world SDF)<br/>GUI after 8 s if gazebo_gui<br/>spawn robot, ros_gz_bridge (/clock,<br/>sim camera topics), gripper stub"]
    GZ --> SIMCAM{"camera = sim?"}
    SIMCAM -- "yes" --> ADP["sim_camera_adapter.py<br/>(+ optional depth noise)"]
    SIMCAM -- "no" --> JTC
    ADP --> JTC{"joint_trajectory_controller<br/>spawner exit code 0?"}
    JTC -- "yes" --> L2(["start move_group + RViz"])
    JTC -- "no" --> SD(["Explain the cause (left-over Gazebo)<br/>and shut the launch down"])
    GZ -. "on shutdown, if clean_gazebo" .-> KILL2["stop Gazebo processes"]

    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class CC,CG,GR,GV,CAMR,L5,MODE,IO,SIMCAM,JTC dec
    class ERR,L5E,SD bad
    class L1,L2 good
```

### 2. `gungnir.full.launch.py` → `client_setup()` and `llm_server_actions()`

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    S(["ros2 launch gungnir gungnir.full.launch.py<br/>grasp_server:=&lt;GPU ip&gt; mode:=…"]) --> BASE["Include gungnir.launch.py<br/>(sibling file first, then package share)"]
    S --> LC{"launch_client:=true?"}
    LC -- "no" --> NOC(["robot side only"])
    LC -- "yes" --> SCR{"client_script:= or<br/>$GUNGNIR_CLIENT_SCRIPT given?"}
    SCR -- "yes" --> SE{"file exists?"}
    SE -- "no" --> ERR(["RuntimeError: client script not found"])
    SCR -- "no" --> SRCH["Search: source tree scripts/, configured path,<br/>package lib/ and share/, current folder"]
    SRCH --> SF{"found?"}
    SF -- "no" --> ERR
    SF -- "yes" --> PY
    SE -- "yes" --> PY{"client_python:= or<br/>$GUNGNIR_PYTHON given?"}
    PY -- "no" --> VENV{".venv/ or venv/ found<br/>up to the repo root?"}
    VENV -- "no" --> WARN["Warn; use the launch's own python3"]
    VENV -- "yes" --> CMD
    PY -- "yes" --> CMD
    WARN --> CMD["Command: python client [grasp_server]<br/>--port 8000"]
    CMD --> MO{"Client has --move-frame<br/>(robot-move feature)?"}
    MO -- "no, but move_frame / planner_script given" --> ERR
    MO -- "no" --> NOTE["Note: no approval panel"]
    MO -- "yes" --> PL["add --move-frame / --planner-script<br/>(search next to the client and its parent)"]
    NOTE --> XA
    PL --> XA["append client_args;<br/>gripper:=false → --no-gripper"]
    XA --> LLM{"launch_llm"}
    LLM -- "false, or --no-llm in args" --> NOLLM["no LLM server"]
    LLM -- "auto and --llm-url / $LLM_URL<br/>is not this computer" --> NOLLM
    LLM -- "auto (local URL) or true" --> FIND{"start_llm_server.py found<br/>above the client folder?"}
    FIND -- "no" --> NOLLM2["Warn: captures use the full frame"]
    FIND -- "yes" --> RUNLLM["ExecuteProcess: start_llm_server.py<br/>--no-install --port 8080<br/>(log when it exits)"]
    NOLLM --> CL
    NOLLM2 --> CL
    RUNLLM --> CL["ExecuteProcess gungnir_client<br/>(after client_delay if &gt; 0)"]
    CL --> CAMW{"camera resolves to none?"}
    CAMW -- "yes" --> CW["Warn: Capture button stays disabled"]
    CAMW -- "no" --> FIN
    CW --> FIN(["Log 'web page: http://localhost:8000';<br/>on client exit: log, rest keeps running"])

    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    classDef ai fill:#f3e8ff,stroke:#9333ea,color:#0f172a
    class LC,SCR,SE,SF,PY,VENV,MO,LLM,FIND,CAMW dec
    class ERR bad
    class RUNLLM ai
```

## `setup.py`

One-command installer. It detects which computer it runs on (Jetson Orin = aarch64 Linux, x86-64 Linux/WSL2 PC, or Windows) and installs what that computer needs. The x86-64 path covers both the client computer and an optional PC grasp server.

**AI use:** started by Claude; ChatGPT added the venv and ROS 2 installation; Claude added the workspace build, the PC GPU-server setup and the LLM server setup (see the AI use statement at the top of the file). Partly tested.

### 1. `main()`

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    S(["python3 setup.py [options]"]) --> A["Parse options (unknown options<br/>are passed to the RealSense setup)"]
    A --> R1{"Linux and not<br/>--skip-ros-setup?"}
    R1 -- "yes" --> ROS["ensure_ros2_installation():<br/>Ubuntu jammy → Humble, noble → Jazzy;<br/>if packages missing: add the ROS apt repo<br/>and apt-get install; source setup.bash"]
    R1 -- "no" --> VE
    ROS --> VE["ensure_venv_and_reexec():<br/>use the active venv / conda, or .venv / venv,<br/>or create .venv; enable system site-packages<br/>(for rclpy); re-run setup.py inside it"]
    VE --> DEP["Pick requirements + constraints<br/>for this platform (PIP_CONSTRAINT)"]
    DEP --> RS{"--skip-realsense?"}
    RS -- "no" --> RSS["Run IntelRealsense_Driver/setup.py"]
    RSS -- "fails on Windows" --> WX(["exit: build the DLL or<br/>use --skip-realsense"])
    RS -- "yes" --> PLAT1
    RSS -- "ok" --> PLAT1{"Platform"}
    PLAT1 -- "aarch64 Linux (Jetson)" --> JET["prepare_jetson(): check Orin +<br/>Python 3.12, remove CPU TensorFlow,<br/>install CUDA 13.2 PyTorch if needed"]
    PLAT1 -- "other" --> PIP
    JET --> PIP["pip install -r requirements"]
    PIP --> PLAT2{"Platform"}
    PLAT2 -- "Jetson" --> JK["pip install tf-keras (legacy Keras)<br/>build_contact_graspnet_tfops()<br/>unless --skip-tf-ops"]
    PLAT2 -- "x86-64 Linux" --> X86[["prepare_x86_gpu_server()<br/>(chart 2)"]]
    PLAT2 -- "Windows" --> WIN["Note: PointNet2 .so ops are<br/>Linux-only; use WSL2"]
    JK --> RB
    X86 --> RB
    WIN --> RB{"Linux and not<br/>--skip-ros-setup?"}
    RB -- "no" --> LLM
    RB -- "yes" --> VR["verify_ros2_python():<br/>rclpy + cv_bridge import in the venv"]
    VR --> BW{"--skip-ros-build, or Jetson<br/>without --force-ros-build?"}
    BW -- "yes" --> LLM
    BW -- "no" --> BUILD["build_ros_workspace():<br/>colcon / rosdep tools, optional clean,<br/>rosdep init / update / install,<br/>colcon build ws_fanuc, verify the package,<br/>make installed scripts executable"]
    BUILD --> LLM{"x86-64 Linux and<br/>not --skip-llm?"}
    LLM -- "yes" --> LS["prepare_llm_server()<br/>(Gemma 4 llama-server)"]
    LLM -- "no" --> VF
    LS --> VF{"--skip-verify?"}
    VF -- "yes" --> E0(["exit 0"])
    VF -- "no" --> VER["verify(): import checks for<br/>TensorFlow GPU, custom ops, PyTorch,<br/>legacy layers (Jetson) …"]
    VER --> EX(["exit 0 if all checks pass, else 1"])

    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    class R1,RS,PLAT1,PLAT2,RB,BW,LLM,VF dec
    class WX bad
```

### 2. `prepare_x86_gpu_server()` — turning a PC into a grasp server

```mermaid
%%{init: {"theme": "base", "flowchart": {"wrappingWidth": 240}, "themeVariables": {"fontSize": "14px", "lineColor": "#64748b"}}}%%
flowchart TD
    A(["prepare_x86_gpu_server(skip_tf_ops)"]) --> G{"NVIDIA GPU found<br/>(nvidia-smi)?"}
    G -- "no" --> NG(["Skip: this PC can still run the client<br/>(WSL hint: install the driver in Windows)"])
    G -- "yes" --> TF{"TensorFlow installed?"}
    TF -- "no" --> NT(["Warn and stop"])
    TF -- "yes" --> K["pip install matching tf-keras"]
    K --> TC{"TensorFlow sees the GPU<br/>(pip CUDA 12 libs on<br/>LD_LIBRARY_PATH)?"}
    TC -- "no" --> NTG(["Print help and stop"])
    TC -- "yes" --> SK{"--skip-tf-ops?"}
    SK -- "yes" --> DONE(["done"])
    SK -- "no" --> OPS{"Contact-GraspNet ops<br/>(tf_*_so_x86_64.so) load<br/>and run on the GPU?"}
    OPS -- "yes" --> DONE2(["nothing to build"])
    OPS -- "no" --> CU{"CUDA toolkit (nvcc) found?"}
    CU -- "no" --> CH(["Print CUDA toolkit install help"])
    CU -- "yes" --> BLD["bash compile_tf_ops.sh<br/>(GPU architecture detected)"]
    BLD -- "fails" --> BW(["Warn with exit code"])
    BLD -- "ok" --> DONE3(["operators built"])

    classDef dec fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#0f172a
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class G,TF,TC,SK,OPS,CU dec
    class NT,NTG,CH,BW bad
    class DONE,DONE2,DONE3 good
```

Drawn by Claude from the repository code, December 2026, for the team to check before the release. Sources: docs/flowcharts/\*.md.