#!/usr/bin/env python3
"""
AI use statement:
This file was written by Claude (Anthropic; Claude Opus 5.5 via claude.ai), November 2026, at the request of the
project's author, who specified the hardware: a pneumatic gripper wired to the 8-pin end-effector (EE) connector
of the FANUC CRX arm, driven by TWO robot outputs (one solenoid coil to close, one to open, i.e. a double-solenoid
valve), with NO sensor feedback. The author also asked for the gripper to be part of the automatic pick sequence
and to have Open/Close buttons in the web UI (those parts live in Gungnir_Client_ROS2.py).
Claude designed the node around the services that FANUC's own driver already offers
(/fanuc_gpio_controller/set_bool_io, see fanuc_driver/fanuc_controllers/src/fanuc_gpio_controller.cpp) and the
existing sim_gripper_stub.py, which offers the same service in mode:=sim and mode:=mock.
Tested: ROS 2 could not be installed where Claude worked, so Claude tested with stand-in modules instead of rclpy:
the GripperSequencer class (output order, interlock when a write fails, pulse mode, refused settings) and the
node's service callbacks, IO requests, state messages, refused writes, missing IO service and IO timeout, plus the
command-line parsing. It has NOT been run with real ROS 2 (so the multi-threaded executor / callback-group set-up
is untested), a FANUC controller or the real gripper.
Reviewed and tested by: not yet reviewed or tested by the author.

----------------------------------------------------------------------------------------------------------------
WHAT THIS PROGRAM DOES
----------------------------------------------------------------------------------------------------------------
Opens and closes the pneumatic gripper on the CRX's end-effector connector by switching two robot outputs (RO).

    RO[close_output] ON  + RO[open_output] OFF  -> the valve pushes air to the CLOSE side -> jaws close
    RO[open_output]  ON  + RO[close_output] OFF -> the valve pushes air to the OPEN side  -> jaws open

Wiring (8-pin M12 end-effector connector, from FANUC's connector drawing; see "Gripper setup" in README.md):
    pin 7 (blue)  = digital output 1 -> CLOSE coil  (normally RO[1], the default close_output)
    pin 6 (pink)  = digital output 2 -> OPEN coil   (normally RO[2], the default open_output)
    pin 8 (red)   = ground 1, pin 5 (grey) = power 1 (24 V / 12 V / off): coil return or coil supply, depending on
                    whether the outputs supply +24 V or switch to ground (see the CRX manual)
    pins 3 / 4    = digital inputs 2 / 1, free for future open/closed sensors (this node does not read them)
Pins 6 and 7 can also be configured as ground / power / unused on the controller; they must be set to digital output.

It never switches both outputs ON at the same time (a double-solenoid valve with both coils energised does not
have a defined position). For every command it FIRST switches the opposite output OFF and only then switches the
requested output ON. If switching the opposite output OFF fails, it stops there and reports a fault.

There are no sensors, so the node cannot know whether the jaws actually moved or whether a part was gripped. It
waits `actuation_time` seconds after switching (time for the air to move the jaws) and then reports the
COMMANDED state ("open" / "closed").

The program runs in one of two ways:

  1. As the gripper NODE (started by gungnir.launch.py in every mode):
         ros2 run gungnir gripper_node.py
     It offers two services (std_srvs/srv/Trigger, so they need no custom message types):
         /gungnir_gripper/open      open the jaws
         /gungnir_gripper/close     close the jaws
     and publishes the gripper state as text on /gungnir_gripper/state (std_msgs/msg/String; one of
     unknown, opening, open, closing, closed, fault). The state topic is "latched" (transient local), so a
     subscriber that starts later still receives the latest state.
     Try it by hand:
         ros2 service call /gungnir_gripper/close std_srvs/srv/Trigger
         ros2 topic echo /gungnir_gripper/state

  2. As a one-shot COMMAND (used by Gungnir_Client_ROS2.py for the pick sequence and the UI buttons):
         ros2 run gungnir gripper_node.py open      (or: python3 gripper_node.py open)
         ros2 run gungnir gripper_node.py close
     It calls the node's service, prints the answer and exits with code 0 (success) or 1 (anything else),
     the same convention as Cartesian_Path_Planner.py.

Where the outputs go:
  * mode:=real : FANUC's fanuc_gpio_controller writes the outputs on the robot controller through RMI.
  * mode:=sim / mode:=mock : sim_gripper_stub.py answers the same service and only logs the request.
  This node does not know or care which one is answering: the service name and type are identical.

ROS parameters of the node (gungnir.launch.py sets them from launch arguments with the same meaning):
  io_type          "RO"   type of output the valve is wired to ("RO" = robot output on the EE connector;
                          "DO" if the valve is wired to a digital output instead)
  close_output     1      index of the output that drives the CLOSE coil, e.g. 1 = RO[1]
  open_output      2      index of the output that drives the OPEN coil,  e.g. 2 = RO[2]
  actuation_time   1.0    seconds to wait after switching before reporting the new state
  pulse            False  False: keep the output ON (maintained). True: switch it OFF again after
                          actuation_time (for valves that should only get a pulse; a double-solenoid valve
                          stays where it is when both coils are off)
  io_service_ns    "/fanuc_gpio_controller"   where the set_bool_io service lives
  io_timeout       3.0    seconds to wait for each answer from the IO service
"""

import argparse  # reads the command line of the one-shot command mode (open / close)
import sys  # sys.argv (the command line) and sys.exit (the process exit code)
import threading  # Event (wait for an IO answer) and Lock (one gripper command at a time)
import time  # time.sleep for the actuation time, time.monotonic for timeouts

import rclpy  # the ROS 2 Python client library
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup  # see GripperNode
from rclpy.executors import MultiThreadedExecutor  # lets a service callback wait for another service's answer
from rclpy.node import Node  # base class of every ROS 2 node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # "latched" state topic
from rclpy.utilities import remove_ros_args  # strips ROS-specific arguments (--ros-args ...) from argv

from fanuc_msgs.msg import IOType  # FANUC's IO type names ("RO", "DO", ...)
from fanuc_msgs.srv import SetBoolIO  # FANUC's "set one boolean IO" service (index + value -> result code)
from std_msgs.msg import String  # the state topic carries plain text
from std_srvs.srv import Trigger  # empty request; response = success (bool) + message (text)

# Name of the gripper node. Its services and topic are therefore /gungnir_gripper/open, /close and /state.
NODE_NAME = "gungnir_gripper"
# The two commands this program understands, used by the services and by the one-shot command mode.
COMMANDS = ("open", "close")
# The IO types FANUC's set_bool_io accepts for writing (fanuc_msgs/srv/SetBoolIO.srv lists DO, RO and F).
# F (flags) are internal to the controller and cannot drive a valve, so only RO and DO are allowed here.
ALLOWED_IO_TYPES = ("RO", "DO")
# Possible values on the state topic.
STATE_UNKNOWN, STATE_FAULT = "unknown", "fault"
# What the state topic says WHILE a command runs, and AFTER it has finished, for each command.
STATE_MOVING = {"open": "opening", "close": "closing"}
STATE_DONE = {"open": "open", "close": "closed"}


# ================================================================================================================
# The switching logic, without ROS (so it can be tested on its own with a stand-in IO function)
# ================================================================================================================
class GripperSequencer:
    """Decides which output to switch, in which order, and how long to wait.

    It does not talk to ROS itself: it is given a function set_io(index, value) -> (ok, message) that writes one
    output, and a function sleep(seconds). The ROS node below passes functions that call FANUC's service.
    """

    def __init__(self, set_io, close_output, open_output, actuation_time, pulse, io_name="RO",
                 sleep=time.sleep, log=print):
        """
        set_io:         function (index, value) -> (ok, message) that writes one output.
        close_output:   index of the output that drives the CLOSE coil.
        open_output:    index of the output that drives the OPEN coil.
        actuation_time: seconds to wait after switching (no sensors: time for the jaws to move).
        pulse:          True = switch the output OFF again after actuation_time.
        io_name:        "RO" or "DO", only used in messages, e.g. "RO[1]".
        sleep:          function used to wait (time.sleep; tests pass a stand-in that does not really wait).
        log:            function used for progress messages.
        """
        # Refuse settings that would make the interlock meaningless or point at an invalid output.
        if close_output < 1 or open_output < 1:
            raise ValueError("close_output and open_output must be output numbers 1 or higher")
        if close_output == open_output:
            raise ValueError("close_output and open_output must be two DIFFERENT outputs")
        if actuation_time < 0.0:
            raise ValueError("actuation_time cannot be negative")
        self.set_io = set_io
        # Which output turns ON for each command; the OTHER one is always switched OFF first.
        self.on_output = {"close": close_output, "open": open_output}
        self.off_output = {"close": open_output, "open": close_output}
        self.actuation_time = actuation_time
        self.pulse = pulse
        self.io_name = io_name
        self.sleep = sleep
        self.log = log

    def name(self, index):
        """Text such as 'RO[1]' for messages."""
        return f"{self.io_name}[{index}]"

    def run(self, command):
        """Carry out "open" or "close". Returns (ok, message). Never leaves both outputs ON."""
        if command not in COMMANDS:
            return False, f"Unknown gripper command '{command}' (use one of: {', '.join(COMMANDS)})"
        on_index, off_index = self.on_output[command], self.off_output[command]

        # Step 1: switch the OPPOSITE coil OFF. If this fails we do NOT switch the requested coil ON, because the
        # opposite one might still be ON and the valve would get both signals at once.
        ok, message = self.set_io(off_index, False)
        if not ok:
            return False, f"Could not switch {self.name(off_index)} OFF ({message}); gripper NOT switched"

        # Step 2: switch the requested coil ON. The valve now sends air to the requested side.
        ok, message = self.set_io(on_index, True)
        if not ok:
            # The output may or may not have changed. Try to switch it OFF so both coils are certainly off:
            # a double-solenoid valve with no coil energised simply stays where it was.
            self.set_io(on_index, False)
            return False, f"Could not switch {self.name(on_index)} ON ({message}); gripper may not have moved"
        self.log(f"{command}: {self.name(off_index)}=OFF, {self.name(on_index)}=ON; waiting {self.actuation_time:.2f} s")

        # Step 3: no sensors, so give the air time to move the jaws before saying "done".
        self.sleep(self.actuation_time)

        # Step 4 (pulse mode only): switch the coil OFF again; the valve keeps its position.
        if self.pulse:
            ok, message = self.set_io(on_index, False)
            if not ok:
                return False, (f"Gripper switched to '{command}', but {self.name(on_index)} could not be switched "
                               f"OFF again after the pulse ({message})")
        return True, f"Gripper {STATE_DONE[command]} (commanded; there are no sensors to confirm it)"


# ================================================================================================================
# The ROS 2 node
# ================================================================================================================
class GripperNode(Node):
    """Offers /gungnir_gripper/open and /close and publishes /gungnir_gripper/state.

    Why the callback groups and the multi-threaded executor: the open/close service callbacks themselves call
    ANOTHER service (set_bool_io) and wait for its answer. With the default single-threaded executor that answer
    could never be processed while the callback waits (the program would hang). So:
      * the open/close services share one MutuallyExclusiveCallbackGroup: only one gripper command runs at a time,
        a second request waits until the first has finished (they can never interleave their output writes);
      * the set_bool_io client is in a separate ReentrantCallbackGroup, so another executor thread can deliver
        its answer while the command callback waits.
    """

    def __init__(self):
        super().__init__(NODE_NAME)

        # ---- parameters (defaults match the wiring described at the top of this file) ----
        self.declare_parameter("io_type", "RO")
        self.declare_parameter("close_output", 1)
        self.declare_parameter("open_output", 2)
        self.declare_parameter("actuation_time", 1.0)
        self.declare_parameter("pulse", False)
        self.declare_parameter("io_service_ns", "/fanuc_gpio_controller")
        self.declare_parameter("io_timeout", 3.0)
        param = lambda name: self.get_parameter(name).value  # noqa: E731  (short helper)

        # Accept "ro" as well as "RO".
        self.io_type = str(param("io_type")).upper()
        if self.io_type not in ALLOWED_IO_TYPES:
            raise ValueError(f"io_type must be one of {ALLOWED_IO_TYPES}, not '{self.io_type}'")
        self.io_timeout = float(param("io_timeout"))

        # The switching logic. It raises ValueError for impossible settings (same output twice, ...), which stops
        # the node at start-up with a clear message instead of misbehaving later.
        self.sequencer = GripperSequencer(
            set_io=self.set_io,
            close_output=int(param("close_output")),
            open_output=int(param("open_output")),
            actuation_time=float(param("actuation_time")),
            pulse=bool(param("pulse")),
            io_name=self.io_type,
            log=lambda text: self.get_logger().info(text))

        # ---- connection to the IO service (FANUC's gpio controller in mode:=real, the stub in sim/mock) ----
        io_ns = str(param("io_service_ns")).rstrip("/")
        self.io_service_name = f"{io_ns}/set_bool_io"
        self.io_client = self.create_client(SetBoolIO, self.io_service_name,
                                            callback_group=ReentrantCallbackGroup())

        # ---- state topic: reliable + transient local = late subscribers still get the last state ----
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, "~/state", latched)
        # Nothing has been switched yet, so the real jaw position is unknown. The node deliberately does NOT move
        # the gripper at start-up: a launch must never make the jaws snap open or shut on its own.
        self.publish_state(STATE_UNKNOWN)

        # ---- the two services, sharing one mutually exclusive group (one command at a time) ----
        commands_group = MutuallyExclusiveCallbackGroup()
        for command in COMMANDS:
            # The default argument (cmd=command) freezes the loop value for each callback.
            self.create_service(Trigger, f"~/{command}",
                                lambda request, response, cmd=command: self.on_command(cmd, response),
                                callback_group=commands_group)

        s = self.sequencer
        self.get_logger().info(
            f"Gripper ready: close={s.name(s.on_output['close'])}, open={s.name(s.on_output['open'])}, "
            f"actuation_time={s.actuation_time:.2f} s, pulse={s.pulse}, IO service {self.io_service_name}")

    def publish_state(self, state):
        """Send the gripper state as text on ~/state."""
        self.state_pub.publish(String(data=state))

    def set_io(self, index, value):
        """Write one output through the IO service. Returns (ok, message). Called by GripperSequencer."""
        # Is anything answering? Missing in mode:=real when the fanuc_gpio_controller spawner failed, and in sim
        # when sim_gripper_stub.py is not running.
        if not self.io_client.wait_for_service(timeout_sec=self.io_timeout):
            return False, (f"IO service {self.io_service_name} is not available (is fanuc_gpio_controller running "
                           "in mode:=real, or sim_gripper_stub.py in sim/mock?)")
        # Build the request: which kind of output, which number, ON or OFF.
        request = SetBoolIO.Request()
        request.io_type = IOType(type=self.io_type)
        request.index = int(index)
        request.value = bool(value)
        # Send it without blocking, then wait (at most io_timeout) for the answer. The answer is delivered by
        # another executor thread, which sets `done`.
        done = threading.Event()
        future = self.io_client.call_async(request)
        future.add_done_callback(lambda _future: done.set())
        if not done.wait(self.io_timeout):
            # Give up on this request: forget it, so a late answer is ignored. (remove_pending_request is missing in
            # some older rclpy releases; then the late answer is simply never looked at.)
            if hasattr(self.io_client, "remove_pending_request"):
                self.io_client.remove_pending_request(future)
            return False, f"no answer from {self.io_service_name} within {self.io_timeout:.1f} s"
        response = future.result()
        if response is None:
            return False, f"{self.io_service_name} returned no response"
        # FANUC's driver puts the controller's RMI error id in `result`: 0 means the write was accepted.
        if response.result != 0:
            return False, f"controller refused the write, error id {response.result}"
        return True, "ok"

    def on_command(self, command, response):
        """Service callback for ~/open and ~/close."""
        self.get_logger().info(f"Request: {command}")
        self.publish_state(STATE_MOVING[command])
        try:
            ok, message = self.sequencer.run(command)
        except Exception as exc:  # noqa: BLE001  (report anything unexpected to the caller instead of crashing)
            ok, message = False, f"{type(exc).__name__}: {exc}"
        # After a failure the real position is not known: say "fault" until the next successful command.
        self.publish_state(STATE_DONE[command] if ok else STATE_FAULT)
        (self.get_logger().info if ok else self.get_logger().error)(message)
        response.success, response.message = ok, message
        return response


def run_node():
    """Run the gripper node until Ctrl-C."""
    rclpy.init(args=sys.argv)
    node = None
    try:
        node = GripperNode()
        # 4 threads: enough for a waiting command callback plus the IO answers and the state publisher.
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    except ValueError as exc:
        # Impossible parameter values (see GripperSequencer / io_type): explain and exit with an error code.
        print(f"[gungnir_gripper] Invalid settings: {exc}", file=sys.stderr)
        sys.exit(2)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


# ================================================================================================================
# One-shot command mode:  gripper_node.py open | close
# ================================================================================================================
def run_command(command, gripper_ns, timeout):
    """Call /<gripper_ns>/<command> once, print the answer and return the exit code (0 = success)."""
    rclpy.init(args=sys.argv)
    # A unique name per call, so two commands started close together never clash.
    node = rclpy.create_node(f"gungnir_gripper_cmd_{int(time.time() * 1000) % 100000}")
    try:
        service = f"{gripper_ns.rstrip('/')}/{command}"
        client = node.create_client(Trigger, service)
        # The gripper node is started by gungnir.launch.py; if it is missing, say so instead of hanging.
        if not client.wait_for_service(timeout_sec=min(5.0, timeout)):
            print(f"Gripper service {service} not available. Is gripper_node.py running "
                  "(started by gungnir.launch.py)?", flush=True)
            return 1
        print(f"Gripper: {command}...", flush=True)
        future = client.call_async(Trigger.Request())
        # A single-threaded spin is fine here: this little node only waits for one answer.
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
        if not future.done() or future.result() is None:
            print(f"Gripper: no answer within {timeout:.0f} s", flush=True)
            return 1
        result = future.result()
        print(f"Gripper: {result.message}", flush=True)
        return 0 if result.success else 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    """No command: run the node. "open" / "close": send that command once and exit 0 (success) or 1."""
    parser = argparse.ArgumentParser(description="Pneumatic gripper on the CRX end-effector connector.")
    parser.add_argument("command", nargs="?", choices=COMMANDS,
                        help="send this command to the running gripper node and exit (omit to run the node)")
    parser.add_argument("--gripper-ns", default=f"/{NODE_NAME}",
                        help="where the gripper node's services are (default /gungnir_gripper)")
    parser.add_argument("--timeout", type=float, default=15.0,
                        help="command mode: seconds to wait for the gripper's answer")
    # remove_ros_args drops "--ros-args -p ..." (added by ros2 launch / ros2 run); [1:] drops the program name.
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    if args.command is None:
        run_node()
    else:
        sys.exit(run_command(args.command, args.gripper_ns, args.timeout))


if __name__ == "__main__":
    main()
