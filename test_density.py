import cv2

from datetime import datetime

from src.detection import VehicleDetector
from src.density import TrafficDensity
from src.traffic_env import TrafficEnvironment
from src.rl_agent import QLearningAgent


# ============================================================
# TRAFFICSENSE AI
# YOLO + TRAFFIC DENSITY + Q-LEARNING
# ============================================================

print("========================================")
print("          TrafficSense AI")
print(" YOLO + TRAFFIC DENSITY + Q-LEARNING")
print("========================================")


# ============================================================

# VIDEO
# ============================================================

VIDEO_PATH = "data/videos/traffic.mp4"


# ============================================================
# DISPLAY SETTINGS
# ============================================================

DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

FONT_SCALE = 0.65
FONT_THICKNESS = 2

TITLE_SCALE = 0.85
TITLE_THICKNESS = 2


# ============================================================
# OPEN VIDEO
# ============================================================

print("\nOpening video...")

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():

    print("ERROR: Could not open video!")
    print("Check:")
    print(VIDEO_PATH)

    exit()


# ============================================================
# VIDEO INFORMATION
# ============================================================

frame_width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

frame_height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

fps = cap.get(
    cv2.CAP_PROP_FPS
)

if fps <= 0:
    display_fps = 30.0
else:
    display_fps = fps


print("\nVideo opened successfully!")

print(
    f"Original Size : {frame_width} x {frame_height}"
)

print(
    f"FPS           : {display_fps:.2f}"
)

print(
    f"Display Size  : {DISPLAY_WIDTH} x {DISPLAY_HEIGHT}"
)


# ============================================================
# YOLO DETECTOR
# ============================================================

print("\nLoading YOLO...")

detector = VehicleDetector()

print("YOLO loaded successfully!")


# ============================================================
# TRAFFIC DENSITY
# ============================================================

print("Creating Traffic Density system...")

density = TrafficDensity(
    frame_width,
    frame_height
)

print("Traffic Density created successfully!")


# ============================================================
# TRAFFIC ENVIRONMENT
# ============================================================

print("Creating Traffic Environment...")

env = TrafficEnvironment()

print("Traffic Environment created successfully!")


# ============================================================
# Q-LEARNING AGENT
# ============================================================

print("Creating Q-Learning Agent...")

agent = QLearningAgent(
    num_actions=4
)

print("Q-Learning Agent created successfully!")


# ============================================================
# LOAD Q-TABLE
# ============================================================

print("\nLoading trained Q-table...")

try:

    agent.load("q_table.pkl")

    print("Q-table loaded successfully!")

except FileNotFoundError:

    print("ERROR: q_table.pkl not found!")

    print(
        "Make sure q_table.pkl is in the project folder."
    )

    cap.release()

    exit()


# ============================================================
# DEPLOYMENT MODE
# ============================================================

agent.epsilon = 0

print(
    "RL Deployment Mode enabled."
)

print(
    "Exploration epsilon = 0"
)


# ============================================================
# WINDOW
# ============================================================

window_name = (
    "TrafficSense AI - Adaptive Traffic Signal"
)

cv2.namedWindow(
    window_name,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    window_name,
    DISPLAY_WIDTH,
    DISPLAY_HEIGHT
)


# ============================================================
# DASHBOARD PANEL
# ============================================================

PANEL_WIDTH = 540
PANEL_HEIGHT = 245

panel_x1 = (
    DISPLAY_WIDTH - PANEL_WIDTH - 18
)

panel_y1 = 18


panel_dragging = False

drag_offset_x = 0
drag_offset_y = 0


# ============================================================
# MOUSE FUNCTION
# ============================================================

def handle_mouse(event, x, y, flags, param):

    global panel_dragging
    global drag_offset_x
    global drag_offset_y
    global panel_x1
    global panel_y1


    if (
        event == cv2.EVENT_LBUTTONDOWN
        and panel_x1 <= x <= panel_x1 + PANEL_WIDTH
        and panel_y1 <= y <= panel_y1 + 42
    ):

        panel_dragging = True

        drag_offset_x = (
            x - panel_x1
        )

        drag_offset_y = (
            y - panel_y1
        )


    elif (
        event == cv2.EVENT_MOUSEMOVE
        and panel_dragging
    ):

        panel_x1 = max(
            0,
            min(
                DISPLAY_WIDTH - PANEL_WIDTH,
                x - drag_offset_x
            )
        )

        panel_y1 = max(
            0,
            min(
                DISPLAY_HEIGHT - PANEL_HEIGHT,
                y - drag_offset_y
            )
        )


    elif event == cv2.EVENT_LBUTTONUP:

        panel_dragging = False


cv2.setMouseCallback(
    window_name,
    handle_mouse
)


# ============================================================
# DENSITY COLOR
# ============================================================

def density_color(level):

    if level == "LOW":

        return (80, 200, 80)

    elif level == "MEDIUM":

        return (0, 210, 255)

    else:

        return (50, 80, 255)


# ============================================================
# DRAW DENSITY CARD
# ============================================================

def draw_density_card(
    image,
    x,
    y,
    lane,
    count,
    level
):

    accent = density_color(level)


    # Card background

    cv2.rectangle(
        image,
        (x, y),
        (x + 120, y + 52),
        (31, 37, 48),
        -1
    )


    # Card border

    cv2.rectangle(
        image,
        (x, y),
        (x + 120, y + 52),
        accent,
        1
    )


    # Direction

    cv2.putText(
        image,
        lane.upper(),
        (x + 9, y + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (185, 195, 210),
        1,
        cv2.LINE_AA
    )


    # Count

    cv2.putText(
        image,
        str(count),
        (x + 9, y + 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (245, 245, 245),
        2,
        cv2.LINE_AA
    )


    # Density level

    cv2.putText(
        image,
        level,
        (x + 42, y + 41),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        accent,
        1,
        cv2.LINE_AA
    )


# ============================================================
# DRAW SIGNAL CARD
# ============================================================

def draw_signal_card(
    image,
    x,
    y,
    lane,
    is_active
):

    width = (
        170
        if is_active
        else 102
    )

    height = 64


    if is_active:

        border = (
            80,
            235,
            110
        )

        background = (
            27,
            76,
            44
        )

        signal_color = (
            80,
            235,
            110
        )

    else:

        border = (
            95,
            110,
            135
        )

        background = (
            35,
            41,
            52
        )

        signal_color = (
            55,
            65,
            85
        )


    # Card

    cv2.rectangle(
        image,
        (x, y),
        (x + width, y + height),
        background,
        -1
    )


    # Border

    cv2.rectangle(
        image,
        (x, y),
        (x + width, y + height),
        border,
        2 if is_active else 1
    )


    # Direction

    cv2.putText(
        image,
        lane.upper(),
        (x + 10, y + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (240, 245, 250),
        1,
        cv2.LINE_AA
    )


    # Status

    cv2.putText(
        image,
        "GREEN"
        if is_active
        else "WAIT",
        (x + 10, y + 49),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        border,
        1,
        cv2.LINE_AA
    )


    # Signal light

    cv2.circle(
        image,
        (
            x + width - 20,
            y + 31
        ),
        12 if is_active else 9,
        signal_color,
        -1
    )


    return width


# ============================================================
# DRAW DASHBOARD
# ============================================================

def draw_dashboard(
    video,
    lane_counts,
    direction,
    reward,
    frame_number,
    display_fps=30.0
):

    # Resize video

    display = cv2.resize(
        video,
        (
            DISPLAY_WIDTH,
            DISPLAY_HEIGHT
        ),
        interpolation=cv2.INTER_AREA
    )


    panel_x = panel_x1
    panel_y = panel_y1


    # ========================================================
    # MAIN PANEL
    # ========================================================

    cv2.rectangle(
        display,
        (panel_x, panel_y),
        (
            panel_x + PANEL_WIDTH,
            panel_y + PANEL_HEIGHT
        ),
        (18, 22, 30),
        -1
    )


    cv2.rectangle(
        display,
        (panel_x, panel_y),
        (
            panel_x + PANEL_WIDTH,
            panel_y + PANEL_HEIGHT
        ),
        (95, 110, 135),
        1
    )


    # ========================================================
    # HEADER
    # ========================================================

    cv2.rectangle(
        display,
        (panel_x, panel_y),
        (
            panel_x + PANEL_WIDTH,
            panel_y + 44
        ),
        (31, 37, 48),
        -1
    )


    # Live indicator

    cv2.circle(
        display,
        (
            panel_x + 19,
            panel_y + 22
        ),
        6,
        (80, 235, 110),
        -1
    )


    cv2.putText(
        display,
        "SYSTEM LIVE",
        (
            panel_x + 31,
            panel_y + 28
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (80, 235, 110),
        1,
        cv2.LINE_AA
    )


    # Title

    cv2.putText(
        display,
        "TRAFFIC STATUS",
        (
            panel_x + 162,
            panel_y + 28
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


    # Time

    timestamp = datetime.now().strftime(
        "%H:%M:%S"
    )


    cv2.putText(
        display,
        f"{display_fps:4.1f} FPS {timestamp}",
        (
            panel_x + 395,
            panel_y + 27
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (185, 195, 210),
        1,
        cv2.LINE_AA
    )


    # ========================================================
    # DENSITY CARDS
    # ========================================================

    lanes = (
        "North",
        "South",
        "East",
        "West"
    )


    for index, lane in enumerate(lanes):

        x = (
            panel_x
            + 16
            + index * 127
        )


        level = density.get_density_level(
            lane_counts.get(
                lane,
                0
            )
        )


        draw_density_card(
            display,
            x,
            panel_y + 57,
            lane,
            lane_counts.get(
                lane,
                0
            ),
            level
        )


    # ========================================================
    # ACTIVE GREEN
    # ========================================================

    cv2.rectangle(
        display,
        (
            panel_x + 16,
            panel_y + 121
        ),
        (
            panel_x + PANEL_WIDTH - 16,
            panel_y + 152
        ),
        (26, 62, 41),
        -1
    )


    cv2.putText(
        display,
        f"ACTIVE GREEN: {direction.upper()}",
        (
            panel_x + 28,
            panel_y + 143
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (80, 235, 110),
        1,
        cv2.LINE_AA
    )


    cv2.putText(
        display,
        f"REWARD: {reward:+}",
        (
            panel_x + 355,
            panel_y + 143
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (0, 210, 255),
        1,
        cv2.LINE_AA
    )


    # ========================================================
    # SIGNAL CARDS
    # ========================================================

    signal_x = (
        panel_x + 16
    )


    for lane in lanes:

        signal_width = draw_signal_card(
            display,
            signal_x,
            panel_y + 165,
            lane,
            lane == direction
        )


        signal_x += (
            signal_width + 8
        )


    # ========================================================
    # BOTTOM INFORMATION
    # ========================================================

    badge_overlay = display.copy()


    cv2.rectangle(
        badge_overlay,
        (
            18,
            DISPLAY_HEIGHT - 58
        ),
        (
            250,
            DISPLAY_HEIGHT - 20
        ),
        (14, 18, 25),
        -1
    )


    cv2.addWeighted(
        badge_overlay,
        0.78,
        display,
        0.22,
        0,
        display
    )


    cv2.putText(
        display,
        f"FRAME {frame_number:04d} | Q TO EXIT",
        (
            30,
            DISPLAY_HEIGHT - 33
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (235, 240, 245),
        1,
        cv2.LINE_AA
    )


    return display


# ============================================================
# PROCESS VIDEO
# ============================================================

frame_number = 0


print("\n========================================")
print("Starting TrafficSense AI...")
print("========================================")


while True:

    ret, frame = cap.read()


    if not ret:

        print("\nVideo finished.")

        break


    frame_number += 1


    # ========================================================
    # YOLO DETECTION
    # ========================================================

    counts, annotated_frame, boxes = (
        detector.detect_frame(frame)
    )


    # ========================================================
    # TRAFFIC DENSITY
    # ========================================================

    lane_counts = density.calculate_density(
        boxes
    )


    # ========================================================
    # DRAW REGIONS
    # ========================================================

    output = density.draw_regions(
        annotated_frame
    )


    # ========================================================
    # REINFORCEMENT LEARNING
    # ========================================================

    state = env.reset(
        lane_counts
    )


    action = agent.get_best_action(
        state
    )


    direction = env.actions[
        action
    ]


    _, reward, _ = env.step(
        action
    )


    # ========================================================
    # DASHBOARD
    # ========================================================

    display = draw_dashboard(
        output,
        lane_counts,
        direction,
        reward,
        frame_number,
        display_fps
    )


    # ========================================================
    # SHOW
    # ========================================================

    cv2.imshow(
        window_name,
        display
    )


    # ========================================================
    # PRINT COUNTS
    # ========================================================

    if frame_number % 30 == 0:

        print(
            f"Frame {frame_number} | "
            f"North={lane_counts.get('North', 0)} | "
            f"South={lane_counts.get('South', 0)} | "
            f"East={lane_counts.get('East', 0)} | "
            f"West={lane_counts.get('West', 0)} | "
            f"Green={direction} | "
            f"Reward={reward}"
        )


    # ========================================================
    # EXIT
    # ========================================================

    if (
        cv2.waitKey(1) & 0xFF
        == ord("q")
    ):

        print(
            "\nVideo stopped by user."
        )

        break


# ============================================================
# RELEASE
# ============================================================

cap.release()

cv2.destroyAllWindows()


print("\n========================================")
print("TrafficSense AI completed!")
print("Traffic density test completed!")
print("========================================")