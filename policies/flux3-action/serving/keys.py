"""Native observation fields and the Positronic client contract."""

JOINT_POSITION = 'observation/joint_position'
GRIPPER_POSITION = 'observation/gripper_position'
WRIST = 'observation/wrist_image_left'
EXTERIOR = 'observation/exterior_image_1_left'
EXTERIOR_2 = 'observation/exterior_image_2_left'
CAMERAS = (WRIST, EXTERIOR, EXTERIOR_2)
PROMPT = 'prompt'
ACTION = 'action'
VIEW_SIZE = (640, 360)

JOINTS = 'robot_state.q'
GRIP = 'grip'
TASK = 'task'
WRIST_IMAGE = 'image.wrist'
EXTERIOR_IMAGE = 'image.exterior'
EXTERIOR_IMAGE_2 = 'image.exterior_2'
PLAN = 'plan'
CALL_TIMINGS = 'call_timings'
ELAPSED_SEC = 'elapsed_sec'
ACTION_FPS = 'action_fps'
TYPE = 'type'
CHECKPOINT_ID = 'checkpoint_id'
AUTH_TOKEN_ENV = 'AUTH_TOKEN'
MODEL_SOURCE_ENV = 'FLUX_POLICY_REPO'
MODEL_REVISION_ENV = 'FLUX_POLICY_REVISION'
MODEL_SUBFOLDER_ENV = 'FLUX_POLICY_SUBFOLDER'
TEXT_ENCODER_MODE_ENV = 'FLUX_TEXT_ENCODER_MODE'
TEXT_FIXED_LENGTH_ENV = 'FLUX_TEXT_FIXED_LENGTH'
WARMUP_CALLS_ENV = 'FLUX_WARMUP_CALLS'
SWAP_SHOULDERS_ENV = 'FLUX_SWAP_SHOULDERS'
AUTO_CAMERA_ORDER_ENV = 'FLUX_AUTO_CAMERA_ORDER'
EARLY_SPLICE_ENV = 'FLUX_EARLY_SPLICE'
EARLY_SPLICE_MAX_SEC_ENV = 'FLUX_EARLY_SPLICE_MAX_SEC'
SPLICE_SMOOTHER_ENV = 'FLUX_SPLICE_SMOOTHER'
SPLICE_BLEND_STEPS_ENV = 'FLUX_SPLICE_BLEND_STEPS'


class RTC:
    """Remaining-plan fields and Flux3's session settings."""

    FIELD = 'rtc'
    ACTION_PREFIX = 'action_prefix'
    PREFIX_ACTIONS = 'actions'
    CHUNK_OFFSET_SEC = 'chunk_offset_sec'
    OBSERVATION_OFFSET_SEC = 'observation_offset_sec'
    CALL_AFTER_SEC = 'call_after_sec'
    MAX_DELAY_SEC = 'max_delay_sec'
