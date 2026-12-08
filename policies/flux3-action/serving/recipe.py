"""FLUX 3 Action's DROID codecs and scheduling, described for the client."""

from positronic_model_server.spec import component, parallel, sequence

from . import keys

# Matches Positronic's DROID_IMPEDANCE control mode verbatim.
DROID_CONTROL_MODE = {
    'type': 'impedance',
    'kq': [40.0, 30.0, 50.0, 25.0, 35.0, 25.0, 10.0],
    'kqd': [4.0, 6.0, 5.0, 5.0, 3.0, 2.0, 1.0],
    'kx': [400.0, 400.0, 400.0, 15.0, 15.0, 15.0],
    'kxd': [37.0, 37.0, 37.0, 2.0, 2.0, 2.0],
    'frame': [0.0, 0.0, -0.155, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
}


def droid_cameras(*, three_cameras: bool = False, swap_shoulders: bool = False) -> dict[str, str]:
    ext1 = keys.EXTERIOR_IMAGE_2 if swap_shoulders else keys.EXTERIOR_IMAGE
    ext2 = keys.EXTERIOR_IMAGE if swap_shoulders else keys.EXTERIOR_IMAGE_2
    return {
        keys.WRIST: keys.WRIST_IMAGE,
        keys.EXTERIOR: ext1,
        keys.EXTERIOR_2: ext2 if three_cameras else ext1,
    }


def inference(image_mappings: dict[str, str], *, rtc: bool = False, include_plan_prefix: bool = False) -> dict:
    want_prefix = rtc or include_plan_prefix
    action_args = {'commands_path': [keys.RTC.ACTION_PREFIX, keys.RTC.PREFIX_ACTIONS]} if want_prefix else {}
    context = [component('select_observation_fields', mapping={keys.CALL_TIMINGS: keys.CALL_TIMINGS})] if want_prefix else []
    encoded = parallel(
        component(
            'state_observation', state={keys.JOINT_POSITION: {keys.JOINTS: 7}, keys.GRIPPER_POSITION: {keys.GRIP: 1}}
        ),
        sequence(
            component('select_observation_fields', mapping={**image_mappings, keys.PROMPT: keys.TASK}),
            component(
                'transform_images',
                width=keys.VIEW_SIZE[0],
                height=keys.VIEW_SIZE[1],
                mode='pad',
                paths=[[name] for name in keys.CAMERAS],
            ),
        ),
        sequence(
            component('set_control_mode', mode=DROID_CONTROL_MODE),
            component('absolute_joints_action', tgt_joints_key=keys.JOINTS, tgt_grip_key=keys.GRIP, **action_args),
        ),
        *context,
    )
    if not want_prefix:
        return sequence(encoded, component('split_action_chunk'))
    return sequence(
        encoded,
        component('split_action_chunk'),
        component(
            'pack_fields',
            encode_layout={
                **{name: [name] for name in (*keys.CAMERAS, keys.JOINT_POSITION, keys.GRIPPER_POSITION, keys.PROMPT)},
                keys.RTC.FIELD: {
                    keys.RTC.ACTION_PREFIX: [keys.RTC.ACTION_PREFIX],
                    keys.CALL_TIMINGS: [keys.CALL_TIMINGS],
                },
            },
        ),
    )


def client_stack(
    *,
    fps: float,
    horizon_sec: float | None,
    image_mappings: dict[str, str],
    compress_images: bool,
    jpeg_quality: int,
    rtc: dict[str, float] | None,
    early_splice: bool = False,
    early_splice_max_sec: float = 1.2,
    plan_prefix_for_smoother: bool = False,
) -> dict:
    player: dict = {'replan_on_error': True}
    request = {'reference': 'before_end'}
    merge = {'start': 'after_previous', 'horizon_sec': horizon_sec}
    latency_estimate: float | dict = 0.0
    if rtc is not None:
        player = {'plan_key': keys.PLAN, 'record_stats': False}
        request = {'reference': 'after_start', 'seconds': rtc[keys.RTC.CALL_AFTER_SEC]}
        merge = {'start': 'observation'}
    elif early_splice:
        # rc4: merge='observation' (zero after_previous delay) + optional plan_key prefix
        # so SpliceSmoother knows the exact executing client trajectory and client-measured
        # call timings without native RTC.
        if plan_prefix_for_smoother:
            player = {'replan_on_error': True, 'plan_key': keys.PLAN}
        request = {'reference': 'before_end'}
        merge = {'start': 'observation', 'horizon_sec': horizon_sec}
        latency_estimate = {'statistic': 'max', 'last': 5, 'max_sec': float(early_splice_max_sec)}
    parts = [
        component('trajectory_player', **player),
        component('inference_schedule', fps=fps, request_timing=request, merge=merge, latency_estimate=latency_estimate),
        inference(image_mappings, rtc=rtc is not None, include_plan_prefix=plan_prefix_for_smoother and early_splice),
        component('metadata', values={keys.ACTION_FPS: fps}),
    ]
    if compress_images:
        parts.append(component('encode_images', quality=jpeg_quality))
    return sequence(*parts)
