"""Physical-unit trajectories for the v2 sampler."""
import numpy as np
from worlds import pose, rotation


def unit(v):
    return v / np.linalg.norm(v)


def look_at(forward):
    forward = unit(forward)
    right = unit(np.cross(forward, [0., 0., 1.]))
    return np.column_stack((right, np.cross(right, forward), -forward))


def extend_scene(s, a):
    rng = np.random.default_rng(np.random.SeedSequence([s["seed"], 28672]))
    R = np.array(s["camera_R0"])
    C = np.array(s["camera_C0"])
    # Preserve the original isotropic speed distribution expressed in m/s.
    V = 90 * np.array(s["translation_per_frame"])
    omega = 90 * np.array(s["rotation_per_frame"])
    if a.camera_mode == "locomotion":
        yaw = unit(np.array([R[0, 0], R[1, 0], 0.]))
        R = look_at(np.cross([0., 0., 1.], yaw)) @ rotation([np.deg2rad(a.gaze_pitch), 0, 0])
        u = rng.uniform(np.finfo(float).eps, 1)
        k = a.kappa
        cosine = 2*u-1 if k == 0 else 1 + np.log1p((1-u)*np.expm1(-2*k))/k
        phi = rng.uniform(0, 2*np.pi)
        radial = np.sqrt(max(0, 1-cosine**2))
        V = R @ [radial*np.cos(phi), radial*np.sin(phi), -cosine]
        V *= np.exp(rng.uniform(*np.log(a.walk_speed)))
    if a.camera_mode == "fixation":
        # In the original view, select a ray on the downward vertical meridian.
        floor_half = np.array(s["boxes"][0]["size"][:2])/2
        for retry in range(21):
            ecc = rng.uniform(*a.fixation_eccentricity)
            ray = R @ [0, -np.sin(np.deg2rad(ecc)), -np.cos(np.deg2rad(ecc))]
            distance = -C[2]/ray[2] if ray[2] < 0 else -1
            if distance >= a.fixation_min_distance and np.all(np.abs((C+distance*ray)[:2]) < floor_half-1e-4):
                break
        s["fixation_ray_retries"] = retry
        if distance < a.fixation_min_distance:
            raise ValueError("Invalid world/camera: fixation distance")
        point = C + distance*ray
        s.update(fixation_point=point.tolist(), fixation_distance_m=distance,
                 fixation_initial_eccentricity_deg=ecc)
        R = look_at(point-C)
    speed = np.exp(rng.uniform(np.log(.1), np.log(5.)))
    target_v = speed * unit(np.array(s["object_translation_per_frame"]))
    spin = rng.choice([-1, 1])*np.exp(rng.uniform(np.log(10.),np.log(180.)))
    if a.target_spin_deg_s is not None:
        spin = a.target_spin_deg_s
    s.update(fps=a.fps, camera_mode=a.camera_mode, flow_steps=a.flow_steps,
             camera_R0=R.tolist(), camera_velocity_m_s=V.tolist(),
             translation_per_frame=(V/a.fps).tolist(), rotation_per_frame=(omega/a.fps).tolist(),
             target_speed_m_s=speed, target_camera_speed_ratio=speed/np.linalg.norm(V),
             object_translation_per_frame=(target_v/a.fps).tolist(),
             instance_mapping={"-1":"room/floor","0":"target", **{str(i+1):f"diverse_objects[{i}]" for i in range(len(s["diverse_objects"]))}})
    poses, headings = [], []
    for t in range(s["frames"]):
        Rt, Ct = pose(s,t)
        if a.camera_mode == "fixation":
            Rt = look_at(point-Ct)
        d = Rt.T @ unit(V)
        headings.append(dict(unit=d.tolist(), az_deg=float(np.rad2deg(np.arctan2(-d[2],d[0]))%360),
                             el_deg=float(np.rad2deg(np.arcsin(np.clip(d[1],-1,1))))))
        poses.append(dict(R=Rt.tolist(), C=Ct.tolist()))
    s.update(camera_poses=poses, headings=headings, heading_unit_frame0=headings[0]["unit"], heading_az_deg=headings[0]["az_deg"],
             heading_el_deg=headings[0]["el_deg"], camera_speed_m_s=np.linalg.norm(V))
    s["camera_angular_speed_deg_s"] = [float(np.rad2deg(np.arccos(np.clip(
        (np.trace(np.array(p["R"]).T @ q["R"])-1)/2,-1,1)))*a.fps) for p,q in zip(poses,poses[1:])]
    return float(spin)
