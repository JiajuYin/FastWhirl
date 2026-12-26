"""Identified Revo3 right-hand implicit drives, in joint-space SI units.

The 2026-12-24 RevoSysID export already converts MIT commands (2.0, 0.2)
to Kp and Kd. Mechanical viscous friction is separate from controller Kd.
"""

from .revo3_spec import REVO3_JOINT_NAMES

# Joint name -> (Kp, Kd, armature, Coulomb friction, viscous friction, peak torque).
# Units          Nm/rad, Nm s/rad, kg m², Nm, Nm s/rad, Nm.
_IDENTIFIED = {
    "right_thumb_CMP_joint": (5.378006, 0.5352, 0.0032396, 0.01643, 0.005984, 1.206827),
    "right_thumb_CMR_joint": (5.378006, 0.5352, 0.0032396, 0.029026, 0.005984, 1.206827),
    "right_thumb_MCP_joint": (5.980616, 0.242528, 0.0018455, 0.030808, 0.005044, 1.276907),
    "right_thumb_PIP_joint": (4.848098, 0.372182, 0.0022555, 0.030337, 0.002411, 1.257981),
    "right_thumb_DIP_joint": (4.92812, 0.345147, 0.0019926, 0.012261, 0.003589, 1.02259),
    "right_index_MPR_joint": (5.878686, 0.237946, 0.0010234, 0.027294, 0.002393, 1.102959),
    "right_index_MCP_joint": (6.754974, 0.477757, 0.0021945, 0.026217, 0.008939, 1.486638),
    "right_index_PIP_joint": (4.954806, 0.380495, 0.0027588, 0.012472, 0.010866, 1.431037),
    "right_index_DIP_joint": (4.985899, 0.443905, 0.0022393, 0.012528, 0.005451, 1.163919),
    "right_middle_MPR_joint": (5.978842, 0.298597, 0.002717, 0.026928, 0.005731, 1.080617),
    "right_middle_MCP_joint": (5.331415, 0.433283, 0.0026325, 0.018195, 0.007257, 1.229905),
    "right_middle_PIP_joint": (4.824186, 0.322745, 0.0019634, 0.004607, 0.004356, 1.175396),
    "right_middle_DIP_joint": (4.432537, 0.290354, 0.0019128, 0.011098, 0.003397, 1.080273),
    "right_ring_MPR_joint": (5.034096, 0.372319, 0.0042633, 0.02182, 0.003548, 1.205556),
    "right_ring_MCP_joint": (6.004272, 0.419146, 0.0021483, 0.020877, 0.003225, 1.472752),
    "right_ring_PIP_joint": (4.906031, 0.322731, 0.0020598, 0.014444, 0.006366, 1.074328),
    "right_ring_DIP_joint": (4.868246, 0.485466, 0.002715, 0.020585, 0.005032, 1.474718),
    "right_little_MPR_joint": (3.908516, 0.459153, 0.0016295, 0.023052, 0.00776, 1.182137),
    "right_little_MCP_joint": (6.012741, 0.357298, 0.0018219, 0.023331, 0.006577, 1.631228),
    "right_little_PIP_joint": (5.026461, 0.321604, 0.0020665, 0.025733, 0.007926, 1.473418),
    "right_little_DIP_joint": (5.832194, 0.332133, 0.0018376, 0.020313, 0.006805, 1.602262),
}
_FIELDS = ("stiffness", "damping", "armature", "friction", "viscous_friction", "joint_effort_limit")


def identified_joint_parameters() -> dict[str, dict[str, float]]:
    """Return independent Isaac Lab name maps in the policy's canonical order."""
    return {
        field: {name: _IDENTIFIED[name][column] for name in REVO3_JOINT_NAMES}
        for column, field in enumerate(_FIELDS)
    }
