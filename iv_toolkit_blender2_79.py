bl_info = {
    "name": "IV Toolkit (Blender 2.79)",
    "author": "dl_dev",
    "version": (1, 1, 0),
    "blender": (2, 79, 0),
    "location": "View3D > Tool Shelf > IV Collisions / IV Animations",
    "description": "Plugin for working with the Immersive Vehicles mod.",
    "category": "Import-Export",
}

import itertools
import json
import math

import bpy
from bpy.app.handlers import persistent
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup, UIList
from bpy_extras.io_utils import ExportHelper, ImportHelper
from mathutils import Matrix, Vector


COLLISION_COLLECTION_NAME = "IV Collision Boxes"
ROUND_DIGITS = 5
ROTATION_EPSILON = 0.0001


ANIMATION_TYPE_ITEMS = [
    ("TRANSLATION", "Translation", "Move the object along an IV axis"),
    ("ROTATION", "Rotation", "Rotate the object around an IV center point"),
    ("SCALING", "Scaling", "Scale the object around an IV center point"),
    ("VISIBILITY", "Visibility", "Render only while the variable is inside the clamp range"),
    ("INHIBITOR", "Inhibitor", "Block following animations while the variable is inside the clamp range"),
    ("ACTIVATOR", "Activator", "Resume following animations while the variable is inside the clamp range"),
]


ANIMATION_EASING_ITEMS = [
    ("NONE", "None", "Use IV's default linear interpolation"),
    ("LINEAR", "Linear", "Constant velocity"),
    ("EASEINSINE", "Ease In Sine", "Sine acceleration"),
    ("EASEOUTSINE", "Ease Out Sine", "Sine deceleration"),
    ("EASEINOUTSINE", "Ease In/Out Sine", "Sine acceleration and deceleration"),
    ("EASEINQUAD", "Ease In Quad", "Quadratic acceleration"),
    ("EASEOUTQUAD", "Ease Out Quad", "Quadratic deceleration"),
    ("EASEINOUTQUAD", "Ease In/Out Quad", "Quadratic acceleration and deceleration"),
    ("EASEINCUBIC", "Ease In Cubic", "Cubic acceleration"),
    ("EASEOUTCUBIC", "Ease Out Cubic", "Cubic deceleration"),
    ("EASEINOUTCUBIC", "Ease In/Out Cubic", "Cubic acceleration and deceleration"),
    ("EASEINQUART", "Ease In Quart", "Quartic acceleration"),
    ("EASEOUTQUART", "Ease Out Quart", "Quartic deceleration"),
    ("EASEINOUTQUART", "Ease In/Out Quart", "Quartic acceleration and deceleration"),
    ("EASEINQUINT", "Ease In Quint", "Quintic acceleration"),
    ("EASEOUTQUINT", "Ease Out Quint", "Quintic deceleration"),
    ("EASEINOUTQUINT", "Ease In/Out Quint", "Quintic acceleration and deceleration"),
    ("EASEINCIRC", "Ease In Circ", "Circular acceleration"),
    ("EASEOUTCIRC", "Ease Out Circ", "Circular deceleration"),
    ("EASEINOUTCIRC", "Ease In/Out Circ", "Circular acceleration and deceleration"),
    ("EASEINBACK", "Ease In Back", "Pull back before accelerating"),
    ("EASEOUTBACK", "Ease Out Back", "Overshoot before settling"),
    ("EASEINOUTBACK", "Ease In/Out Back", "Pull back and overshoot"),
    ("EASEINELASTIC", "Ease In Elastic", "Elastic acceleration"),
    ("EASEOUTELASTIC", "Ease Out Elastic", "Elastic deceleration"),
    ("EASEINOUTELASTIC", "Ease In/Out Elastic", "Elastic acceleration and deceleration"),
    ("EASEINBOUNCE", "Ease In Bounce", "Bounce at the beginning"),
    ("EASEOUTBOUNCE", "Ease Out Bounce", "Bounce at the end"),
    ("EASEINOUTBOUNCE", "Ease In/Out Bounce", "Bounce at both ends"),
]


ANIMATION_TYPE_IDS = {item[0] for item in ANIMATION_TYPE_ITEMS}
ANIMATION_EASING_IDS = {item[0] for item in ANIMATION_EASING_ITEMS}


_selection_sync_in_progress = False
_last_selection_signature = None
_animation_selection_sync_in_progress = False


COORDINATE_CONVERSION = Matrix((
    (1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, -1.0, 0.0),
))
INVERSE_COORDINATE_CONVERSION = COORDINATE_CONVERSION.inverted()
POSITIVE_Z_COORDINATE_CONVERSION = Matrix((
    (-1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, 1.0, 0.0),
))


def round_iv(value):
    rounded = round(float(value), ROUND_DIGITS)
    return 0 if rounded == 0 else rounded


def blender_to_iv_position(vector, forward_axis="NEGATIVE_Z"):
    horizontal_sign = -1.0 if forward_axis == "POSITIVE_Z" else 1.0
    return [
        float(round_iv(horizontal_sign * vector.x)),
        float(round_iv(vector.z)),
        float(round_iv(-horizontal_sign * vector.y)),
    ]


def iv_to_blender_position(values):
    return (
        float(values[0]),
        -float(values[2]),
        float(values[1]),
    )


def get_object_local_dimensions(obj):
    if hasattr(obj, "bound_box") and obj.bound_box:
        mins = [min(corner[index] for corner in obj.bound_box) for index in range(3)]
        maxs = [max(corner[index] for corner in obj.bound_box) for index in range(3)]
        return (
            abs((maxs[0] - mins[0]) * obj.scale.x),
            abs((maxs[1] - mins[1]) * obj.scale.y),
            abs((maxs[2] - mins[2]) * obj.scale.z),
        )
    return (abs(obj.dimensions.x), abs(obj.dimensions.y), abs(obj.dimensions.z))


def rotation_matrix_to_iv_angles(blender_rotation, forward_axis="NEGATIVE_Z"):
    conversion = POSITIVE_Z_COORDINATE_CONVERSION if forward_axis == "POSITIVE_Z" else COORDINATE_CONVERSION
    iv_rotation = conversion * blender_rotation * conversion.transposed()

    m02 = iv_rotation[0][2]
    m10 = iv_rotation[1][0]
    m11 = iv_rotation[1][1]
    m12 = max(-1.0, min(1.0, iv_rotation[1][2]))
    m22 = iv_rotation[2][2]

    pitch_x = math.degrees(-math.asin(m12))
    yaw_y = math.degrees(math.atan2(m02, m22))
    if abs(abs(m12) - 1.0) < 1.0E-8:
        roll_z = 0.0
    else:
        roll_z = math.degrees(math.atan2(m10, m11))

    return [round_iv(pitch_x), round_iv(yaw_y), round_iv(roll_z)]


def iv_angles_to_blender_euler(values):
    pitch_x = math.radians(float(values[0]))
    yaw_y = math.radians(float(values[1]))
    roll_z = math.radians(float(values[2]))
    iv_rotation = (
        Matrix.Rotation(yaw_y, 3, "Y")
        * Matrix.Rotation(pitch_x, 3, "X")
        * Matrix.Rotation(roll_z, 3, "Z")
    )
    blender_rotation = INVERSE_COORDINATE_CONVERSION * iv_rotation * COORDINATE_CONVERSION
    return blender_rotation.to_euler()


def has_rotation(angles):
    return any(abs(value) > ROTATION_EPSILON for value in angles)


def has_object_rotation(obj):
    if obj.rotation_mode == "QUATERNION":
        angles = obj.rotation_quaternion.to_euler()
    elif obj.rotation_mode == "AXIS_ANGLE":
        angles = (obj.rotation_axis_angle[0],)
    else:
        angles = obj.rotation_euler
    return has_rotation([math.degrees(angle) for angle in angles])


def matrix_from_columns(x_axis, y_axis, z_axis):
    return Matrix((
        (x_axis.x, y_axis.x, z_axis.x),
        (x_axis.y, y_axis.y, z_axis.y),
        (x_axis.z, y_axis.z, z_axis.z),
    ))


def matrix_columns(matrix):
    return (
        Vector((matrix[0][0], matrix[1][0], matrix[2][0])),
        Vector((matrix[0][1], matrix[1][1], matrix[2][1])),
        Vector((matrix[0][2], matrix[1][2], matrix[2][2])),
    )


def get_mesh_normal_axes(obj):
    mesh = getattr(obj, "data", None)
    if getattr(obj, "type", None) != "MESH" or mesh is None or len(mesh.polygons) == 0:
        return None

    normal_matrix = obj.matrix_world.to_3x3().inverted_safe().transposed()
    axes = []
    for polygon in mesh.polygons:
        # Read the face orientation from its vertices, including applied rotations.
        vertices = [mesh.vertices[index].co for index in polygon.vertices]
        if len(vertices) < 3:
            continue
        normal = Vector((0.0, 0.0, 0.0))
        for index in range(1, len(vertices) - 1):
            normal += (vertices[index] - vertices[0]).cross(vertices[index + 1] - vertices[0])
        if normal.length == 0.0:
            continue
        normal = normal_matrix * normal.normalized()
        if normal.length == 0.0:
            continue
        normal.normalize()
        if any(abs(normal.dot(axis)) > 1.0 - ROTATION_EPSILON for axis in axes):
            continue
        # A skewed mesh cannot supply the orthogonal axes of a collision cube.
        if any(abs(normal.dot(axis)) > ROTATION_EPSILON for axis in axes):
            return None
        axes.append(normal)
        if len(axes) > 3:
            return None
    return axes if len(axes) == 3 else None


def get_applied_normal_rotation_matrix(obj):
    axes = get_mesh_normal_axes(obj)
    if axes is None:
        return None

    # Applied transforms lose the original axis labels. Choose the equivalent
    # right-handed orientation nearest the world axes, independent of object scale.
    target_axes = (
        Vector((1.0, 0.0, 0.0)),
        Vector((0.0, 1.0, 0.0)),
        Vector((0.0, 0.0, 1.0)),
    )
    best_rotation = None
    best_score = None
    for axis_indices in itertools.permutations(range(3)):
        axis_permutation = tuple(axes[index] for index in axis_indices)
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            oriented_axes = tuple(axis_permutation[index] * signs[index] for index in range(3))
            rotation = matrix_from_columns(oriented_axes[0], oriented_axes[1], oriented_axes[2])
            if rotation.determinant() <= ROTATION_EPSILON:
                continue
            score = sum(oriented_axes[index].dot(target_axes[index]) for index in range(3))
            if best_score is None or score > best_score + ROTATION_EPSILON:
                best_score = score
                best_rotation = rotation
    if best_rotation is not None:
        # Remove small normal errors before decomposing the rotation into angles.
        x_axis, y_axis, z_axis = matrix_columns(best_rotation)
        z_axis = x_axis.cross(y_axis).normalized()
        y_axis = z_axis.cross(x_axis).normalized()
        best_rotation = matrix_from_columns(x_axis, y_axis, z_axis)
    return best_rotation


def get_object_world_vertices(obj):
    mesh = getattr(obj, "data", None)
    if getattr(obj, "type", None) == "MESH" and mesh is not None and len(mesh.vertices) > 0:
        return [obj.matrix_world * vertex.co for vertex in mesh.vertices]
    if hasattr(obj, "bound_box") and obj.bound_box:
        return [obj.matrix_world * Vector(corner) for corner in obj.bound_box]
    return None


def get_dimensions_along_axes(obj, axes):
    points = get_object_world_vertices(obj)
    if not points:
        return None

    dimensions = []
    for axis in axes:
        if axis.length <= ROTATION_EPSILON:
            return None
        export_axis = axis.normalized()
        projections = [point.dot(export_axis) for point in points]
        dimensions.append(abs(max(projections) - min(projections)))
    return tuple(dimensions)


def get_collision_box_export_transform(obj, forward_axis="NEGATIVE_Z"):
    rotation_matrix = obj.matrix_world.to_3x3().normalized()
    rotation_angles = rotation_matrix_to_iv_angles(rotation_matrix, forward_axis)
    uses_normal_rotation = False
    # A parent transform or mirrored scale can rotate the world axes even when
    # this object's rotation was applied to its mesh.
    if not has_object_rotation(obj) or not has_rotation(rotation_angles):
        normal_rotation_matrix = get_applied_normal_rotation_matrix(obj)
        if normal_rotation_matrix is not None:
            rotation_matrix = normal_rotation_matrix
            rotation_angles = rotation_matrix_to_iv_angles(rotation_matrix, forward_axis)
            uses_normal_rotation = True

    dimensions = None
    if uses_normal_rotation:
        dimensions = get_dimensions_along_axes(obj, matrix_columns(rotation_matrix))
    if dimensions is None:
        dimensions = get_object_local_dimensions(obj)
    return dimensions, rotation_angles


def blender_rotation_to_iv_angles(obj, forward_axis="NEGATIVE_Z"):
    return get_collision_box_export_transform(obj, forward_axis)[1]


def ensure_collision_collection(context):
    group = bpy.data.groups.get(COLLISION_COLLECTION_NAME)
    if group is None:
        group = bpy.data.groups.new(COLLISION_COLLECTION_NAME)
    return group


def link_to_collision_collection(context, obj):
    group = ensure_collision_collection(context)
    if obj.name not in group.objects:
        group.objects.link(obj)


def active_group(scene):
    groups = scene.iv_collision_groups
    if not groups:
        return None
    index = scene.iv_collision_groups_index
    if index < 0:
        index = 0
    elif index >= len(groups):
        index = len(groups) - 1
    return groups[index]


def group_objects(group):
    return [item.object for item in group.collisions if item.object is not None]


def group_index(scene, target_group):
    target_pointer = target_group.as_pointer()
    for index, group in enumerate(scene.iv_collision_groups):
        if group.as_pointer() == target_pointer:
            return index
    return None


def collision_index(group, target_object):
    target_pointer = target_object.as_pointer()
    for index, item in enumerate(group.collisions):
        if item.object is not None and item.object.as_pointer() == target_pointer:
            return index
    return None


def object_is_assigned_to_group(scene, obj):
    if obj is None:
        return False
    return any(collision_index(group, obj) is not None for group in scene.iv_collision_groups)


def selectable_group_objects(context, group):
    scene = getattr(context, "scene", None)
    if scene is None:
        return []

    objects = []
    seen = set()
    for obj in group_objects(group):
        pointer = obj.as_pointer()
        if pointer in seen or scene.objects.get(obj.name) != obj:
            continue
        try:
            if obj.hide_select or not obj.is_visible(scene):
                continue
        except ReferenceError:
            continue
        seen.add(pointer)
        objects.append(obj)
    return objects


def set_scene_selection(context, objects, active_object=None):
    scene = getattr(context, "scene", None)
    if scene is None:
        return

    for obj in scene.objects:
        try:
            obj.select = False
        except (AttributeError, ReferenceError, RuntimeError):
            pass

    selected_objects = []
    for obj in objects:
        try:
            obj.select = True
            selected_objects.append(obj)
        except (AttributeError, ReferenceError, RuntimeError):
            pass

    if active_object not in selected_objects:
        active_object = selected_objects[0] if selected_objects else None
    try:
        scene.objects.active = active_object
    except (AttributeError, ReferenceError, RuntimeError):
        pass


def selected_scene_objects(context):
    try:
        return list(context.selected_objects)
    except (AttributeError, ReferenceError, RuntimeError):
        scene = getattr(context, "scene", None)
        if scene is None:
            return []
        return [obj for obj in scene.objects if obj.select and obj.is_visible(scene)]


def scene_selection_signature(context):
    scene = getattr(context, "scene", None)
    if scene is None:
        return None

    selected_pointers = tuple(sorted(obj.as_pointer() for obj in selected_scene_objects(context)))
    active_object = scene.objects.active
    active_pointer = active_object.as_pointer() if active_object is not None else None
    return (scene.as_pointer(), active_pointer, selected_pointers)


def ordered_group_indices(scene):
    indices = list(range(len(scene.iv_collision_groups)))
    active_index = scene.iv_collision_groups_index
    if 0 <= active_index < len(indices):
        indices.remove(active_index)
        indices.insert(0, active_index)
    return indices


def group_and_collision_for_selection(context):
    scene = context.scene
    selected_objects = selected_scene_objects(context)
    if not selected_objects:
        return None

    selected_by_pointer = {obj.as_pointer(): obj for obj in selected_objects}
    selected_pointers = set(selected_by_pointer)
    active_object = scene.objects.active
    if active_object is not None and active_object.as_pointer() not in selected_pointers:
        active_object = None

    indices = ordered_group_indices(scene)
    for index in indices:
        group = scene.iv_collision_groups[index]
        objects = selectable_group_objects(context, group)
        object_pointers = {obj.as_pointer() for obj in objects}
        if object_pointers and object_pointers == selected_pointers:
            target_object = active_object if active_object in objects else objects[0]
            return index, collision_index(group, target_object)

    target_object = active_object
    if target_object is None and len(selected_objects) == 1:
        target_object = selected_objects[0]
    if target_object is not None:
        for index in indices:
            group = scene.iv_collision_groups[index]
            index_in_group = collision_index(group, target_object)
            if index_in_group is not None:
                return index, index_in_group

    for index in indices:
        group = scene.iv_collision_groups[index]
        objects = selectable_group_objects(context, group)
        object_pointers = {obj.as_pointer() for obj in objects}
        if selected_pointers and selected_pointers.issubset(object_pointers):
            target_object = next(obj for obj in objects if obj.as_pointer() in selected_pointers)
            return index, collision_index(group, target_object)
    return None


def sync_panel_selection_from_scene(context):
    global _last_selection_signature
    global _selection_sync_in_progress

    if _selection_sync_in_progress:
        return

    signature = scene_selection_signature(context)
    if signature is None or signature == _last_selection_signature:
        return
    _last_selection_signature = signature

    match = group_and_collision_for_selection(context)
    if match is None:
        scene = context.scene
        group = active_group(scene)
        if group is not None and group.collision_index != -1:
            _selection_sync_in_progress = True
            try:
                group.collision_index = -1
            finally:
                _selection_sync_in_progress = False
        return

    scene = context.scene
    target_group_index, target_collision_index = match
    _selection_sync_in_progress = True
    try:
        scene.iv_collision_groups_index = target_group_index
        if target_collision_index is not None:
            scene.iv_collision_groups[target_group_index].collision_index = target_collision_index
    finally:
        _selection_sync_in_progress = False


@persistent
def selection_sync_handler(scene):
    try:
        context = bpy.context
        if getattr(context, "scene", None) == scene:
            sync_panel_selection_from_scene(context)
            sync_animated_object_from_scene(context)
    except (AttributeError, ReferenceError, RuntimeError):
        pass


def on_collision_group_index_changed(scene, context):
    global _last_selection_signature
    global _selection_sync_in_progress

    if _selection_sync_in_progress or context is None or getattr(context, "scene", None) != scene:
        return

    group = active_group(scene)
    objects = selectable_group_objects(context, group) if group is not None else []
    active_object = None
    if group is not None and objects and 0 <= group.collision_index < len(group.collisions):
        candidate = group.collisions[group.collision_index].object
        if candidate in objects:
            active_object = candidate
    if active_object is None and objects:
        active_object = objects[0]
    target_collision_index = collision_index(group, active_object) if active_object is not None else -1

    _selection_sync_in_progress = True
    try:
        if group is not None:
            group.collision_index = target_collision_index
        set_scene_selection(context, objects, active_object)
        _last_selection_signature = scene_selection_signature(context)
    finally:
        _selection_sync_in_progress = False


def on_collision_index_changed(group, context):
    global _last_selection_signature
    global _selection_sync_in_progress

    if _selection_sync_in_progress or context is None:
        return

    scene = getattr(context, "scene", None)
    if scene is None:
        return
    target_group_index = group_index(scene, group)
    if target_group_index is None:
        return

    target_object = None
    if 0 <= group.collision_index < len(group.collisions):
        target_object = group.collisions[group.collision_index].object
    objects = selectable_group_objects(context, group)
    if target_object not in objects:
        target_object = None
        objects = []
        target_collision_index = -1
    else:
        objects = [target_object]
        target_collision_index = group.collision_index

    _selection_sync_in_progress = True
    try:
        scene.iv_collision_groups_index = target_group_index
        group.collision_index = target_collision_index
        set_scene_selection(context, objects, target_object)
        _last_selection_signature = scene_selection_signature(context)
    finally:
        _selection_sync_in_progress = False


def set_default_group_types(group):
    group.type_attack = True
    group.type_bullet = True
    group.type_vehicle = False
    group.type_click = False
    group.type_block = False
    group.type_entity = False
    group.type_effector = False


def collision_types_for_group(group):
    types = []
    if group.type_block:
        types.append("block")
    if group.type_entity:
        types.append("entity")
    if group.type_vehicle:
        types.append("vehicle")
    if group.type_attack:
        types.append("attack")
    if group.type_bullet:
        types.append("bullet")
    if group.type_click:
        types.append("click")
    if group.type_effector:
        types.append("effector")
    return types or ["attack"]


def apply_collision_types_to_group(group, collision_types):
    if isinstance(collision_types, str):
        collision_types = [collision_types]
    type_set = {str(collision_type).upper() for collision_type in collision_types or []}
    group.type_block = "BLOCK" in type_set
    group.type_entity = "ENTITY" in type_set
    group.type_vehicle = "VEHICLE" in type_set
    group.type_attack = "ATTACK" in type_set
    group.type_bullet = "BULLET" in type_set
    group.type_click = "CLICK" in type_set
    group.type_effector = "EFFECTOR" in type_set
    if not type_set:
        set_default_group_types(group)


def add_number_if_set(target, key, value):
    if abs(value) > ROTATION_EPSILON:
        target[key] = round_iv(value)


def format_iv_values(values):
    return "[%s]" % ", ".join(str(round_iv(value)) for value in values)


def make_collision_cube(context, name, location, dimensions, rotation=None):
    bpy.ops.mesh.primitive_cube_add(radius=0.5, location=location, rotation=rotation or (0.0, 0.0, 0.0))
    obj = context.object
    obj.name = name
    obj.scale = dimensions
    obj.draw_type = "WIRE"
    obj.show_wire = True
    obj.show_x_ray = True
    link_to_collision_collection(context, obj)
    return obj


def assign_object_to_group(obj, group):
    if obj is None or group is None:
        return False
    for item in group.collisions:
        if item.object == obj:
            return False
    item = group.collisions.add()
    item.object = obj
    return True


def remove_object_from_group(obj, group):
    removed = False
    if group is None:
        return removed
    for index in range(len(group.collisions) - 1, -1, -1):
        if group.collisions[index].object == obj:
            group.collisions.remove(index)
            removed = True
    return removed


def active_animated_object(scene):
    objects = scene.iv_animated_objects
    if not objects:
        return None
    index = min(max(scene.iv_animated_objects_index, 0), len(objects) - 1)
    return objects[index]


def active_animation_definition(scene):
    animated_object = active_animated_object(scene)
    if animated_object is None or not animated_object.animations:
        return None
    index = min(max(animated_object.animation_index, 0), len(animated_object.animations) - 1)
    return animated_object.animations[index]


def animated_object_export_name(animated_object):
    if animated_object.object is not None:
        return animated_object.object.name
    return animated_object.object_name


def animated_object_display_name(animated_object):
    return animated_object_export_name(animated_object) or "<missing object>"


def find_animated_object_index(scene, obj):
    if obj is None:
        return None
    target_pointer = obj.as_pointer()
    current_index = scene.iv_animated_objects_index
    if 0 <= current_index < len(scene.iv_animated_objects):
        current = scene.iv_animated_objects[current_index]
        if current.object is not None and current.object.as_pointer() == target_pointer:
            return current_index
    for index, animated_object in enumerate(scene.iv_animated_objects):
        if animated_object.object is not None and animated_object.object.as_pointer() == target_pointer:
            return index
    return None


def on_animated_object_pointer_changed(animated_object, context):
    if animated_object.object is not None:
        animated_object.object_name = animated_object.object.name


def linked_apply_after_animated_object(scene, animated_object):
    if not animated_object.apply_after:
        return None
    fallback = None
    for index in range(len(scene.iv_animated_objects) - 1, -1, -1):
        candidate = scene.iv_animated_objects[index]
        if animated_object_export_name(candidate) == animated_object.apply_after:
            if candidate.animations_defined or candidate.animations:
                return candidate
            if fallback is None:
                fallback = candidate
    return fallback


def animated_object_uses_apply_after_space(scene, animated_object):
    target = linked_apply_after_animated_object(scene, animated_object)
    return target is not None and target.object is not None


def animated_object_pose_matrix(scene, animated_object):
    obj = animated_object.object
    apply_after_target = linked_apply_after_animated_object(scene, animated_object)
    if apply_after_target is not None and apply_after_target.object is not None:
        return apply_after_target.object.matrix_world.inverted_safe() * obj.matrix_world
    return obj.matrix_world.copy()


def animation_capture_hierarchy_error(scene, animated_object):
    apply_after_cycle = find_apply_after_cycle(scene.iv_animated_objects)
    object_name = animated_object_export_name(animated_object)
    if apply_after_cycle is not None and object_name in apply_after_cycle:
        return "Resolve the applyAfter cycle before capturing: %s" % " -> ".join(apply_after_cycle)
    if not animated_object.apply_after:
        return None
    target = linked_apply_after_animated_object(scene, animated_object)
    if target is None:
        return "The applyAfter target '%s' is not in IV Animations." % animated_object.apply_after
    if not target.animations_defined and not target.animations:
        return "Enable Export Empty Animations List on the applyAfter target before capturing."
    if target.object is None:
        return "Link the applyAfter target '%s' to a Blender object before capturing." % animated_object.apply_after
    if target.object == animated_object.object:
        return "The animated object and its applyAfter target cannot use the same Blender object."
    return None


def on_animated_object_index_changed(scene, context):
    global _animation_selection_sync_in_progress

    if _animation_selection_sync_in_progress:
        return
    if context is None or getattr(context, "scene", None) != scene:
        return
    animated_object = active_animated_object(scene)
    if animated_object is not None and animated_object.object is not None:
        _animation_selection_sync_in_progress = True
        try:
            set_scene_selection(context, [animated_object.object], animated_object.object)
        finally:
            _animation_selection_sync_in_progress = False


def sync_animated_object_from_scene(context):
    global _animation_selection_sync_in_progress

    if _animation_selection_sync_in_progress:
        return
    scene = getattr(context, "scene", None)
    obj = getattr(context, "object", None)
    if scene is None or obj is None:
        return
    target_index = find_animated_object_index(scene, obj)
    if target_index is None or target_index == scene.iv_animated_objects_index:
        return
    _animation_selection_sync_in_progress = True
    try:
        scene.iv_animated_objects_index = target_index
    finally:
        _animation_selection_sync_in_progress = False


def frame_delta_to_ticks(scene, frame_delta):
    fps_base = scene.render.fps_base if scene.render.fps_base else 1.0
    fps = scene.render.fps / fps_base
    if fps <= 0:
        fps = 20.0
    return int(round(float(frame_delta) / fps * 20.0))


def translation_delta_to_iv_axis(start_matrix, end_matrix, base_matrix):
    relative_matrix = start_matrix.inverted_safe() * end_matrix
    model_translation = base_matrix.to_3x3() * relative_matrix.to_translation()
    return blender_to_iv_position(model_translation)


def rotation_delta_to_iv_axis(start_matrix, end_matrix, base_matrix):
    start_rotation = start_matrix.to_3x3().normalized()
    end_rotation = end_matrix.to_3x3().normalized()
    relative_rotation = start_rotation.inverted_safe() * end_rotation
    base_rotation = base_matrix.to_3x3().normalized()
    model_rotation = base_rotation * relative_rotation * base_rotation.inverted_safe()
    iv_rotation = COORDINATE_CONVERSION * model_rotation * INVERSE_COORDINATE_CONVERSION
    quaternion = iv_rotation.to_quaternion()
    angle = quaternion.angle
    if abs(angle) <= ROTATION_EPSILON:
        return [0.0, 0.0, 0.0]
    axis = quaternion.axis
    if angle > math.pi:
        angle = 2.0 * math.pi - angle
        axis = -axis
    axis = axis * math.degrees(angle)
    return [float(round_iv(axis.x)), float(round_iv(axis.y)), float(round_iv(axis.z))]


def scaling_capture_values(start_matrix, end_matrix, base_matrix):
    start_scale = start_matrix.to_scale()
    end_scale = end_matrix.to_scale()
    blender_ratios = []
    for start_value, end_value in zip(start_scale, end_scale):
        if abs(start_value) <= ROTATION_EPSILON:
            return None
        blender_ratios.append(end_value / start_value)
    blender_scaling = Matrix((
        (blender_ratios[0], 0.0, 0.0),
        (0.0, blender_ratios[1], 0.0),
        (0.0, 0.0, blender_ratios[2]),
    ))
    base_rotation = base_matrix.to_3x3().normalized()
    model_scaling = base_rotation * blender_scaling * base_rotation.inverted_safe()
    iv_scaling = COORDINATE_CONVERSION * model_scaling * INVERSE_COORDINATE_CONVERSION
    if any(
        abs(iv_scaling[row][column]) > ROTATION_EPSILON
        for row in range(3)
        for column in range(3)
        if row != column
    ):
        return None
    ratios = [iv_scaling[index][index] for index in range(3)]
    changed = [index for index, ratio in enumerate(ratios) if abs(ratio - 1.0) > ROTATION_EPSILON]
    if not changed:
        return [0.0, 0.0, 0.0], 0.0
    deltas = [ratios[index] - 1.0 for index in changed]
    if max(deltas) - min(deltas) > ROTATION_EPSILON:
        return None
    delta = sum(deltas) / len(deltas)
    axis = [float(delta) if index in changed else 0.0 for index in range(3)]
    offset = math.copysign(math.sqrt(len(changed)), delta)
    return [float(round_iv(value)) for value in axis], float(round_iv(offset))


def matrix_has_uniform_scale(matrix):
    scales = [abs(value) for value in matrix.to_scale()]
    return max(scales) - min(scales) <= ROTATION_EPSILON and matrix.to_3x3().determinant() > 0.0


def normalize_animation_type(value):
    value = str(value or "TRANSLATION").upper()
    return value if value in ANIMATION_TYPE_IDS else "TRANSLATION"


def normalize_animation_easing(value):
    value = str(value or "NONE").upper()
    return value if value in ANIMATION_EASING_IDS else "NONE"


def animation_vector(values):
    if values is None:
        return (0.0, 0.0, 0.0)
    values = values if isinstance(values, (list, tuple)) else [values, values, values]
    result = []
    for index in range(3):
        value = float(values[index]) if index < len(values) else 0.0
        if not math.isfinite(value):
            raise ValueError("Animation vectors must contain finite numbers.")
        result.append(value)
    return tuple(result)


def json_string(value):
    return str(value) if value is not None else ""


def strip_json_comments(text):
    result = []
    index = 0
    in_string = False
    escaped = False
    while index < len(text):
        char = text[index]
        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue
        if char == "/" and index + 1 < len(text):
            next_char = text[index + 1]
            if next_char == "/":
                index += 2
                while index < len(text) and text[index] not in "\r\n":
                    index += 1
                continue
            if next_char == "*":
                index += 2
                while index + 1 < len(text) and text[index:index + 2] != "*/":
                    if text[index] in "\r\n":
                        result.append(text[index])
                    index += 1
                index += 2
                continue
        result.append(char)
        index += 1
    return "".join(result)


def normalize_json_extensions(text):
    result = []
    index = 0
    in_string = False
    escaped = False
    while index < len(text):
        char = text[index]
        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue
        if char == ",":
            next_index = index + 1
            while next_index < len(text) and text[next_index].isspace():
                next_index += 1
            if next_index < len(text) and text[next_index] in "]}":
                index += 1
                continue
        if char.isdigit() or (char == "-" and index + 1 < len(text) and text[index + 1].isdigit()):
            sign = ""
            if char == "-":
                sign = "-"
                index += 1
            integer_start = index
            while index < len(text) and text[index].isdigit():
                index += 1
            integer = text[integer_start:index]
            result.append(sign + (integer.lstrip("0") or "0"))
            if index < len(text) and text[index] == ".":
                result.append(text[index])
                index += 1
                while index < len(text) and text[index].isdigit():
                    result.append(text[index])
                    index += 1
            if index < len(text) and text[index] in "eE":
                result.append(text[index])
                index += 1
                if index < len(text) and text[index] in "+-":
                    result.append(text[index])
                    index += 1
                while index < len(text) and text[index].isdigit():
                    result.append(text[index])
                    index += 1
            continue
        result.append(char)
        index += 1
    return "".join(result)


def load_json_document(filepath):
    with open(filepath, "r", encoding="utf-8") as handle:
        return json.loads(normalize_json_extensions(strip_json_comments(handle.read())))


def animation_json_string(data, key, default="", required=False):
    if key not in data:
        if required:
            raise ValueError("Missing required string '%s'." % key)
        return default
    value = data[key]
    if value is None and not required:
        return default
    if not isinstance(value, str):
        raise ValueError("'%s' must be a string." % key)
    return value


def animation_json_bool(data, key, default=False):
    if key not in data:
        return default
    value = data[key]
    if not isinstance(value, bool):
        raise ValueError("'%s' must be a boolean." % key)
    return value


def animation_json_number(data, key, default=0.0):
    if key not in data:
        return float(default)
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("'%s' must be a number." % key)
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("'%s' must be finite." % key)
    return value


def animation_json_int(data, key, default=0, minimum=None):
    if key not in data:
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("'%s' must be an integer." % key)
    numeric_value = float(value)
    if not math.isfinite(numeric_value) or not numeric_value.is_integer():
        raise ValueError("'%s' must be an integer." % key)
    value = int(numeric_value)
    if value < -2147483648 or value > 2147483647 or (minimum is not None and value < minimum):
        raise ValueError("'%s' is outside the supported integer range." % key)
    return value


def animation_json_enum(data, key, valid_values, default=None):
    if key not in data:
        if default is not None:
            return default
        raise ValueError("Missing required enum '%s'." % key)
    value = data[key]
    if value is None and default is not None:
        return default
    if not isinstance(value, str) or value.upper() not in valid_values:
        raise ValueError("Unsupported value for '%s': %r." % (key, value))
    return value.upper()


def animation_json_vector(data, key, required=False):
    if key not in data:
        if required:
            raise ValueError("Missing required vector '%s'." % key)
        return (0.0, 0.0, 0.0)
    values = data[key]
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError("'%s' must be a three-number array." % key)
    try:
        return animation_vector(values)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid vector '%s': %s" % (key, error))


def normalized_animation_definition_data(data):
    if not isinstance(data, dict):
        raise ValueError("Each animation must be a JSON object.")
    animation_type = animation_json_enum(data, "animationType", ANIMATION_TYPE_IDS)
    transform_type = animation_type in {"TRANSLATION", "ROTATION", "SCALING"}
    pivot_type = animation_type in {"ROTATION", "SCALING"}
    return {
        "animation_type": animation_type,
        "variable": animation_json_string(data, "variable", required=True),
        "center_point": animation_json_vector(data, "centerPoint", required=pivot_type),
        "axis": animation_json_vector(data, "axis", required=transform_type),
        "offset": animation_json_number(data, "offset"),
        "clamp_min": animation_json_number(data, "clampMin"),
        "clamp_max": animation_json_number(data, "clampMax"),
        "absolute": animation_json_bool(data, "absolute"),
        "invert": animation_json_bool(data, "invert"),
        "duration": animation_json_int(data, "duration", minimum=0),
        "forwards_easing": animation_json_enum(
            data,
            "forwardsEasing",
            ANIMATION_EASING_IDS - {"NONE"},
            default="NONE",
        ),
        "reverse_easing": animation_json_enum(
            data,
            "reverseEasing",
            ANIMATION_EASING_IDS - {"NONE"},
            default="NONE",
        ),
        "forwards_delay": animation_json_int(data, "forwardsDelay"),
        "reverse_delay": animation_json_int(data, "reverseDelay"),
        "skip_forwards_movement": animation_json_bool(data, "skipForwardsMovement"),
        "skip_reverse_movement": animation_json_bool(data, "skipReverseMovement"),
        "forwards_start_sound": animation_json_string(data, "forwardsStartSound"),
        "forwards_end_sound": animation_json_string(data, "forwardsEndSound"),
        "reverse_start_sound": animation_json_string(data, "reverseStartSound"),
        "reverse_end_sound": animation_json_string(data, "reverseEndSound"),
    }


def add_animation_number(target, key, value):
    if abs(value) > ROTATION_EPSILON:
        target[key] = float(round_iv(value))


def serialize_animation_definition(animation):
    animation_type = animation.animation_type
    data = {
        "animationType": animation_type.lower(),
        "variable": animation.variable,
    }
    if animation_type in {"ROTATION", "SCALING"}:
        data["centerPoint"] = [float(round_iv(value)) for value in animation.center_point]
    if animation_type in {"TRANSLATION", "ROTATION", "SCALING"}:
        data["axis"] = [float(round_iv(value)) for value in animation.axis]
    add_animation_number(data, "offset", animation.offset)
    if animation_type in {"VISIBILITY", "INHIBITOR", "ACTIVATOR"}:
        data["clampMin"] = float(round_iv(animation.clamp_min))
        data["clampMax"] = float(round_iv(animation.clamp_max))
    else:
        add_animation_number(data, "clampMin", animation.clamp_min)
        add_animation_number(data, "clampMax", animation.clamp_max)
    if animation.absolute:
        data["absolute"] = True
    if animation.invert:
        data["invert"] = True
    if animation.duration:
        data["duration"] = animation.duration
    if animation.forwards_easing != "NONE":
        data["forwardsEasing"] = animation.forwards_easing.lower()
    if animation.reverse_easing != "NONE":
        data["reverseEasing"] = animation.reverse_easing.lower()
    if animation.forwards_delay:
        data["forwardsDelay"] = animation.forwards_delay
    if animation.reverse_delay:
        data["reverseDelay"] = animation.reverse_delay
    if animation.skip_forwards_movement:
        data["skipForwardsMovement"] = True
    if animation.skip_reverse_movement:
        data["skipReverseMovement"] = True
    for property_name, json_name in (
        ("forwards_start_sound", "forwardsStartSound"),
        ("forwards_end_sound", "forwardsEndSound"),
        ("reverse_start_sound", "reverseStartSound"),
        ("reverse_end_sound", "reverseEndSound"),
    ):
        value = getattr(animation, property_name)
        if value:
            data[json_name] = value
    return data


def apply_normalized_animation_definition_data(animation, values):
    for property_name, value in values.items():
        setattr(animation, property_name, value)


def apply_animation_definition_data(animation, data):
    apply_normalized_animation_definition_data(animation, normalized_animation_definition_data(data))


def parse_animated_objects_document(data):
    if not isinstance(data, dict):
        raise ValueError("The JSON root must be an object.")
    animated_objects_data = data.get("animatedObjects")
    if animated_objects_data is None and isinstance(data.get("rendering"), dict):
        animated_objects_data = data["rendering"].get("animatedObjects")
    if not isinstance(animated_objects_data, list):
        raise ValueError("No animatedObjects array found.")

    parsed_objects = []
    for object_index, object_data in enumerate(animated_objects_data, start=1):
        if not isinstance(object_data, dict):
            raise ValueError("Animated object %d must be a JSON object." % object_index)
        animations_defined = "animations" in object_data and object_data["animations"] is not None
        animations_data = object_data.get("animations")
        if not animations_defined:
            animations_data = []
        if not isinstance(animations_data, list):
            raise ValueError("animations in animated object %d must be an array." % object_index)
        parsed_animations = []
        for animation_index, animation_data in enumerate(animations_data, start=1):
            try:
                parsed_animations.append(normalized_animation_definition_data(animation_data))
            except ValueError as error:
                raise ValueError(
                    "Invalid animation %d in animated object %d: %s"
                    % (animation_index, object_index, error)
                )
        parsed_objects.append({
            "object_name": animation_json_string(object_data, "objectName", required=True),
            "apply_after": animation_json_string(object_data, "applyAfter"),
            "blended_animations": animation_json_bool(object_data, "blendedAnimations"),
            "animations_defined": animations_defined,
            "animations": parsed_animations,
        })
    return parsed_objects


def find_apply_after_cycle(animated_objects):
    graph = {}
    for animated_object in animated_objects:
        object_name = animated_object_export_name(animated_object)
        if object_name and (animated_object.animations_defined or animated_object.animations):
            graph[object_name] = animated_object.apply_after

    fully_checked = set()
    for start_name in graph:
        path = []
        path_indices = {}
        current_name = start_name
        while current_name in graph and graph[current_name]:
            if current_name in path_indices:
                cycle_start = path_indices[current_name]
                return path[cycle_start:] + [current_name]
            if current_name in fully_checked:
                break
            path_indices[current_name] = len(path)
            path.append(current_name)
            current_name = graph[current_name]
        fully_checked.update(path)
    return None


def insert_transform_keyframe(obj, frame):
    obj.keyframe_insert(data_path="location", frame=frame)
    if obj.rotation_mode == "QUATERNION":
        obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    elif obj.rotation_mode == "AXIS_ANGLE":
        obj.keyframe_insert(data_path="rotation_axis_angle", frame=frame)
    else:
        obj.keyframe_insert(data_path="rotation_euler", frame=frame)
    obj.keyframe_insert(data_path="scale", frame=frame)


class IVCollisionBoxProperties(PropertyGroup):
    collides_with_liquids = BoolProperty(
        name="Collides With Liquids",
        default=False,
    )
    variable_name = StringProperty(
        name="Variable Name",
        default="",
    )
    variable_type = EnumProperty(
        name="Variable Type",
        default="toggle",
        items=[
            ("toggle", "Toggle", ""),
            ("set", "Set", ""),
            ("increment", "Increment", ""),
            ("button", "Button", ""),
        ],
    )
    variable_value = FloatProperty(
        name="Variable Value",
        default=0.0,
    )
    clamp_min = FloatProperty(
        name="Clamp Min",
        default=0.0,
    )
    clamp_max = FloatProperty(
        name="Clamp Max",
        default=0.0,
    )


class IVCollisionObjectPointer(PropertyGroup):
    object = PointerProperty(type=bpy.types.Object)


class IVCollisionGroupProperties(PropertyGroup):
    name = StringProperty(
        name="Name",
        default="Collision Group",
    )
    is_obb = BoolProperty(
        name="OBB Group",
        default=False,
    )
    type_block = BoolProperty(name="block", default=False)
    type_entity = BoolProperty(name="entity", default=False)
    type_vehicle = BoolProperty(name="vehicle", default=False)
    type_attack = BoolProperty(name="attack", default=True)
    type_bullet = BoolProperty(name="bullet", default=True)
    type_click = BoolProperty(name="click", default=False)
    type_effector = BoolProperty(name="effector", default=False)
    armor_thickness = FloatProperty(name="Armor Thickness", default=0.0, min=0.0)
    heat_armor_thickness = FloatProperty(name="HEAT Armor Thickness", default=0.0, min=0.0)
    volumetric_armor = BoolProperty(name="Volumetric Armor", default=False)
    explosion_resistance = FloatProperty(name="Explosion Resistance", default=0.0, min=0.0)
    damage_multiplier = FloatProperty(name="Damage Multiplier", default=0.0, min=0.0)
    forwards_damage_multiplier = FloatProperty(name="Forward Damage Multiplier", default=0.0, min=0.0)
    external_entity_damage = FloatProperty(name="External Entity Damage", default=0.0, min=0.0)
    internal_entity_damage = FloatProperty(name="Internal Entity Damage", default=0.0, min=0.0)
    health = IntProperty(name="Health", default=0, min=0)
    apply_after = StringProperty(name="Apply After", default="")
    collisions = CollectionProperty(type=IVCollisionObjectPointer)
    collision_index = IntProperty(name="Collision Index", default=-1, update=on_collision_index_changed)


class IVAnimationDefinitionProperties(PropertyGroup):
    animation_type = EnumProperty(
        name="Animation Type",
        items=ANIMATION_TYPE_ITEMS,
        default="TRANSLATION",
    )
    variable = StringProperty(name="Variable", default="gun_reload")
    center_point = FloatVectorProperty(name="Center Point", size=3, default=(0.0, 0.0, 0.0))
    axis = FloatVectorProperty(name="Axis", size=3, default=(0.0, 0.0, 0.0))
    offset = FloatProperty(name="Offset", default=0.0)
    clamp_min = FloatProperty(name="Clamp Min", default=0.0)
    clamp_max = FloatProperty(name="Clamp Max", default=0.0)
    absolute = BoolProperty(name="Absolute", default=False)
    invert = BoolProperty(name="Invert", default=False)
    duration = IntProperty(name="Duration (ticks)", default=0, min=0)
    forwards_easing = EnumProperty(
        name="Forwards Easing",
        items=ANIMATION_EASING_ITEMS,
        default="NONE",
    )
    reverse_easing = EnumProperty(
        name="Reverse Easing",
        items=ANIMATION_EASING_ITEMS,
        default="NONE",
    )
    forwards_delay = IntProperty(name="Forwards Delay (ticks)", default=0)
    reverse_delay = IntProperty(name="Reverse Delay (ticks)", default=0)
    skip_forwards_movement = BoolProperty(name="Skip Forwards Movement", default=False)
    skip_reverse_movement = BoolProperty(name="Skip Reverse Movement", default=False)
    forwards_start_sound = StringProperty(name="Forwards Start Sound", default="")
    forwards_end_sound = StringProperty(name="Forwards End Sound", default="")
    reverse_start_sound = StringProperty(name="Reverse Start Sound", default="")
    reverse_end_sound = StringProperty(name="Reverse End Sound", default="")


class IVAnimatedObjectProperties(PropertyGroup):
    object = PointerProperty(type=bpy.types.Object, update=on_animated_object_pointer_changed)
    object_name = StringProperty(name="Object Name", default="")
    apply_after = StringProperty(name="Apply After", default="")
    blended_animations = BoolProperty(name="Blended Animations", default=False)
    animations_defined = BoolProperty(
        name="Export Empty Animations List",
        description="When there are no operations, export an empty animations array to create an IV identity switchbox",
        default=True,
    )
    animations = CollectionProperty(type=IVAnimationDefinitionProperties)
    animation_index = IntProperty(name="Animation Index", default=-1)
    capture_variable = StringProperty(name="Variable", default="gun_reload")
    capture_sequence_start_frame = IntProperty(name="Sequence Start", default=1)
    capture_sequence_end_frame = IntProperty(name="Sequence End", default=20)
    capture_start_frame = IntProperty(name="Segment Start", default=1)
    capture_end_frame = IntProperty(name="Segment End", default=20)
    capture_translation = BoolProperty(name="Translation", default=True)
    capture_rotation = BoolProperty(name="Rotation", default=True)
    capture_scaling = BoolProperty(name="Scaling", default=False)
    capture_one_way = BoolProperty(
        name="One-way Sequence",
        description="Set skipReverseMovement for timeline segments such as gun reload animations",
        default=True,
    )
    capture_easing = EnumProperty(
        name="Easing",
        items=ANIMATION_EASING_ITEMS,
        default="LINEAR",
    )


class IV_UL_CollisionGroups(UIList):
    bl_idname = "IV_UL_collision_groups"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            operator = layout.operator(
                "iv_collision.select_group",
                text=item.name,
                emboss=False,
                icon="GROUP",
            )
            operator.index = index
        elif self.layout_type == "GRID":
            operator = layout.operator("iv_collision.select_group", text="", emboss=False, icon="GROUP")
            operator.index = index


class IV_UL_GroupCollisions(UIList):
    bl_idname = "IV_UL_group_collisions"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        obj = item.object
        if obj is not None:
            operator = layout.operator("iv_collision.select_box", text=obj.name, emboss=False, icon="MESH_CUBE")
        else:
            operator = layout.operator("iv_collision.select_box", text="<missing object>", emboss=False, icon="ERROR")
        operator.index = index


class IV_UL_AnimatedObjects(UIList):
    bl_idname = "IV_UL_animated_objects"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        object_icon = "OBJECT_DATA" if item.object is not None else "ERROR"
        layout.label(text=animated_object_display_name(item), icon=object_icon)


class IV_UL_AnimationDefinitions(UIList):
    bl_idname = "IV_UL_animation_definitions"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        label = "%s: %s" % (item.animation_type.lower(), item.variable or "<no variable>")
        layout.label(text=label, icon="ACTION")


class IV_OT_SelectCollisionGroup(Operator):
    bl_idname = "iv_collision.select_group"
    bl_label = "Select Collision Group"
    bl_description = "Select all objects assigned to this collision group"
    bl_options = {"INTERNAL"}

    index = IntProperty()

    def execute(self, context):
        scene = context.scene
        if not 0 <= self.index < len(scene.iv_collision_groups):
            return {"CANCELLED"}
        if scene.iv_collision_groups_index == self.index:
            on_collision_group_index_changed(scene, context)
        else:
            scene.iv_collision_groups_index = self.index
        return {"FINISHED"}


class IV_OT_SelectCollisionBox(Operator):
    bl_idname = "iv_collision.select_box"
    bl_label = "Select Collision Box"
    bl_description = "Select this collision object"
    bl_options = {"INTERNAL"}

    index = IntProperty()

    def execute(self, context):
        group = active_group(context.scene)
        if group is None or not 0 <= self.index < len(group.collisions):
            return {"CANCELLED"}
        if group.collision_index == self.index:
            on_collision_index_changed(group, context)
        else:
            group.collision_index = self.index
        return {"FINISHED"}


class IV_OT_AddCollisionGroup(Operator):
    bl_idname = "iv_collision.add_group"
    bl_label = "Add Collision Group"
    bl_description = "Add a new IV collision group"

    def execute(self, context):
        scene = context.scene
        if not hasattr(scene, "iv_collision_groups"):
            self.report({"ERROR"}, "IV collision group storage is not registered. Disable and re-enable the add-on.")
            return {"CANCELLED"}

        group = scene.iv_collision_groups.add()
        group.name = "Collision Group %d" % len(scene.iv_collision_groups)
        set_default_group_types(group)
        target_index = len(scene.iv_collision_groups) - 1
        if scene.iv_collision_groups_index == target_index:
            on_collision_group_index_changed(scene, context)
        else:
            scene.iv_collision_groups_index = target_index
        if context.screen is not None:
            for area in context.screen.areas:
                area.tag_redraw()
        self.report({"INFO"}, "Created %s. Total groups: %d" % (group.name, len(scene.iv_collision_groups)))
        return {"FINISHED"}


class IV_OT_RemoveCollisionGroup(Operator):
    bl_idname = "iv_collision.remove_group"
    bl_label = "Remove Collision Group"
    bl_description = "Remove the active IV collision group"

    @classmethod
    def poll(cls, context):
        return bool(context.scene.iv_collision_groups)

    def execute(self, context):
        scene = context.scene
        scene.iv_collision_groups.remove(scene.iv_collision_groups_index)
        target_index = max(0, min(scene.iv_collision_groups_index, len(scene.iv_collision_groups) - 1))
        if scene.iv_collision_groups_index == target_index:
            on_collision_group_index_changed(scene, context)
        else:
            scene.iv_collision_groups_index = target_index
        return {"FINISHED"}


class IV_OT_AddCollisionBox(Operator):
    bl_idname = "iv_collision.add_box"
    bl_label = "Add Collision Box"
    bl_description = "Create a wireframe cube and assign it to the active collision group"

    width = FloatProperty(name="Width", default=1.0, min=0.001)
    length = FloatProperty(name="Length", default=1.0, min=0.001)
    height = FloatProperty(name="Height", default=1.0, min=0.001)

    @classmethod
    def poll(cls, context):
        return active_group(context.scene) is not None

    def execute(self, context):
        group = active_group(context.scene)
        obj = make_collision_cube(
            context,
            "collision_box",
            context.scene.cursor_location,
            (self.width, self.length, self.height),
        )
        assign_object_to_group(obj, group)
        group.collision_index = len(group.collisions) - 1
        context.scene.objects.active = obj
        obj.select = True
        return {"FINISHED"}


class IV_OT_AssignSelectedToGroup(Operator):
    bl_idname = "iv_collision.assign_selected"
    bl_label = "Assign Selected"
    bl_description = "Assign selected objects to the active collision group"

    @classmethod
    def poll(cls, context):
        return active_group(context.scene) is not None and bool(context.selected_objects)

    def execute(self, context):
        global _last_selection_signature
        global _selection_sync_in_progress

        scene = context.scene
        group = active_group(context.scene)
        count = 0
        for obj in context.selected_objects:
            count += 1 if assign_object_to_group(obj, group) else 0

        active_object = context.scene.objects.active
        active_group_index = group_index(scene, group)
        active_collision_index = collision_index(group, active_object) if active_object is not None else None
        if active_group_index is not None and active_collision_index is not None:
            _selection_sync_in_progress = True
            try:
                scene.iv_collision_groups_index = active_group_index
                group.collision_index = active_collision_index
                _last_selection_signature = scene_selection_signature(context)
            finally:
                _selection_sync_in_progress = False
        self.report({"INFO"}, "Assigned %d object(s)." % count)
        return {"FINISHED"}


class IV_OT_UnassignSelected(Operator):
    bl_idname = "iv_collision.unassign_selected"
    bl_label = "Unassign Selected"
    bl_description = "Remove selected objects from all IV collision groups"

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def execute(self, context):
        global _last_selection_signature
        global _selection_sync_in_progress

        selected_objects = list(context.selected_objects)
        changed_groups = []
        count = 0
        for group in context.scene.iv_collision_groups:
            group_changed = False
            for obj in selected_objects:
                if remove_object_from_group(obj, group):
                    count += 1
                    group_changed = True
            if group_changed:
                changed_groups.append(group)

        if changed_groups:
            _selection_sync_in_progress = True
            try:
                for group in changed_groups:
                    group.collision_index = -1
                _last_selection_signature = scene_selection_signature(context)
            finally:
                _selection_sync_in_progress = False
        self.report({"INFO"}, "Removed %d assignment(s)." % count)
        return {"FINISHED"}


class IV_OT_RemoveAssignedCollisionBox(Operator):
    bl_idname = "iv_collision.remove_assigned_box"
    bl_label = "Remove Assigned Box"
    bl_description = "Remove the active collision box assignment from the active group"

    @classmethod
    def poll(cls, context):
        group = active_group(context.scene)
        return group is not None and 0 <= group.collision_index < len(group.collisions)

    def execute(self, context):
        group = active_group(context.scene)
        index = max(0, min(group.collision_index, len(group.collisions) - 1))
        obj = group.collisions[index].object
        removed_name = obj.name if obj is not None else "<missing object>"
        group.collisions.remove(index)
        target_index = min(index, len(group.collisions) - 1) if group.collisions else -1
        if group.collision_index == target_index:
            on_collision_index_changed(group, context)
        else:
            group.collision_index = target_index
        self.report({"INFO"}, "Removed %s from %s." % (removed_name, group.name))
        return {"FINISHED"}


class IV_OT_AddAnimatedObject(Operator):
    bl_idname = "iv_animation.add_object"
    bl_label = "Add Animated Object"
    bl_description = "Add the active Blender object to IV animatedObjects"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.object is not None

    def execute(self, context):
        scene = context.scene
        obj = context.object
        existing_index = find_animated_object_index(scene, obj)
        if existing_index is not None:
            scene.iv_animated_objects_index = existing_index
            self.report({"INFO"}, "%s is already an animated object." % obj.name)
            return {"FINISHED"}

        animated_object = scene.iv_animated_objects.add()
        animated_object.object = obj
        animated_object.object_name = obj.name
        if obj.parent is not None:
            for parent_animation in scene.iv_animated_objects:
                if parent_animation.object == obj.parent:
                    animated_object.apply_after = animated_object_export_name(parent_animation)
                    break
        animated_object.capture_sequence_start_frame = scene.frame_start
        animated_object.capture_sequence_end_frame = max(scene.frame_end, scene.frame_current + 1)
        animated_object.capture_start_frame = scene.frame_current
        animated_object.capture_end_frame = animated_object.capture_sequence_end_frame
        scene.iv_animated_objects_index = len(scene.iv_animated_objects) - 1
        return {"FINISHED"}


class IV_OT_UseActiveAnimatedObject(Operator):
    bl_idname = "iv_animation.use_active_object"
    bl_label = "Use Active Object"
    bl_description = "Link the active Blender object and copy its exact name into objectName"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return active_animated_object(context.scene) is not None and context.object is not None

    def execute(self, context):
        animated_object = active_animated_object(context.scene)
        animated_object.object = context.object
        animated_object.object_name = context.object.name
        return {"FINISHED"}


class IV_OT_RemoveAnimatedObject(Operator):
    bl_idname = "iv_animation.remove_object"
    bl_label = "Remove Animated Object"
    bl_description = "Remove the active IV animated object without deleting the Blender object"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(context.scene.iv_animated_objects)

    def execute(self, context):
        scene = context.scene
        index = min(max(scene.iv_animated_objects_index, 0), len(scene.iv_animated_objects) - 1)
        scene.iv_animated_objects.remove(index)
        target_index = min(index, len(scene.iv_animated_objects) - 1)
        if scene.iv_animated_objects_index == target_index:
            on_animated_object_index_changed(scene, context)
        else:
            scene.iv_animated_objects_index = target_index
        return {"FINISHED"}


class IV_OT_AddAnimationDefinition(Operator):
    bl_idname = "iv_animation.add_definition"
    bl_label = "Add Animation"
    bl_description = "Append an IV animation operation; list order is significant"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return active_animated_object(context.scene) is not None

    def execute(self, context):
        animated_object = active_animated_object(context.scene)
        animated_object.animations_defined = True
        animation = animated_object.animations.add()
        animation.variable = animated_object.capture_variable
        animated_object.animation_index = len(animated_object.animations) - 1
        return {"FINISHED"}


class IV_OT_DuplicateAnimationDefinition(Operator):
    bl_idname = "iv_animation.duplicate_definition"
    bl_label = "Duplicate Animation"
    bl_description = "Duplicate the active animation operation"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return active_animation_definition(context.scene) is not None

    def execute(self, context):
        animated_object = active_animated_object(context.scene)
        source = active_animation_definition(context.scene)
        duplicate = animated_object.animations.add()
        apply_animation_definition_data(duplicate, serialize_animation_definition(source))
        animated_object.animation_index = len(animated_object.animations) - 1
        return {"FINISHED"}


class IV_OT_RemoveAnimationDefinition(Operator):
    bl_idname = "iv_animation.remove_definition"
    bl_label = "Remove Animation"
    bl_description = "Remove the active animation operation"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return active_animation_definition(context.scene) is not None

    def execute(self, context):
        animated_object = active_animated_object(context.scene)
        index = min(max(animated_object.animation_index, 0), len(animated_object.animations) - 1)
        animated_object.animations.remove(index)
        animated_object.animation_index = min(index, len(animated_object.animations) - 1)
        return {"FINISHED"}


class IV_OT_MoveAnimationDefinition(Operator):
    bl_idname = "iv_animation.move_definition"
    bl_label = "Move Animation"
    bl_description = "Move the active animation because IV evaluates operations in list order"
    bl_options = {"REGISTER", "UNDO"}

    direction = EnumProperty(
        items=[("UP", "Up", ""), ("DOWN", "Down", "")],
        default="UP",
    )

    @classmethod
    def poll(cls, context):
        return active_animation_definition(context.scene) is not None

    def execute(self, context):
        animated_object = active_animated_object(context.scene)
        source_index = min(max(animated_object.animation_index, 0), len(animated_object.animations) - 1)
        offset = -1 if self.direction == "UP" else 1
        target_index = min(max(source_index + offset, 0), len(animated_object.animations) - 1)
        if target_index != source_index:
            animated_object.animations.move(source_index, target_index)
            animated_object.animation_index = target_index
        return {"FINISHED"}


class IV_OT_NewAnimationAction(Operator):
    bl_idname = "iv_animation.new_action"
    bl_label = "Create IV Action"
    bl_description = "Create a Blender Action with rest keys at the sequence boundaries and set the scene to 20 FPS"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        animated_object = active_animated_object(context.scene)
        return animated_object is not None and animated_object.object is not None

    def invoke(self, context, event):
        animated_object = active_animated_object(context.scene)
        animation_data = getattr(animated_object.object, "animation_data", None)
        if animation_data is not None and animation_data.action is not None:
            return context.window_manager.invoke_confirm(self, event)
        return self.execute(context)

    def execute(self, context):
        scene = context.scene
        animated_object = active_animated_object(scene)
        obj = animated_object.object
        if animated_object.capture_sequence_end_frame <= animated_object.capture_sequence_start_frame:
            self.report({"ERROR"}, "Sequence End must be greater than Sequence Start.")
            return {"CANCELLED"}
        scene.render.fps = 20
        scene.render.fps_base = 1.0
        action_name = "IV_%s_%s" % (obj.name, animated_object.capture_variable or "animation")
        action = bpy.data.actions.new(action_name)
        obj.animation_data_create()
        obj.animation_data.action = action
        original_frame = scene.frame_current
        try:
            scene.frame_set(animated_object.capture_sequence_start_frame)
            insert_transform_keyframe(obj, animated_object.capture_sequence_start_frame)
            scene.frame_set(animated_object.capture_sequence_end_frame)
            insert_transform_keyframe(obj, animated_object.capture_sequence_end_frame)
        finally:
            scene.frame_set(original_frame)
        self.report({"INFO"}, "Created %s at 20 FPS." % action.name)
        return {"FINISHED"}


class IV_OT_InsertAnimationKey(Operator):
    bl_idname = "iv_animation.insert_key"
    bl_label = "Insert Transform Key"
    bl_description = "Insert location, rotation, and scale keys at the current frame"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        animated_object = active_animated_object(context.scene)
        return animated_object is not None and animated_object.object is not None

    def execute(self, context):
        animated_object = active_animated_object(context.scene)
        obj = animated_object.object
        if obj.animation_data is None or obj.animation_data.action is None:
            self.report({"ERROR"}, "Create or assign a Blender Action first.")
            return {"CANCELLED"}
        insert_transform_keyframe(obj, context.scene.frame_current)
        return {"FINISHED"}


class IV_OT_SetAnimationFPS(Operator):
    bl_idname = "iv_animation.set_fps"
    bl_label = "Set 20 FPS"
    bl_description = "Set one Blender frame equal to one IV tick"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        context.scene.render.fps = 20
        context.scene.render.fps_base = 1.0
        return {"FINISHED"}


class IV_OT_SetAnimationPivot(Operator):
    bl_idname = "iv_animation.set_pivot"
    bl_label = "Set Animation Pivot"
    bl_options = {"REGISTER", "UNDO"}

    source = EnumProperty(
        items=[("ORIGIN", "Object Origin", ""), ("CURSOR", "3D Cursor", "")],
        default="ORIGIN",
    )

    @classmethod
    def poll(cls, context):
        return active_animation_definition(context.scene) is not None

    def execute(self, context):
        animation = active_animation_definition(context.scene)
        animated_object = active_animated_object(context.scene)
        if self.source == "CURSOR":
            position = context.scene.cursor_location
        elif animated_object.object is not None:
            position = animated_object.object.matrix_world.to_translation()
        else:
            self.report({"ERROR"}, "The animated object is not linked to a Blender object.")
            return {"CANCELLED"}
        animation.center_point = blender_to_iv_position(position)
        return {"FINISHED"}


def append_captured_animation(
    animated_object,
    animation_type,
    axis,
    center_point,
    offset,
    duration,
    forwards_delay,
    reverse_delay,
):
    animated_object.animations_defined = True
    animation = animated_object.animations.add()
    animation.animation_type = animation_type
    animation.variable = animated_object.capture_variable
    animation.axis = axis
    animation.center_point = center_point
    animation.offset = offset
    animation.duration = duration
    animation.forwards_delay = forwards_delay
    animation.forwards_easing = animated_object.capture_easing
    animation.skip_reverse_movement = animated_object.capture_one_way
    if not animated_object.capture_one_way:
        animation.reverse_delay = reverse_delay
        animation.reverse_easing = animated_object.capture_easing
    animated_object.animation_index = len(animated_object.animations) - 1


class IV_OT_CaptureAnimationSegment(Operator):
    bl_idname = "iv_animation.capture_segment"
    bl_label = "Capture Timeline Segment"
    bl_description = "Convert the start/end Blender poses into incremental IV animation operations"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        animated_object = active_animated_object(context.scene)
        return animated_object is not None and animated_object.object is not None

    def execute(self, context):
        scene = context.scene
        animated_object = active_animated_object(scene)
        obj = animated_object.object
        if not animated_object.capture_variable:
            self.report({"ERROR"}, "Variable cannot be empty.")
            return {"CANCELLED"}
        hierarchy_error = animation_capture_hierarchy_error(scene, animated_object)
        if hierarchy_error is not None:
            self.report({"ERROR"}, hierarchy_error)
            return {"CANCELLED"}
        sequence_start_frame = animated_object.capture_sequence_start_frame
        sequence_end_frame = animated_object.capture_sequence_end_frame
        start_frame = animated_object.capture_start_frame
        end_frame = animated_object.capture_end_frame
        if sequence_end_frame <= sequence_start_frame:
            self.report({"ERROR"}, "Sequence End must be greater than Sequence Start.")
            return {"CANCELLED"}
        if not sequence_start_frame <= start_frame < end_frame <= sequence_end_frame:
            self.report({"ERROR"}, "The segment must be inside the sequence frame range.")
            return {"CANCELLED"}

        original_frame = scene.frame_current
        sampling_error = None
        try:
            scene.frame_set(sequence_start_frame)
            base_matrix = obj.matrix_world.copy()
            scene.frame_set(start_frame)
            start_matrix = animated_object_pose_matrix(scene, animated_object)
            scene.frame_set(end_frame)
            end_matrix = animated_object_pose_matrix(scene, animated_object)
        except Exception as error:
            sampling_error = error
        finally:
            scene.frame_set(original_frame)
        if sampling_error is not None:
            self.report({"ERROR"}, "Could not sample the segment: %s" % sampling_error)
            return {"CANCELLED"}

        duration = max(1, frame_delta_to_ticks(scene, end_frame - start_frame))
        forwards_delay = frame_delta_to_ticks(scene, start_frame - sequence_start_frame)
        sequence_duration = frame_delta_to_ticks(scene, sequence_end_frame - sequence_start_frame)
        reverse_delay = max(0, sequence_duration - forwards_delay - duration)
        center_point = blender_to_iv_position(base_matrix.to_translation())
        operations = []
        warnings = []

        if animated_object.capture_translation:
            axis = translation_delta_to_iv_axis(start_matrix, end_matrix, base_matrix)
            if any(abs(value) > ROTATION_EPSILON for value in axis):
                operations.append(("TRANSLATION", axis, (0.0, 0.0, 0.0), 0.0))

        if animated_object.capture_rotation:
            if not all(matrix_has_uniform_scale(matrix) for matrix in (base_matrix, start_matrix, end_matrix)):
                warnings.append("apply non-uniform or negative scale before capturing rotation")
            else:
                axis = rotation_delta_to_iv_axis(start_matrix, end_matrix, base_matrix)
                if any(abs(value) > ROTATION_EPSILON for value in axis):
                    operations.append(("ROTATION", axis, center_point, 0.0))

        if animated_object.capture_scaling:
            scaling = scaling_capture_values(start_matrix, end_matrix, base_matrix)
            if scaling is None:
                warnings.append("the scaling axes cannot be represented by one IV scaling operation")
            else:
                axis, offset = scaling
                if any(abs(value) > ROTATION_EPSILON for value in axis):
                    operations.append(("SCALING", axis, center_point, offset))

        if not operations:
            message = "No supported transform change was found between the frames."
            if warnings:
                message += " " + "; ".join(warnings)
            self.report({"WARNING"}, message)
            return {"CANCELLED"}
        for animation_type, axis, operation_center, offset in operations:
            append_captured_animation(
                animated_object,
                animation_type,
                axis,
                operation_center,
                offset,
                duration,
                forwards_delay,
                reverse_delay,
            )
        if warnings:
            self.report({"WARNING"}, "; ".join(warnings))
        else:
            self.report(
                {"INFO"},
                "Added %d IV operation(s), delay %d, duration %d ticks."
                % (len(operations), forwards_delay, duration),
            )
        return {"FINISHED"}


class IV_OT_BakeAnimationTimeline(Operator):
    bl_idname = "iv_animation.bake_timeline"
    bl_label = "Bake Timeline to IV"
    bl_description = "Sample every 20 FPS frame as an incremental one-tick IV sequence"
    bl_options = {"REGISTER", "UNDO"}

    replace_variable = BoolProperty(
        name="Replace Transform Operations",
        description="Remove existing translation, rotation, and scaling operations with the exact same variable",
        default=False,
    )

    @classmethod
    def poll(cls, context):
        animated_object = active_animated_object(context.scene)
        return animated_object is not None and animated_object.object is not None

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        animated_object = active_animated_object(context.scene)
        self.layout.label(
            text="Frames %d-%d, variable: %s" % (
                animated_object.capture_sequence_start_frame,
                animated_object.capture_sequence_end_frame,
                animated_object.capture_variable or "<empty>",
            )
        )
        self.layout.prop(self, "replace_variable")

    def execute(self, context):
        scene = context.scene
        animated_object = active_animated_object(scene)
        obj = animated_object.object
        if not animated_object.capture_variable:
            self.report({"ERROR"}, "Variable cannot be empty.")
            return {"CANCELLED"}
        hierarchy_error = animation_capture_hierarchy_error(scene, animated_object)
        if hierarchy_error is not None:
            self.report({"ERROR"}, hierarchy_error)
            return {"CANCELLED"}
        fps_base = scene.render.fps_base if scene.render.fps_base else 1.0
        if abs(scene.render.fps / fps_base - 20.0) > ROTATION_EPSILON:
            self.report({"ERROR"}, "Bake Timeline requires 20 FPS so one frame equals one IV tick.")
            return {"CANCELLED"}
        start_frame = animated_object.capture_sequence_start_frame
        end_frame = animated_object.capture_sequence_end_frame
        if end_frame <= start_frame:
            self.report({"ERROR"}, "Sequence End must be greater than Sequence Start.")
            return {"CANCELLED"}

        original_frame = scene.frame_current
        operations = []
        scaling_warning = False
        rotation_warning = False
        sampling_error = None
        try:
            scene.frame_set(start_frame)
            base_matrix = obj.matrix_world.copy()
            start_matrix = animated_object_pose_matrix(scene, animated_object)
            center_point = blender_to_iv_position(base_matrix.to_translation())
            rotation_supported = matrix_has_uniform_scale(base_matrix)
            for frame in range(start_frame, end_frame):
                scene.frame_set(frame + 1)
                end_matrix = animated_object_pose_matrix(scene, animated_object)
                forwards_delay = frame - start_frame
                reverse_delay = end_frame - start_frame - forwards_delay - 1

                if animated_object.capture_translation:
                    axis = translation_delta_to_iv_axis(start_matrix, end_matrix, base_matrix)
                    if any(abs(value) > ROTATION_EPSILON for value in axis):
                        operations.append((
                            "TRANSLATION",
                            axis,
                            (0.0, 0.0, 0.0),
                            0.0,
                            forwards_delay,
                            reverse_delay,
                        ))

                if animated_object.capture_rotation:
                    if rotation_supported and matrix_has_uniform_scale(start_matrix) and matrix_has_uniform_scale(end_matrix):
                        axis = rotation_delta_to_iv_axis(start_matrix, end_matrix, base_matrix)
                        if any(abs(value) > ROTATION_EPSILON for value in axis):
                            operations.append((
                                "ROTATION",
                                axis,
                                center_point,
                                0.0,
                                forwards_delay,
                                reverse_delay,
                            ))
                    else:
                        rotation_warning = True

                if animated_object.capture_scaling:
                    scaling = scaling_capture_values(start_matrix, end_matrix, base_matrix)
                    if scaling is None:
                        scaling_warning = True
                    else:
                        axis, offset = scaling
                        if any(abs(value) > ROTATION_EPSILON for value in axis):
                            operations.append((
                                "SCALING",
                                axis,
                                center_point,
                                offset,
                                forwards_delay,
                                reverse_delay,
                            ))
                start_matrix = end_matrix
        except Exception as error:
            sampling_error = error
        finally:
            scene.frame_set(original_frame)

        if sampling_error is not None:
            self.report({"ERROR"}, "Could not sample the timeline: %s" % sampling_error)
            return {"CANCELLED"}
        if not operations:
            message = "The timeline contains no supported transform changes."
            if rotation_warning:
                message += " Apply non-uniform or negative scale before capturing rotation."
            self.report({"WARNING"}, message)
            return {"CANCELLED"}
        if self.replace_variable and (rotation_warning or scaling_warning):
            skipped_channels = []
            if rotation_warning:
                skipped_channels.append("rotation")
            if scaling_warning:
                skipped_channels.append("scaling")
            self.report(
                {"ERROR"},
                "Replace cancelled because the bake would omit %s. Disable that channel or make it representable in IV."
                % " and ".join(skipped_channels),
            )
            return {"CANCELLED"}

        insertion_index = None
        if self.replace_variable:
            replacement_indices = [
                index
                for index, animation in enumerate(animated_object.animations)
                if animation.variable == animated_object.capture_variable
                and animation.animation_type in {"TRANSLATION", "ROTATION", "SCALING"}
            ]
            if replacement_indices:
                insertion_index = replacement_indices[0]
            for index in reversed(replacement_indices):
                animated_object.animations.remove(index)
        for operation_index, operation in enumerate(operations):
            animation_type, axis, operation_center, offset, forwards_delay, reverse_delay = operation
            append_captured_animation(
                animated_object,
                animation_type,
                axis,
                operation_center,
                offset,
                1,
                forwards_delay,
                reverse_delay,
            )
            if insertion_index is not None:
                source_index = len(animated_object.animations) - 1
                target_index = min(insertion_index + operation_index, source_index)
                if target_index != source_index:
                    animated_object.animations.move(source_index, target_index)
                animated_object.animation_index = target_index

        warnings = []
        if scaling_warning:
            warnings.append("skipped scaling segments whose axes IV cannot represent")
        if rotation_warning:
            warnings.append("skipped rotation while scale was non-uniform or negative")
        if warnings:
            self.report({"WARNING"}, "Baked transforms, but %s." % "; ".join(warnings))
        else:
            self.report({"INFO"}, "Baked %d one-tick IV operation(s)." % len(operations))
        return {"FINISHED"}


class IV_OT_ExportAnimatedObjects(Operator, ExportHelper):
    bl_idname = "iv_animation.export_objects"
    bl_label = "Export IV Animated Objects"
    bl_description = "Export an animatedObjects JSON snippet"

    filename_ext = ".json"
    filter_glob = StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context):
        unnamed_count = sum(
            1 for item in context.scene.iv_animated_objects if not animated_object_export_name(item)
        )
        if unnamed_count:
            self.report({"ERROR"}, "%d animated object(s) have an empty objectName." % unnamed_count)
            return {"CANCELLED"}
        apply_after_cycle = find_apply_after_cycle(context.scene.iv_animated_objects)
        if apply_after_cycle is not None:
            self.report({"ERROR"}, "applyAfter cycle: %s" % " -> ".join(apply_after_cycle))
            return {"CANCELLED"}

        animated_objects = []
        for item in context.scene.iv_animated_objects:
            object_data = {"objectName": animated_object_export_name(item)}
            if item.animations_defined or item.animations:
                object_data["animations"] = [
                    serialize_animation_definition(animation) for animation in item.animations
                ]
            if item.apply_after:
                object_data["applyAfter"] = item.apply_after
            if item.blended_animations:
                object_data["blendedAnimations"] = True
            animated_objects.append(object_data)

        with open(self.filepath, "w", encoding="utf-8") as handle:
            json.dump({"animatedObjects": animated_objects}, handle, indent=2)
            handle.write("\n")
        self.report({"INFO"}, "Exported %d animated object(s)." % len(animated_objects))
        return {"FINISHED"}


class IV_OT_ImportAnimatedObjects(Operator, ImportHelper):
    bl_idname = "iv_animation.import_objects"
    bl_label = "Import IV Animated Objects"
    bl_description = "Import animatedObjects from a snippet or a complete pack JSON"

    filename_ext = ".json"
    filter_glob = StringProperty(default="*.json", options={"HIDDEN"})
    replace_existing = BoolProperty(name="Replace Existing Animated Objects", default=True)
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            parsed_objects = parse_animated_objects_document(load_json_document(self.filepath))
        except (OSError, ValueError, TypeError) as error:
            self.report({"ERROR"}, "Could not import animatedObjects: %s" % error)
            return {"CANCELLED"}

        scene = context.scene
        original_count = len(scene.iv_animated_objects)
        try:
            for object_data in parsed_objects:
                animated_object = scene.iv_animated_objects.add()
                animated_object.object_name = object_data["object_name"]
                animated_object.object = bpy.data.objects.get(animated_object.object_name)
                animated_object.apply_after = object_data["apply_after"]
                animated_object.blended_animations = object_data["blended_animations"]
                animated_object.animations_defined = object_data["animations_defined"]
                animated_object.capture_sequence_start_frame = scene.frame_start
                animated_object.capture_sequence_end_frame = scene.frame_end
                animated_object.capture_start_frame = scene.frame_start
                animated_object.capture_end_frame = scene.frame_end
                for animation_data in object_data["animations"]:
                    animation = animated_object.animations.add()
                    apply_normalized_animation_definition_data(animation, animation_data)
                animated_object.animation_index = 0 if animated_object.animations else -1
        except Exception as error:
            for index in range(len(scene.iv_animated_objects) - 1, original_count - 1, -1):
                scene.iv_animated_objects.remove(index)
            self.report({"ERROR"}, "Could not store imported animatedObjects: %s" % error)
            return {"CANCELLED"}

        if self.replace_existing:
            for index in range(original_count - 1, -1, -1):
                scene.iv_animated_objects.remove(index)
        target_index = len(scene.iv_animated_objects) - 1
        if scene.iv_animated_objects_index == target_index:
            on_animated_object_index_changed(scene, context)
        else:
            scene.iv_animated_objects_index = target_index
        self.report({"INFO"}, "Imported %d animated object(s)." % len(parsed_objects))
        return {"FINISHED"}


class IV_OT_ExportCollisionGroups(Operator, ExportHelper):
    bl_idname = "iv_collision.export_groups"
    bl_label = "Export IV Collision Groups"
    bl_description = "Export scene collision groups to an IV JSON snippet"

    filename_ext = ".json"
    filter_glob = StringProperty(default="*.json", options={"HIDDEN"})
    selected_only = BoolProperty(name="Selected Objects Only", default=False)

    def draw(self, context):
        self.layout.prop(self, "selected_only")
        self.layout.prop(context.scene, "iv_collision_forward_axis")

    def execute(self, context):
        collision_groups = []
        for group in context.scene.iv_collision_groups:
            group_data = self.serialize_group(context, group)
            if group_data is not None:
                collision_groups.append(group_data)

        with open(self.filepath, "w", encoding="utf-8") as handle:
            json.dump({"collisionGroups": collision_groups}, handle, indent=2)
            handle.write("\n")

        self.report({"INFO"}, "Exported %d collision group(s)." % len(collision_groups))
        return {"FINISHED"}

    def serialize_group(self, context, group):
        collision_objects = [item.object for item in group.collisions if item.object is not None]
        if self.selected_only:
            selected = set(context.selected_objects)
            collision_objects = [obj for obj in collision_objects if obj in selected]
        if not collision_objects:
            return None

        group_data = {"name": group.name}
        if group.is_obb:
            group_data["isOBB"] = True
        group_data["collisionTypes"] = collision_types_for_group(group)
        add_number_if_set(group_data, "armorThickness", group.armor_thickness)
        add_number_if_set(group_data, "heatArmorThickness", group.heat_armor_thickness)
        if group.volumetric_armor:
            group_data["volumetricArmor"] = True
        add_number_if_set(group_data, "explosionResistance", group.explosion_resistance)
        add_number_if_set(group_data, "damageMultiplier", group.damage_multiplier)
        add_number_if_set(group_data, "forwardsDamageMultiplier", group.forwards_damage_multiplier)
        add_number_if_set(group_data, "externalEntityDamage", group.external_entity_damage)
        add_number_if_set(group_data, "internalEntityDamage", group.internal_entity_damage)
        if group.health > 0:
            group_data["health"] = group.health
        if group.apply_after:
            group_data["applyAfter"] = group.apply_after

        group_data["collisions"] = []
        for obj in collision_objects:
            group_data["collisions"].append(self.serialize_box(obj, group.is_obb, context.scene.iv_collision_forward_axis))
        return group_data

    def serialize_box(self, obj, is_obb_group, forward_axis="NEGATIVE_Z"):
        if obj.mode == "EDIT":
            obj.update_from_editmode()
        settings = obj.iv_collision_box
        if is_obb_group:
            dimensions, rot = get_collision_box_export_transform(obj, forward_axis)
        else:
            dimensions = get_object_local_dimensions(obj)
            rot = None
        width = round_iv(dimensions[0])
        length = round_iv(dimensions[1])
        height = round_iv(dimensions[2])
        box_data = {
            "pos": blender_to_iv_position(obj.matrix_world.to_translation(), forward_axis),
        }
        if is_obb_group:
            box_data["rot"] = [float(value) for value in rot]

        box_data["width"] = width
        if abs(length - width) > ROTATION_EPSILON or is_obb_group:
            box_data["length"] = length
        box_data["height"] = height

        if settings.collides_with_liquids:
            box_data["collidesWithLiquids"] = True
        if settings.variable_name:
            box_data["variableName"] = settings.variable_name
            box_data["variableType"] = settings.variable_type
            box_data["variableValue"] = round_iv(settings.variable_value)
            if abs(settings.clamp_min) > ROTATION_EPSILON:
                box_data["clampMin"] = round_iv(settings.clamp_min)
            if abs(settings.clamp_max) > ROTATION_EPSILON:
                box_data["clampMax"] = round_iv(settings.clamp_max)
        return box_data


class IV_OT_ImportCollisionGroups(Operator, ImportHelper):
    bl_idname = "iv_collision.import_groups"
    bl_label = "Import IV Collision Groups"
    bl_description = "Import IV collisionGroups from JSON"

    filename_ext = ".json"
    filter_glob = StringProperty(default="*.json", options={"HIDDEN"})
    replace_existing = BoolProperty(name="Replace Existing Groups", default=True)

    def execute(self, context):
        with open(self.filepath, "r", encoding="utf-8") as handle:
            data = json.load(handle)

        collision_groups = data.get("collisionGroups")
        if not isinstance(collision_groups, list):
            self.report({"ERROR"}, "No collisionGroups array found.")
            return {"CANCELLED"}

        scene = context.scene
        if self.replace_existing:
            while len(scene.iv_collision_groups) > 0:
                scene.iv_collision_groups.remove(len(scene.iv_collision_groups) - 1)

        for group_data in collision_groups:
            group = scene.iv_collision_groups.add()
            default_name = "Collision Group %d" % len(scene.iv_collision_groups)
            group_name = group_data.get("name")
            group.name = str(group_name) if group_name is not None else default_name
            apply_collision_types_to_group(group, group_data.get("collisionTypes", []))
            group.is_obb = bool(group_data.get("isOBB", False))
            group.armor_thickness = float(group_data.get("armorThickness", 0.0))
            group.heat_armor_thickness = float(group_data.get("heatArmorThickness", 0.0))
            group.volumetric_armor = bool(group_data.get("volumetricArmor", False))
            group.explosion_resistance = float(group_data.get("explosionResistance", 0.0))
            group.damage_multiplier = float(group_data.get("damageMultiplier", 0.0))
            group.forwards_damage_multiplier = float(group_data.get("forwardsDamageMultiplier", 0.0))
            group.external_entity_damage = float(group_data.get("externalEntityDamage", 0.0))
            group.internal_entity_damage = float(group_data.get("internalEntityDamage", 0.0))
            group.health = int(group_data.get("health", 0))
            group.apply_after = str(group_data.get("applyAfter", ""))

            for index, box_data in enumerate(group_data.get("collisions", []), start=1):
                obj = self.create_box_from_data(context, group, box_data, index)
                assign_object_to_group(obj, group)
        target_index = max(0, len(scene.iv_collision_groups) - 1)
        if scene.iv_collision_groups_index == target_index:
            on_collision_group_index_changed(scene, context)
        else:
            scene.iv_collision_groups_index = target_index
        self.report({"INFO"}, "Imported %d collision group(s)." % len(collision_groups))
        return {"FINISHED"}

    def create_box_from_data(self, context, group, box_data, index):
        pos = iv_to_blender_position(box_data.get("pos", [0, 0, 0]))
        width = float(box_data.get("width", 1.0))
        length = float(box_data.get("length", width))
        height = float(box_data.get("height", 1.0))
        rotation = iv_angles_to_blender_euler(box_data.get("rot", [0, 0, 0])) if group.is_obb else (0.0, 0.0, 0.0)
        obj = make_collision_cube(
            context,
            "collision_%02d_%s" % (index, group.name.replace(" ", "_")),
            pos,
            (width, length, height),
            rotation,
        )
        settings = obj.iv_collision_box
        settings.collides_with_liquids = bool(box_data.get("collidesWithLiquids", False))
        settings.variable_name = str(box_data.get("variableName", ""))
        settings.variable_type = str(box_data.get("variableType", "toggle"))
        settings.variable_value = float(box_data.get("variableValue", 0.0))
        settings.clamp_min = float(box_data.get("clampMin", 0.0))
        settings.clamp_max = float(box_data.get("clampMax", 0.0))
        return obj


def draw_group_settings(layout, group, include_name=False):
    if include_name:
        layout.prop(group, "name", text="Active Group")
    layout.prop(group, "is_obb")

    type_box = layout.box()
    type_box.label(text="Collision Types")
    row = type_box.row(align=True)
    row.prop(group, "type_attack", toggle=True)
    row.prop(group, "type_bullet", toggle=True)
    row.prop(group, "type_vehicle", toggle=True)
    row.prop(group, "type_click", toggle=True)
    row = type_box.row(align=True)
    row.prop(group, "type_block", toggle=True)
    row.prop(group, "type_entity", toggle=True)
    row.prop(group, "type_effector", toggle=True)

    values = layout.box()
    values.label(text="Group Values")
    row = values.row(align=True)
    row.prop(group, "armor_thickness")
    row.prop(group, "heat_armor_thickness")
    values.prop(group, "volumetric_armor")
    row = values.row(align=True)
    row.prop(group, "explosion_resistance")
    row.prop(group, "health")
    row = values.row(align=True)
    row.prop(group, "damage_multiplier")
    row.prop(group, "forwards_damage_multiplier")
    row = values.row(align=True)
    row.prop(group, "external_entity_damage")
    row.prop(group, "internal_entity_damage")
    values.prop(group, "apply_after")


def draw_box_export_preview(layout, obj, forward_axis="NEGATIVE_Z"):
    dimensions, rot = get_collision_box_export_transform(obj, forward_axis)
    width = round_iv(dimensions[0])
    length = round_iv(dimensions[1])
    height = round_iv(dimensions[2])
    preview = layout.box()
    preview.label(text="Export Preview")
    preview.label(text="pos: %s" % format_iv_values(blender_to_iv_position(obj.matrix_world.to_translation(), forward_axis)))
    preview.label(text="rot: %s" % format_iv_values(rot))
    row = preview.row(align=True)
    row.label(text="width: %s" % width)
    row.label(text="length: %s" % length)
    row.label(text="height: %s" % height)


def draw_collision_box_settings(layout, obj, forward_axis="NEGATIVE_Z"):
    settings = obj.iv_collision_box
    draw_box_export_preview(layout, obj, forward_axis)
    layout.prop(settings, "collides_with_liquids")
    layout.label(text="Action Variables")
    box = layout.box()
    box.prop(settings, "variable_name")
    row = box.row(align=True)
    row.prop(settings, "variable_type")
    row.prop(settings, "variable_value")
    row = box.row(align=True)
    row.prop(settings, "clamp_min")
    row.prop(settings, "clamp_max")


def draw_animation_definition_settings(layout, animation):
    layout.prop(animation, "animation_type")
    layout.prop(animation, "variable")
    if animation.animation_type in {"ROTATION", "SCALING"}:
        layout.prop(animation, "center_point")
        row = layout.row(align=True)
        origin_operator = row.operator("iv_animation.set_pivot", text="From Origin")
        origin_operator.source = "ORIGIN"
        cursor_operator = row.operator("iv_animation.set_pivot", text="From Cursor")
        cursor_operator.source = "CURSOR"
    if animation.animation_type in {"TRANSLATION", "ROTATION", "SCALING"}:
        layout.prop(animation, "axis")

    values = layout.box()
    values.label(text="Variable Mapping")
    values.prop(animation, "offset")
    row = values.row(align=True)
    row.prop(animation, "clamp_min")
    row.prop(animation, "clamp_max")
    row = values.row(align=True)
    row.prop(animation, "absolute")
    row.prop(animation, "invert")

    timing = layout.box()
    timing.label(text="Timing (IV ticks)")
    timing.prop(animation, "duration")
    row = timing.row(align=True)
    row.prop(animation, "forwards_delay")
    row.prop(animation, "reverse_delay")
    timing.prop(animation, "forwards_easing")
    timing.prop(animation, "reverse_easing")
    row = timing.row(align=True)
    row.prop(animation, "skip_forwards_movement")
    row.prop(animation, "skip_reverse_movement")

    sounds = layout.box()
    sounds.label(text="Sounds")
    sounds.prop(animation, "forwards_start_sound")
    sounds.prop(animation, "forwards_end_sound")
    sounds.prop(animation, "reverse_start_sound")
    sounds.prop(animation, "reverse_end_sound")


class IV_PT_View3DCollisionTools(Panel):
    bl_idname = "IV_PT_view3d_collision_tools"
    bl_label = "IV Collisions"
    bl_space_type = "VIEW_3D"
    bl_region_type = "TOOLS"
    bl_category = "IV Collisions"

    def draw(self, context):
        sync_panel_selection_from_scene(context)
        layout = self.layout
        scene = context.scene
        sync_animated_object_from_scene(context)
        layout.prop(scene, "iv_collision_forward_axis")
        row = layout.row(align=True)
        row.operator("iv_collision.import_groups", icon="IMPORT")
        row.operator("iv_collision.export_groups", icon="EXPORT")

        layout.separator()
        row = layout.row()
        row.template_list("IV_UL_collision_groups", "", scene, "iv_collision_groups", scene, "iv_collision_groups_index", rows=3)
        buttons = row.column(align=True)
        buttons.operator("iv_collision.add_group", icon="ZOOMIN", text="")
        buttons.operator("iv_collision.remove_group", icon="ZOOMOUT", text="")

        group = active_group(scene)
        if group is not None:
            draw_group_settings(layout, group, include_name=True)
            row = layout.row()
            row.template_list("IV_UL_group_collisions", "", group, "collisions", group, "collision_index", rows=3)
            buttons = row.column(align=True)
            buttons.operator("iv_collision.remove_assigned_box", icon="ZOOMOUT", text="")
        else:
            layout.label(text="No collision groups")

        layout.operator("iv_collision.add_box", icon="MESH_CUBE")
        layout.operator("iv_collision.assign_selected", icon="ZOOMIN")
        layout.operator("iv_collision.unassign_selected", icon="ZOOMOUT")

        if object_is_assigned_to_group(scene, context.object):
            layout.separator()
            box = layout.box()
            box.label(text="Active Collision: %s" % context.object.name, icon="MESH_CUBE")
            draw_collision_box_settings(box, context.object, scene.iv_collision_forward_axis)
        elif context.object is not None:
            layout.separator()
            layout.label(text="Active object is not assigned")
            layout.label(text="to a collision group")


class IV_PT_View3DAnimationTools(Panel):
    bl_idname = "IV_PT_view3d_animation_tools"
    bl_label = "IV Animations"
    bl_space_type = "VIEW_3D"
    bl_region_type = "TOOLS"
    bl_category = "IV Animations"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        sync_animated_object_from_scene(context)
        row = layout.row(align=True)
        row.operator("iv_animation.import_objects", icon="IMPORT")
        row.operator("iv_animation.export_objects", icon="EXPORT")

        layout.separator()
        row = layout.row()
        row.template_list(
            "IV_UL_animated_objects",
            "",
            scene,
            "iv_animated_objects",
            scene,
            "iv_animated_objects_index",
            rows=4,
        )
        buttons = row.column(align=True)
        buttons.operator("iv_animation.add_object", icon="ZOOMIN", text="")
        buttons.operator("iv_animation.remove_object", icon="ZOOMOUT", text="")

        animated_object = active_animated_object(scene)
        if animated_object is None:
            layout.label(text="Select an object and add it", icon="INFO")
            return

        object_box = layout.box()
        object_box.label(text="Animated Object")
        object_box.prop(animated_object, "object")
        if animated_object.object is None:
            object_box.prop(animated_object, "object_name")
        else:
            object_box.label(text="objectName: %s" % animated_object.object.name)
        object_box.operator("iv_animation.use_active_object")
        object_box.prop(animated_object, "apply_after")
        object_box.prop(animated_object, "blended_animations")
        animations_list_row = object_box.row()
        animations_list_row.enabled = not animated_object.animations
        animations_list_row.prop(animated_object, "animations_defined")

        object_name = animated_object_export_name(animated_object)
        names = [animated_object_export_name(item) for item in scene.iv_animated_objects]
        if not object_name:
            object_box.label(text="objectName is required for export", icon="ERROR")
        if object_name and names.count(object_name) > 1:
            object_box.label(text="Warning: duplicate objectName; later definitions override earlier ones", icon="INFO")
        if (
            animated_object.apply_after
            and not animated_object.animations_defined
            and not animated_object.animations
        ):
            object_box.label(text="This applyAfter is inactive without an exported animations list", icon="INFO")
        if (
            animated_object.apply_after == object_name
            and animated_object.apply_after
            and (animated_object.animations_defined or animated_object.animations)
        ):
            object_box.label(text="applyAfter cannot reference itself", icon="ERROR")
        elif animated_object.apply_after and animated_object.apply_after not in names:
            object_box.label(text="Warning: applyAfter target is not in this list", icon="INFO")
        elif animated_object.apply_after:
            apply_after_target = linked_apply_after_animated_object(scene, animated_object)
            if (
                apply_after_target is not None
                and not apply_after_target.animations_defined
                and not apply_after_target.animations
            ):
                object_box.label(text="Enable the animations list on the applyAfter target", icon="INFO")
            elif apply_after_target is not None and apply_after_target.object is None:
                object_box.label(text="Link the applyAfter target to capture its relative motion", icon="INFO")
        apply_after_cycle = find_apply_after_cycle(scene.iv_animated_objects)
        if apply_after_cycle is not None and object_name in apply_after_cycle:
            object_box.label(text="applyAfter cycle: %s" % " -> ".join(apply_after_cycle), icon="ERROR")

        capture = layout.box()
        capture.label(text="Blender Timeline Capture")
        if animated_object.object is None:
            capture.label(text="Link a Blender object to create or capture Actions", icon="ERROR")
        else:
            action = getattr(getattr(animated_object.object, "animation_data", None), "action", None)
            capture.label(text="Action: %s" % (action.name if action is not None else "<none>"), icon="ACTION")
            row = capture.row(align=True)
            row.operator("iv_animation.new_action")
            row.operator("iv_animation.insert_key")
            capture.operator("iv_animation.set_fps")
            capture.prop(animated_object, "capture_variable")
            row = capture.row(align=True)
            row.prop(animated_object, "capture_sequence_start_frame")
            row.prop(animated_object, "capture_sequence_end_frame")
            row = capture.row(align=True)
            row.prop(animated_object, "capture_start_frame")
            row.prop(animated_object, "capture_end_frame")
            row = capture.row(align=True)
            row.prop(animated_object, "capture_translation")
            row.prop(animated_object, "capture_rotation")
            row.prop(animated_object, "capture_scaling")
            capture.prop(animated_object, "capture_one_way")
            capture.prop(animated_object, "capture_easing")
            duration = frame_delta_to_ticks(
                scene,
                animated_object.capture_end_frame - animated_object.capture_start_frame,
            )
            delay = frame_delta_to_ticks(
                scene,
                animated_object.capture_start_frame - animated_object.capture_sequence_start_frame,
            )
            sequence_duration = frame_delta_to_ticks(
                scene,
                animated_object.capture_sequence_end_frame - animated_object.capture_sequence_start_frame,
            )
            reverse_delay = max(0, sequence_duration - delay - max(1, duration))
            capture.label(
                text="Timing: forward %d, reverse %d, duration %d ticks"
                % (delay, reverse_delay, max(1, duration))
            )
            capture.operator("iv_animation.capture_segment", icon="KEY_HLT")
            capture.operator("iv_animation.bake_timeline", icon="ACTION")
            if animated_object_uses_apply_after_space(scene, animated_object):
                capture.label(text="Sampling relative to the linked applyAfter object.", icon="INFO")
            capture.label(text="Capture segments in timeline order.", icon="INFO")
            capture.label(text="Endpoint capture uses the shortest rotation; bake turns and loops.", icon="INFO")

        layout.separator()
        row = layout.row()
        row.template_list(
            "IV_UL_animation_definitions",
            "",
            animated_object,
            "animations",
            animated_object,
            "animation_index",
            rows=5,
        )
        buttons = row.column(align=True)
        buttons.operator("iv_animation.add_definition", icon="ZOOMIN", text="")
        buttons.operator("iv_animation.remove_definition", icon="ZOOMOUT", text="")
        buttons.operator("iv_animation.duplicate_definition", icon="COPY_ID", text="")
        move_up = buttons.operator("iv_animation.move_definition", icon="TRIA_UP", text="")
        move_up.direction = "UP"
        move_down = buttons.operator("iv_animation.move_definition", icon="TRIA_DOWN", text="")
        move_down.direction = "DOWN"

        animation = active_animation_definition(scene)
        if animation is not None:
            settings = layout.box()
            settings.label(text="Animation Operation")
            draw_animation_definition_settings(settings, animation)


def menu_func_export(self, context):
    self.layout.operator(IV_OT_ExportCollisionGroups.bl_idname, text="IV Collision Groups (.json)")
    self.layout.operator(IV_OT_ExportAnimatedObjects.bl_idname, text="IV Animated Objects (.json)")


def menu_func_import(self, context):
    self.layout.operator(IV_OT_ImportCollisionGroups.bl_idname, text="IV Collision Groups (.json)")
    self.layout.operator(IV_OT_ImportAnimatedObjects.bl_idname, text="IV Animated Objects (.json)")


CLASSES = (
    IVCollisionBoxProperties,
    IVCollisionObjectPointer,
    IVCollisionGroupProperties,
    IVAnimationDefinitionProperties,
    IVAnimatedObjectProperties,
    IV_UL_CollisionGroups,
    IV_UL_GroupCollisions,
    IV_UL_AnimatedObjects,
    IV_UL_AnimationDefinitions,
    IV_OT_SelectCollisionGroup,
    IV_OT_SelectCollisionBox,
    IV_OT_AddCollisionGroup,
    IV_OT_RemoveCollisionGroup,
    IV_OT_AddCollisionBox,
    IV_OT_AssignSelectedToGroup,
    IV_OT_UnassignSelected,
    IV_OT_RemoveAssignedCollisionBox,
    IV_OT_AddAnimatedObject,
    IV_OT_UseActiveAnimatedObject,
    IV_OT_RemoveAnimatedObject,
    IV_OT_AddAnimationDefinition,
    IV_OT_DuplicateAnimationDefinition,
    IV_OT_RemoveAnimationDefinition,
    IV_OT_MoveAnimationDefinition,
    IV_OT_NewAnimationAction,
    IV_OT_InsertAnimationKey,
    IV_OT_SetAnimationFPS,
    IV_OT_SetAnimationPivot,
    IV_OT_CaptureAnimationSegment,
    IV_OT_BakeAnimationTimeline,
    IV_OT_ExportAnimatedObjects,
    IV_OT_ImportAnimatedObjects,
    IV_OT_ExportCollisionGroups,
    IV_OT_ImportCollisionGroups,
    IV_PT_View3DCollisionTools,
    IV_PT_View3DAnimationTools,
)


def register():
    global _last_selection_signature

    if bpy.app.version >= (2, 80, 0):
        raise RuntimeError("IV Toolkit (Blender 2.79) cannot run in Blender 2.80 or newer.")

    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.iv_collision_groups = CollectionProperty(type=IVCollisionGroupProperties)
    bpy.types.Scene.iv_collision_forward_axis = EnumProperty(
        name="Forward Axis",
        description="Forward direction for collision export and preview",
        items=[
            ("NEGATIVE_Z", "-Z", "Export Blender +Y toward IV -Z (default)"),
            ("POSITIVE_Z", "+Z", "Export Blender +Y toward IV +Z, rotating X/Z by 180 degrees around IV Y"),
        ],
        default="NEGATIVE_Z",
    )
    bpy.types.Scene.iv_collision_groups_index = IntProperty(
        name="IV Collision Group Index",
        default=0,
        update=on_collision_group_index_changed,
    )
    bpy.types.Scene.iv_animated_objects = CollectionProperty(type=IVAnimatedObjectProperties)
    bpy.types.Scene.iv_animated_objects_index = IntProperty(
        name="IV Animated Object Index",
        default=-1,
        update=on_animated_object_index_changed,
    )
    bpy.types.Object.iv_collision_box = PointerProperty(type=IVCollisionBoxProperties)
    bpy.types.INFO_MT_file_export.append(menu_func_export)
    bpy.types.INFO_MT_file_import.append(menu_func_import)
    _last_selection_signature = None
    if selection_sync_handler not in bpy.app.handlers.scene_update_post:
        bpy.app.handlers.scene_update_post.append(selection_sync_handler)


def unregister():
    global _last_selection_signature

    if selection_sync_handler in bpy.app.handlers.scene_update_post:
        bpy.app.handlers.scene_update_post.remove(selection_sync_handler)
    _last_selection_signature = None
    bpy.types.INFO_MT_file_import.remove(menu_func_import)
    bpy.types.INFO_MT_file_export.remove(menu_func_export)
    del bpy.types.Object.iv_collision_box
    del bpy.types.Scene.iv_animated_objects_index
    del bpy.types.Scene.iv_animated_objects
    del bpy.types.Scene.iv_collision_groups_index
    del bpy.types.Scene.iv_collision_forward_axis
    del bpy.types.Scene.iv_collision_groups
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
