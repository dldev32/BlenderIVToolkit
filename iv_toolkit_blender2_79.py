bl_info = {
    "name": "IV Toolkit (Blender 2.79)",
    "author": "dl_dev",
    "version": (1, 0, 0),
    "blender": (2, 79, 0),
    "location": "View3D > Properties > IV Collisions",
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


_selection_sync_in_progress = False
_last_selection_signature = None


COORDINATE_CONVERSION = Matrix((
    (1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, -1.0, 0.0),
))
INVERSE_COORDINATE_CONVERSION = COORDINATE_CONVERSION.inverted()


def round_iv(value):
    rounded = round(float(value), ROUND_DIGITS)
    return 0 if rounded == 0 else rounded


def blender_to_iv_position(vector):
    return [
        float(round_iv(vector.x)),
        float(round_iv(vector.z)),
        float(round_iv(-vector.y)),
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


def rotation_matrix_to_iv_angles(blender_rotation):
    iv_rotation = COORDINATE_CONVERSION * blender_rotation * INVERSE_COORDINATE_CONVERSION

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
        normal = normal_matrix * polygon.normal
        if normal.length <= ROTATION_EPSILON:
            continue
        normal.normalize()
        if any(abs(normal.dot(axis)) > 1.0 - ROTATION_EPSILON for axis in axes):
            continue
        axes.append(normal)
        if len(axes) > 3:
            return None
    return axes if len(axes) == 3 else None


def get_object_scale_dimensions(obj):
    scale = getattr(obj, "scale", None)
    if scale is None:
        return None
    dimensions = (abs(scale.x), abs(scale.y), abs(scale.z))
    return dimensions if all(value > ROTATION_EPSILON for value in dimensions) else None


def get_applied_normal_rotation_matrix(obj):
    axes = get_mesh_normal_axes(obj)
    if axes is None:
        return None

    # Match recovered normals back to width/length/height before choosing axis signs.
    axis_dimensions = get_dimensions_along_axes(obj, axes)
    target_dimensions = get_object_scale_dimensions(obj)
    target_axes = (
        Vector((1.0, 0.0, 0.0)),
        Vector((0.0, 1.0, 0.0)),
        Vector((0.0, 0.0, 1.0)),
    )
    best_rotation = None
    best_match = None
    for axis_indices in itertools.permutations(range(3)):
        axis_permutation = tuple(axes[index] for index in axis_indices)
        dimension_error = 0.0
        if axis_dimensions is not None and target_dimensions is not None:
            dimension_error = sum(
                abs(axis_dimensions[axis_indices[index]] - target_dimensions[index])
                for index in range(3)
            )
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            oriented_axes = tuple(axis_permutation[index] * signs[index] for index in range(3))
            rotation = matrix_from_columns(oriented_axes[0], oriented_axes[1], oriented_axes[2])
            if rotation.determinant() <= ROTATION_EPSILON:
                continue
            score = sum(oriented_axes[index].dot(target_axes[index]) for index in range(3))
            match = (dimension_error, -score)
            if best_match is None or match < best_match:
                best_match = match
                best_rotation = rotation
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


def get_collision_box_export_transform(obj):
    rotation_matrix = obj.matrix_world.to_3x3().normalized()
    rotation_angles = rotation_matrix_to_iv_angles(rotation_matrix)
    uses_normal_rotation = False
    if not has_rotation(rotation_angles):
        normal_rotation_matrix = get_applied_normal_rotation_matrix(obj)
        if normal_rotation_matrix is not None:
            normal_rotation_angles = rotation_matrix_to_iv_angles(normal_rotation_matrix)
            if has_rotation(normal_rotation_angles):
                rotation_matrix = normal_rotation_matrix
                rotation_angles = normal_rotation_angles
                uses_normal_rotation = True

    dimensions = None
    if uses_normal_rotation:
        dimensions = get_dimensions_along_axes(obj, matrix_columns(rotation_matrix))
    if dimensions is None:
        dimensions = get_object_local_dimensions(obj)
    return dimensions, rotation_angles


def blender_rotation_to_iv_angles(obj):
    return get_collision_box_export_transform(obj)[1]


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


class IV_OT_ExportCollisionGroups(Operator, ExportHelper):
    bl_idname = "iv_collision.export_groups"
    bl_label = "Export IV Collision Groups"
    bl_description = "Export scene collision groups to an IV JSON snippet"

    filename_ext = ".json"
    filter_glob = StringProperty(default="*.json", options={"HIDDEN"})
    selected_only = BoolProperty(name="Selected Objects Only", default=False)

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
            group_data["collisions"].append(self.serialize_box(obj, group.is_obb))
        return group_data

    def serialize_box(self, obj, is_obb_group):
        settings = obj.iv_collision_box
        if is_obb_group:
            dimensions, rot = get_collision_box_export_transform(obj)
        else:
            dimensions = get_object_local_dimensions(obj)
            rot = None
        width = round_iv(dimensions[0])
        length = round_iv(dimensions[1])
        height = round_iv(dimensions[2])
        box_data = {
            "pos": blender_to_iv_position(obj.matrix_world.to_translation()),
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


def draw_box_export_preview(layout, obj):
    dimensions, rot = get_collision_box_export_transform(obj)
    width = round_iv(dimensions[0])
    length = round_iv(dimensions[1])
    height = round_iv(dimensions[2])
    preview = layout.box()
    preview.label(text="Export Preview")
    preview.label(text="pos: %s" % format_iv_values(blender_to_iv_position(obj.matrix_world.to_translation())))
    preview.label(text="rot: %s" % format_iv_values(rot))
    row = preview.row(align=True)
    row.label(text="width: %s" % width)
    row.label(text="length: %s" % length)
    row.label(text="height: %s" % height)


def draw_collision_box_settings(layout, obj):
    settings = obj.iv_collision_box
    draw_box_export_preview(layout, obj)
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


class IV_PT_View3DCollisionTools(Panel):
    bl_idname = "IV_PT_view3d_collision_tools"
    bl_label = "IV Collisions"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "IV"

    def draw(self, context):
        sync_panel_selection_from_scene(context)
        layout = self.layout
        scene = context.scene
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
            draw_collision_box_settings(box, context.object)
        elif context.object is not None:
            layout.separator()
            layout.label(text="Active object is not assigned")
            layout.label(text="to a collision group")


def menu_func_export(self, context):
    self.layout.operator(IV_OT_ExportCollisionGroups.bl_idname, text="IV Collision Groups (.json)")


def menu_func_import(self, context):
    self.layout.operator(IV_OT_ImportCollisionGroups.bl_idname, text="IV Collision Groups (.json)")


CLASSES = (
    IVCollisionBoxProperties,
    IVCollisionObjectPointer,
    IVCollisionGroupProperties,
    IV_UL_CollisionGroups,
    IV_UL_GroupCollisions,
    IV_OT_SelectCollisionGroup,
    IV_OT_SelectCollisionBox,
    IV_OT_AddCollisionGroup,
    IV_OT_RemoveCollisionGroup,
    IV_OT_AddCollisionBox,
    IV_OT_AssignSelectedToGroup,
    IV_OT_UnassignSelected,
    IV_OT_RemoveAssignedCollisionBox,
    IV_OT_ExportCollisionGroups,
    IV_OT_ImportCollisionGroups,
    IV_PT_View3DCollisionTools,
)


def register():
    global _last_selection_signature

    if bpy.app.version >= (2, 80, 0):
        raise RuntimeError("IV Toolkit (Blender 2.79) cannot run in Blender 2.80 or newer.")

    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.iv_collision_groups = CollectionProperty(type=IVCollisionGroupProperties)
    bpy.types.Scene.iv_collision_groups_index = IntProperty(
        name="IV Collision Group Index",
        default=0,
        update=on_collision_group_index_changed,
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
    del bpy.types.Scene.iv_collision_groups_index
    del bpy.types.Scene.iv_collision_groups
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
